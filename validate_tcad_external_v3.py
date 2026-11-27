#!/usr/bin/env python3

from pathlib import Path
from itertools import permutations
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path.home() / "Downloads" / "245_pbl" / "dopant_diffusion_v1"

MATLAB_CSV = ROOT / "combined_dataset" / "matlab_profiles_5000.csv"
TCAD_CSV = ROOT / "combined_dataset" / "all_tcad_profiles.csv"

MODEL_DIR = ROOT / "ml_results" / "final_multiprofile_model_v2"

MODEL_PATH = MODEL_DIR / "final_dopant_profile_model.keras"
SCALER_MEAN_PATH = MODEL_DIR / "feature_scaler_mean.npy"
SCALER_SCALE_PATH = MODEL_DIR / "feature_scaler_scale.npy"
TRAIN_PRED_PATH = MODEL_DIR / "test_predictions.csv"

OUT = ROOT / "ml_results" / "tcad_external_validation_v3"
OUT.mkdir(parents=True, exist_ok=True)

N_POINTS = 200

# Candidate dopants
DOPANTS = ["B", "P", "As", "Sb"]

# MATLAB training ranges
TRAIN_RANGES = {
    "dose_cm2": (1e13, 5e15),
    "Rp_um": (0.03, 0.25),
    "sigma_um": (0.006, 0.0875),
    "temperature_C": (700.0, 1200.0),
    "time_s": (60.0, 28800.0),
}


# ============================================================
# FUNCTIONS
# ============================================================

def canonical_dopant(x):
    s = str(x).strip().lower()

    mapping = {
        "b": "B",
        "boron": "B",
        "p": "P",
        "phosphorus": "P",
        "as": "As",
        "arsenic": "As",
        "sb": "Sb",
        "antimony": "Sb",
    }

    if s not in mapping:
        raise ValueError(f"Unknown dopant: {x}")

    return mapping[s]


def parse_btotal_plx(path):
    """
    Parse Sentaurus PLX BTotal profile.
    """

    x = []
    c = []

    inside = False

    with open(path, "r", errors="ignore") as f:

        for raw in f:

            line = raw.strip()

            if line == '"BTotal"':
                inside = True
                continue

            if inside and line.startswith('"'):
                break

            if not inside or not line:
                continue

            p = line.split()

            if len(p) < 2:
                continue

            try:
                xx = float(p[0])
                cc = float(p[1])
            except ValueError:
                continue

            if (
                np.isfinite(xx)
                and np.isfinite(cc)
                and cc >= 0
            ):
                x.append(xx)
                c.append(cc)

    return (
        np.asarray(x, dtype=np.float64),
        np.asarray(c, dtype=np.float64),
    )


def extract_rp_sigma(depth, concentration):
    """
    Concentration-weighted first and second moments.
    """

    dose_integral = np.trapezoid(
        concentration,
        depth,
    )

    if not np.isfinite(dose_integral) or dose_integral <= 0:
        raise ValueError("Invalid PLX dose integral.")

    rp = (
        np.trapezoid(
            depth * concentration,
            depth,
        )
        / dose_integral
    )

    variance = (
        np.trapezoid(
            ((depth - rp) ** 2) * concentration,
            depth,
        )
        / dose_integral
    )

    sigma = np.sqrt(max(float(variance), 0.0))

    # depth is um; convert to cm
    dose_cm2 = dose_integral * 1e-4

    return float(rp), float(sigma), float(dose_cm2)


def metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = (
        np.isfinite(y_true)
        & np.isfinite(y_pred)
    )

    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        return {
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "n": 0,
        }

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),
        "r2": float(
            r2_score(y_true, y_pred)
        ),
        "n": int(len(y_true)),
    }


def make_numeric_features(df):
    """
    EXACT numerical feature semantics used by the
    final model:

        log10(dose_cm2)
        Rp_um
        sigma_um
        temperature_C
        log10(time_s)
    """

    return np.column_stack([
        np.log10(
            np.clip(
                df["dose_cm2"].to_numpy(float),
                1.0,
                None,
            )
        ),

        df["Rp_um"].to_numpy(float),

        df["sigma_um"].to_numpy(float),

        df["temperature_C"].to_numpy(float),

        np.log10(
            np.clip(
                df["time_s"].to_numpy(float),
                1.0,
                None,
            )
        ),
    ])


def make_inputs(
    df,
    scaler_mean,
    scaler_scale,
    dopant_order,
):
    """
    Nine inputs:

      5 standardized numerical features
      4 dopant one-hot features

    dopant_order determines which model input column
    corresponds to B/P/As/Sb.
    """

    numeric = make_numeric_features(df)

    numeric_scaled = (
        numeric - scaler_mean
    ) / scaler_scale

    onehot = np.zeros(
        (len(df), 4),
        dtype=np.float32,
    )

    for i, dop in enumerate(df["dopant"]):

        dop = canonical_dopant(dop)

        # Position in model's one-hot representation
        j = dopant_order.index(dop)

        onehot[i, j] = 1.0

    # EXACT training order from final_multiprofile_model_v2.py:
    # [B, P, As, Sb, log10(dose), Rp, sigma, temperature, log10(time)]
    X = np.concatenate(
        [
            onehot,
            numeric_scaled.astype(np.float32),
        ],
        axis=1,
    )

    if X.shape[1] != 9:
        raise RuntimeError(
            f"Expected 9 inputs, got {X.shape}"
        )

    if not np.all(np.isfinite(X)):
        raise RuntimeError(
            "Non-finite model input."
        )

    return X


def range_report(df):

    print("\n" + "=" * 70)
    print("TCAD PARAMETER RANGE CHECK")
    print("=" * 70)

    for col, (lo, hi) in TRAIN_RANGES.items():

        v = df[col].to_numpy(float)

        outside = (
            (v < lo)
            | (v > hi)
        )

        print(
            f"{col:18s} "
            f"TCAD={v.min():.8g} -> {v.max():.8g} | "
            f"MATLAB={lo:.8g} -> {hi:.8g} | "
            f"outside={outside.sum()}/{len(v)}"
        )


# ============================================================
# CHECK FILES
# ============================================================

print("=" * 70)
print("TCAD EXTERNAL VALIDATION V3")
print("=" * 70)

for p in [
    MATLAB_CSV,
    TCAD_CSV,
    MODEL_PATH,
    SCALER_MEAN_PATH,
    SCALER_SCALE_PATH,
    TRAIN_PRED_PATH,
]:

    if not p.exists():
        raise FileNotFoundError(
            f"Missing required file:\n{p}"
        )


# ============================================================
# LOAD EXACT SCALER
# ============================================================

print("\nLoading exact saved scaler...")

scaler_mean = np.load(
    SCALER_MEAN_PATH
).astype(float)

scaler_scale = np.load(
    SCALER_SCALE_PATH
).astype(float
)

if (
    len(scaler_mean) != 5
    or len(scaler_scale) != 5
):
    raise RuntimeError(
        "Saved scaler does not contain exactly "
        "5 numerical features."
    )

print("Mean :", scaler_mean)
print("Scale:", scaler_scale)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
)

print("Input shape :", model.input_shape)
print("Output shape:", model.output_shape)

if model.input_shape[-1] != 9:
    raise RuntimeError(
        "Model does not have 9 inputs."
    )


# ============================================================
# LOAD MATLAB DATA
# ============================================================

print("\nLoading MATLAB dataset...")

mat = pd.read_csv(MATLAB_CSV)

required_mat = [
    "scenario_id",
    "dopant",
    "depth_um",
    "concentration_cm3",
    "dose_cm2",
    "Rp_um",
    "sigma_um",
    "temperature_C",
    "time_s",
]

missing = [
    c for c in required_mat
    if c not in mat.columns
]

if missing:
    raise RuntimeError(
        f"Missing MATLAB columns: {missing}"
    )

mat = mat.replace(
    [np.inf, -np.inf],
    np.nan,
).dropna(
    subset=required_mat
).copy()

counts = mat.groupby("scenario_id").size()

valid_ids = counts[
    counts == N_POINTS
].index

mat = mat[
    mat["scenario_id"].isin(valid_ids)
].copy()

print(
    "Complete MATLAB profiles:",
    mat["scenario_id"].nunique()
)


# ============================================================
# MODEL DEPTH GRID
# ============================================================

first_sid = (
    mat["scenario_id"]
    .drop_duplicates()
    .iloc[0]
)

model_depth = (
    mat[
        mat["scenario_id"] == first_sid
    ]
    .sort_values("depth_um")["depth_um"]
    .to_numpy(float)
)

print(
    "Model depth:",
    model_depth.min(),
    "->",
    model_depth.max(),
)

print(
    "Model points:",
    len(model_depth)
)


# ============================================================
# LOAD SAVED MATLAB TEST PREDICTIONS
# ============================================================

print(
    "\nLoading saved MATLAB test predictions..."
)

saved = pd.read_csv(
    TRAIN_PRED_PATH
)

required_saved = [
    "scenario_id",
    "dopant",
    "depth_index",
    "depth_um",
    "true_log10_C",
    "pred_log10_C",
]

missing = [
    c for c in required_saved
    if c not in saved.columns
]

if missing:
    raise RuntimeError(
        f"Missing saved prediction columns: {missing}"
    )

print(
    "Saved prediction rows:",
    len(saved)
)


# ============================================================
# AUTOMATICALLY FIND EXACT DOPANT ONE-HOT ORDER
# ============================================================

print("\n" + "=" * 70)
print("RECONSTRUCTING EXACT DOPANT ONE-HOT ORDER")
print("=" * 70)

# Select representative saved-test profiles.
test_sids = []

for dop in DOPANTS:

    candidates = (
        saved[
            saved["dopant"].map(canonical_dopant)
            == dop
        ]["scenario_id"]
        .drop_duplicates()
        .tolist()
    )

    if candidates:
        # Use up to 3 different profiles per dopant
        test_sids.extend(candidates[:3])

test_sids = list(dict.fromkeys(test_sids))

print(
    "Self-check profiles:",
    len(test_sids)
)

# Build metadata table from MATLAB dataset
meta_rows = []

for sid in test_sids:

    g = mat[
        mat["scenario_id"] == sid
    ].sort_values("depth_um")

    if len(g) != N_POINTS:
        raise RuntimeError(
            f"MATLAB profile {sid} is incomplete."
        )

    row = g.iloc[0]

    meta_rows.append({
        "scenario_id": sid,
        "dopant": canonical_dopant(
            row["dopant"]
        ),
        "dose_cm2": float(row["dose_cm2"]),
        "Rp_um": float(row["Rp_um"]),
        "sigma_um": float(row["sigma_um"]),
        "temperature_C": float(
            row["temperature_C"]
        ),
        "time_s": float(row["time_s"]),
    })

check_meta = pd.DataFrame(meta_rows)

best_order = None
best_error = np.inf
all_candidates = []

for order in permutations(DOPANTS):

    X_check = make_inputs(
        check_meta,
        scaler_mean,
        scaler_scale,
        list(order),
    )

    pred = model.predict(
        X_check,
        verbose=0,
    )

    errors = []

    for i, sid in enumerate(
        check_meta["scenario_id"]
    ):

        saved_pred = (
            saved[
                saved["scenario_id"] == sid
            ]
            .sort_values("depth_index")
            ["pred_log10_C"]
            .to_numpy(float)
        )

        if len(saved_pred) != N_POINTS:
            raise RuntimeError(
                f"Saved profile {sid} does not contain "
                f"{N_POINTS} predictions."
            )

        err = np.mean(
            np.abs(
                pred[i] - saved_pred
            )
        )

        errors.append(err)

    mean_error = float(np.mean(errors))
    max_error = float(np.max(errors))

    all_candidates.append({
        "order": ",".join(order),
        "mean_abs_error": mean_error,
        "max_abs_error": max_error,
    })

    if mean_error < best_error:
        best_error = mean_error
        best_order = list(order)

candidates_df = pd.DataFrame(
    all_candidates
).sort_values(
    "mean_abs_error"
)

print(
    "\nTop one-hot orders:"
)

print(
    candidates_df.head(10).to_string(
        index=False
    )
)

print(
    "\nSelected dopant order:",
    best_order
)

print(
    "Self-check mean absolute difference:",
    best_error
)

# The trained model should reproduce its own saved predictions
# essentially exactly.
if best_error > 1e-2:

    print(
        "\nWARNING:"
    )

    print(
        "No dopant permutation reproduces the saved "
        "test predictions closely."
    )

    print(
        "This means there is another preprocessing mismatch "
        "beyond dopant one-hot ordering."
    )

    print(
        "\nTop candidate was:"
    )

    print(
        candidates_df.head(1).to_string(
            index=False
        )
    )

    raise RuntimeError(
        "MODEL SELF-CHECK FAILED."
    )

print(
    "\nSELF-CHECK PASSED."
)

print(
    "Exact dopant order used for validation:",
    best_order
)


# ============================================================
# LOAD TCAD
# ============================================================

print("\n" + "=" * 70)
print("LOADING TCAD")
print("=" * 70)

tcad = pd.read_csv(TCAD_CSV)

required_tcad = [
    "source",
    "scenario_id",
    "depth_um",
    "dopant",
    "dose_cm2",
    "energy_keV",
    "tilt_deg",
    "rotation_deg",
    "temperature_C",
    "time_min",
    "BTotal_cm3",
]

missing = [
    c for c in required_tcad
    if c not in tcad.columns
]

if missing:
    raise RuntimeError(
        f"Missing TCAD columns: {missing}"
    )

# Only the 192 own TCAD boron scenarios
tcad_own = tcad[
    tcad["source"].eq("own_tcad")
    & tcad["dopant"].str.lower().eq("boron")
].copy()

print(
    "TCAD rows:",
    len(tcad_own)
)

print(
    "TCAD scenarios:",
    tcad_own["scenario_id"].nunique()
)


# ============================================================
# EXTRACT TCAD Rp / sigma
# ============================================================

print(
    "\nExtracting implantation parameters..."
)

records = []

for sid in sorted(
    tcad_own["scenario_id"].unique()
):

    plx = ROOT / f"{sid}_profile.plx"

    if not plx.exists():
        print(
            "WARNING: missing",
            plx.name,
        )
        continue

    depth_init, c_init = parse_btotal_plx(plx)

    if len(depth_init) < 3:
        print(
            "WARNING: insufficient PLX:",
            sid,
        )
        continue

    try:

        rp, sigma, dose_integrated = (
            extract_rp_sigma(
                depth_init,
                c_init,
            )
        )

    except Exception as exc:

        print(
            "WARNING:",
            sid,
            exc,
        )
        continue

    g = tcad_own[
        tcad_own["scenario_id"] == sid
    ].sort_values("depth_um")

    row = g.iloc[0]

    records.append({

        "scenario_id": sid,
        "dopant": "B",

        "dose_cm2": float(
            row["dose_cm2"]
        ),

        "integrated_implant_dose_cm2":
            dose_integrated,

        "energy_keV": float(
            row["energy_keV"]
        ),

        "tilt_deg": float(
            row["tilt_deg"]
        ),

        "rotation_deg": float(
            row["rotation_deg"]
        ),

        "temperature_C": float(
            row["temperature_C"]
        ),

        "time_min": float(
            row["time_min"]
        ),

        "time_s": float(
            row["time_min"]
        ) * 60.0,

        "Rp_um": rp,

        "sigma_um": sigma,

        "n_plx": len(depth_init),
    })


params = pd.DataFrame(records)

if len(params) == 0:
    raise RuntimeError(
        "No TCAD profiles matched."
    )

print(
    "\nMatched scenarios:",
    len(params)
)

range_report(params)


# ============================================================
# DOMAIN FLAGS
# ============================================================

params["sigma_in_range"] = (
    params["sigma_um"]
    >= TRAIN_RANGES["sigma_um"][0]
) & (
    params["sigma_um"]
    <= TRAIN_RANGES["sigma_um"][1]
)

params["all_in_range"] = True

for col, (lo, hi) in TRAIN_RANGES.items():

    values = params[col].to_numpy(float)

    params["all_in_range"] &= (
        (values >= lo)
        & (values <= hi)
    )

print("\nDomain counts:")

print(
    "Sigma in range :",
    int(params["sigma_in_range"].sum())
)

print(
    "Sigma out range:",
    int((~params["sigma_in_range"]).sum())
)

print(
    "All features in range:",
    int(params["all_in_range"].sum())
)


# ============================================================
# BUILD TCAD INPUTS
# ============================================================

X_tcad = make_inputs(
    params,
    scaler_mean,
    scaler_scale,
    best_order,
)

print(
    "\nTCAD model input shape:",
    X_tcad.shape
)


# ============================================================
# PREDICT
# ============================================================

print(
    "\nRunning model on TCAD..."
)

pred = model.predict(
    X_tcad,
    batch_size=32,
    verbose=1,
)

pred = np.asarray(
    pred,
    dtype=float,
)

if not np.all(np.isfinite(pred)):
    raise RuntimeError(
        "TCAD predictions contain NaN/Inf."
    )


# ============================================================
# POINT-BY-POINT COMPARISON
# ============================================================

point_rows = []
profile_rows = []

for i, sid in enumerate(
    params["scenario_id"]
):

    g = tcad_own[
        tcad_own["scenario_id"] == sid
    ].sort_values("depth_um")

    depth = g[
        "depth_um"
    ].to_numpy(float)

    conc = g[
        "BTotal_cm3"
    ].to_numpy(float)

    valid = (
        np.isfinite(depth)
        & np.isfinite(conc)
        & (conc > 0)
    )

    depth = depth[valid]
    conc = conc[valid]

    true_log = np.log10(
        np.maximum(conc, 1.0)
    )

    pred_log = np.interp(
        depth,
        model_depth,
        pred[i],
    )

    m = metrics(
        true_log,
        pred_log,
    )

    meta = params.iloc[i]

    profile_rows.append({

        "scenario_id": sid,
        "dopant": "B",

        "temperature_C":
            meta["temperature_C"],

        "time_min":
            meta["time_min"],

        "tilt_deg":
            meta["tilt_deg"],

        "rotation_deg":
            meta["rotation_deg"],

        "energy_keV":
            meta["energy_keV"],

        "dose_cm2":
            meta["dose_cm2"],

        "Rp_um":
            meta["Rp_um"],

        "sigma_um":
            meta["sigma_um"],

        "sigma_in_range":
            meta["sigma_in_range"],

        "all_in_range":
            meta["all_in_range"],

        "mae":
            m["mae"],

        "rmse":
            m["rmse"],

        "r2":
            m["r2"],

        "n_points":
            m["n"],
    })

    for j in range(len(depth)):

        error = (
            pred_log[j]
            - true_log[j]
        )

        point_rows.append({

            "scenario_id": sid,

            "depth_um": depth[j],

            "tcad_log10_C":
                true_log[j],

            "pred_log10_C":
                pred_log[j],

            "error_log10_C":
                error,

            "abs_error_log10_C":
                abs(error),
        })


profiles = pd.DataFrame(
    profile_rows
)

points = pd.DataFrame(
    point_rows
)

merged = points.merge(
    profiles[
        [
            "scenario_id",
            "temperature_C",
            "time_min",
            "tilt_deg",
            "sigma_um",
            "sigma_in_range",
            "all_in_range",
        ]
    ],
    on="scenario_id",
    how="left",
)


# ============================================================
# METRICS
# ============================================================

overall = metrics(
    points["tcad_log10_C"],
    points["pred_log10_C"],
)


def subset(mask):

    g = merged[mask]

    m = metrics(
        g["tcad_log10_C"],
        g["pred_log10_C"],
    )

    return {
        **m,
        "n_profiles": int(
            g["scenario_id"].nunique()
        ),
        "n_points": int(len(g)),
    }


sigma_in = subset(
    merged["sigma_in_range"]
)

sigma_out = subset(
    ~merged["sigma_in_range"]
)

all_in = subset(
    merged["all_in_range"]
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TCAD EXTERNAL VALIDATION RESULTS")
print("=" * 70)

print(
    f"Profiles : {profiles['scenario_id'].nunique()}"
)

print(
    f"Points   : {len(points)}"
)

print(
    f"MAE      : {overall['mae']:.8f}"
)

print(
    f"RMSE     : {overall['rmse']:.8f}"
)

print(
    f"R2       : {overall['r2']:.8f}"
)


print("\n" + "=" * 70)
print("SIGMA DOMAIN BREAKDOWN")
print("=" * 70)

print("\nSigma IN training range")

print(
    f"Profiles : {sigma_in['n_profiles']}"
)

print(
    f"MAE      : {sigma_in['mae']:.8f}"
)

print(
    f"RMSE     : {sigma_in['rmse']:.8f}"
)

print(
    f"R2       : {sigma_in['r2']:.8f}"
)

print("\nSigma OUTSIDE training range")

print(
    f"Profiles : {sigma_out['n_profiles']}"
)

print(
    f"MAE      : {sigma_out['mae']:.8f}"
)

print(
    f"RMSE     : {sigma_out['rmse']:.8f}"
)

print(
    f"R2       : {sigma_out['r2']:.8f}"
)

print("\nALL FEATURES INSIDE training range")

print(
    f"Profiles : {all_in['n_profiles']}"
)

print(
    f"MAE      : {all_in['mae']:.8f}"
)

print(
    f"RMSE     : {all_in['rmse']:.8f}"
)

print(
    f"R2       : {all_in['r2']:.8f}"
)


# ============================================================
# GROUPED METRICS
# ============================================================

def grouped_metrics(column):

    rows = []

    for value, g in merged.groupby(
        column
    ):

        m = metrics(
            g["tcad_log10_C"],
            g["pred_log10_C"],
        )

        rows.append({
            column: value,
            "n_profiles":
                int(g["scenario_id"].nunique()),
            "n_points":
                len(g),
            "mae":
                m["mae"],
            "rmse":
                m["rmse"],
            "r2":
                m["r2"],
        })

    return pd.DataFrame(rows).sort_values(
        column
    )


temperature_df = grouped_metrics(
    "temperature_C"
)

time_df = grouped_metrics(
    "time_min"
)

tilt_df = grouped_metrics(
    "tilt_deg"
)


print("\n" + "=" * 70)
print("PER TEMPERATURE")
print("=" * 70)

print(
    temperature_df.to_string(index=False)
)


print("\n" + "=" * 70)
print("PER ANNEAL TIME")
print("=" * 70)

print(
    time_df.to_string(index=False)
)


print("\n" + "=" * 70)
print("PER TILT")
print("=" * 70)

print(
    tilt_df.to_string(index=False)
)


# ============================================================
# WORST / BEST
# ============================================================

print("\n" + "=" * 70)
print("WORST 15 PROFILES")
print("=" * 70)

print(
    profiles
    .sort_values("mae", ascending=False)
    .head(15)
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("BEST 10 PROFILES")
print("=" * 70)

print(
    profiles
    .sort_values("mae")
    .head(10)
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

params.to_csv(
    OUT / "tcad_extracted_parameters.csv",
    index=False,
)

profiles.to_csv(
    OUT / "tcad_profile_metrics.csv",
    index=False,
)

points.to_csv(
    OUT / "tcad_point_predictions.csv",
    index=False,
)

temperature_df.to_csv(
    OUT / "tcad_temperature_metrics.csv",
    index=False,
)

time_df.to_csv(
    OUT / "tcad_time_metrics.csv",
    index=False,
)

tilt_df.to_csv(
    OUT / "tcad_tilt_metrics.csv",
    index=False,
)

candidates_df.to_csv(
    OUT / "dopant_order_candidates.csv",
    index=False,
)


summary = {
    "model": str(MODEL_PATH),

    "n_profiles":
        int(profiles["scenario_id"].nunique()),

    "n_points":
        int(len(points)),

    "overall":
        overall,

    "sigma_in_training_range":
        sigma_in,

    "sigma_outside_training_range":
        sigma_out,

    "all_features_in_training_range":
        all_in,

    "selected_dopant_onehot_order":
        best_order,

    "self_check_mean_abs_error":
        best_error,

    "training_ranges": {
        k: list(v)
        for k, v in TRAIN_RANGES.items()
    },
}

with open(
    OUT / "tcad_validation_summary.json",
    "w",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ============================================================
# PLOTS
# ============================================================

plt.figure(figsize=(7, 7))

plt.scatter(
    points["tcad_log10_C"],
    points["pred_log10_C"],
    s=10,
    alpha=0.35,
)

lo = min(
    points["tcad_log10_C"].min(),
    points["pred_log10_C"].min(),
)

hi = max(
    points["tcad_log10_C"].max(),
    points["pred_log10_C"].max(),
)

plt.plot(
    [lo, hi],
    [lo, hi],
    "--",
)

plt.xlabel(
    "TCAD log10(BTotal / cm$^{-3}$)"
)

plt.ylabel(
    "ML log10(B / cm$^{-3}$)"
)

plt.title(
    "Independent TCAD vs ML"
)

plt.tight_layout()

plt.savefig(
    OUT / "tcad_vs_ml_parity.png",
    dpi=200,
)

plt.close()


# Error vs depth
plt.figure(figsize=(8, 5))

plt.scatter(
    points["depth_um"],
    points["error_log10_C"],
    s=10,
    alpha=0.35,
)

plt.axhline(
    0,
    linestyle="--",
)

plt.xlabel("Depth (um)")
plt.ylabel(
    "ML - TCAD error in log10(C)"
)

plt.title(
    "TCAD prediction error vs depth"
)

plt.tight_layout()

plt.savefig(
    OUT / "tcad_error_vs_depth.png",
    dpi=200,
)

plt.close()


# Best / worst
best_sid = (
    profiles
    .sort_values("mae")
    .iloc[0]["scenario_id"]
)

worst_sid = (
    profiles
    .sort_values(
        "mae",
        ascending=False,
    )
    .iloc[0]["scenario_id"]
)

for sid, label in [
    (best_sid, "best"),
    (worst_sid, "worst"),
]:

    g = points[
        points["scenario_id"] == sid
    ].sort_values("depth_um")

    meta = profiles[
        profiles["scenario_id"] == sid
    ].iloc[0]

    plt.figure(figsize=(8, 5))

    plt.plot(
        g["depth_um"],
        g["tcad_log10_C"],
        "o-",
        label="TCAD",
    )

    plt.plot(
        g["depth_um"],
        g["pred_log10_C"],
        "-",
        label="ML",
    )

    plt.xlabel("Depth (um)")
    plt.ylabel("log10(C / cm$^{-3}$)")

    plt.title(
        f"{label.capitalize()} TCAD profile {sid}\n"
        f"T={meta['temperature_C']:.0f} C, "
        f"time={meta['time_min']:.0f} min, "
        f"tilt={meta['tilt_deg']:.0f} deg"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUT / f"{label}_profile_{sid}.png",
        dpi=200,
    )

    plt.close()


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 70)
print("VALIDATION COMPLETE")
print("=" * 70)

print(
    "Output:",
    OUT.resolve()
)

print("\nDONE.")

