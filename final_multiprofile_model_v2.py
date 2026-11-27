import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIG
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path.home() / "Downloads" / "245_pbl" / "dopant_diffusion_v1"

DATA = ROOT / "combined_dataset" / "matlab_profiles_5000.csv"

OUT = ROOT / "ml_results" / "final_multiprofile_model_v2"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

N_POINTS = 200

EPOCHS = 300

BATCH_SIZE = 32

TEST_SIZE = 0.10

VAL_SIZE = 0.10


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("FINAL MULTI-PROFILE MODEL V2")
print("=" * 70)

print("Dataset:", DATA)

if not DATA.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA}"
    )

df = pd.read_csv(DATA)

print("Rows:", len(df))
print("Columns:", list(df.columns))


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required = [
    "scenario_id",
    "dopant",
    "depth_um",
    "concentration_cm3",
    "dose_cm2",
    "Rp_um",
    "sigma_um",
    "temperature_C",
    "time_s"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        "Missing required columns: "
        + str(missing)
    )


# ============================================================
# CLEAN NUMERIC COLUMNS
# ============================================================

numeric_cols = [
    "depth_um",
    "concentration_cm3",
    "dose_cm2",
    "Rp_um",
    "sigma_um",
    "temperature_C",
    "time_s"
]

for c in numeric_cols:

    df[c] = pd.to_numeric(
        df[c],
        errors="coerce"
    )


print()
print("NaN counts before cleaning:")

print(
    df[numeric_cols]
    .isna()
    .sum()
)


# Remove invalid feature rows
df = df.dropna(
    subset=[
        "scenario_id",
        "dopant"
    ] + numeric_cols
)


# Replace non-finite numeric values
mask_finite = np.ones(
    len(df),
    dtype=bool
)

for c in numeric_cols:

    mask_finite &= np.isfinite(
        df[c].to_numpy()
    )

df = df.loc[
    mask_finite
].copy()


# ============================================================
# CONCENTRATION CLEANING
# ============================================================

# Concentration must not be negative.
#
# Zero concentration is allowed physically, but log10(0)
# is undefined. We therefore use a fixed numerical floor.

POSITIVE_C = df.loc[
    df["concentration_cm3"] > 0,
    "concentration_cm3"
]

if len(POSITIVE_C) == 0:

    raise RuntimeError(
        "No positive concentration values found."
    )

CONC_FLOOR = max(
    float(POSITIVE_C.min()),
    1.0
)

df["concentration_cm3"] = (
    df["concentration_cm3"]
    .clip(
        lower=CONC_FLOOR
    )
)

print()
print(
    f"Concentration floor: "
    f"{CONC_FLOOR:.6e}"
)

print(
    "Rows after cleaning:",
    len(df)
)


# ============================================================
# CHECK PROFILES
# ============================================================

df = df.sort_values(
    [
        "scenario_id",
        "depth_um"
    ]
)

profile_counts = (
    df.groupby(
        "scenario_id"
    )
    .size()
)

valid_profiles = profile_counts[
    profile_counts >= N_POINTS
].index

df = df[
    df["scenario_id"].isin(
        valid_profiles
    )
].copy()

profile_counts = (
    df.groupby(
        "scenario_id"
    )
    .size()
)

# Keep exactly N_POINTS if there are accidental duplicates.
profiles = []

for sid, group in df.groupby(
    "scenario_id"
):

    group = (
        group.sort_values(
            "depth_um"
        )
        .drop_duplicates(
            subset=["depth_um"]
        )
    )

    if len(group) != N_POINTS:
        continue

    profiles.append(
        group
    )


if not profiles:

    raise RuntimeError(
        "No complete 200-point profiles found."
    )


df = pd.concat(
    profiles,
    ignore_index=True
)

scenario_ids = (
    df["scenario_id"]
    .drop_duplicates()
    .to_numpy()
)

N_PROFILES = len(
    scenario_ids
)

print(
    "Complete profiles:",
    N_PROFILES
)

if N_PROFILES < 100:
    raise RuntimeError(
        f"Only {N_PROFILES} complete profiles."
    )


# ============================================================
# BUILD PROFILE-LEVEL MATRICES
# ============================================================

rows = []

targets = []

meta_rows = []


for sid in scenario_ids:

    g = df[
        df["scenario_id"] == sid
    ].sort_values(
        "depth_um"
    )

    c = g[
        "concentration_cm3"
    ].to_numpy(
        dtype=np.float64
    )

    # Extra safety
    c = np.clip(
        c,
        CONC_FLOOR,
        None
    )

    # log10 concentration target
    y = np.log10(
        c
    )

    row = g.iloc[0]

    dopant = str(
        row["dopant"]
    )


    meta_rows.append([
        sid,
        dopant,
        float(row["dose_cm2"]),
        float(row["Rp_um"]),
        float(row["sigma_um"]),
        float(row["temperature_C"]),
        float(row["time_s"])
    ])

    targets.append(y)


targets = np.asarray(
    targets,
    dtype=np.float32
)

meta = pd.DataFrame(
    meta_rows,
    columns=[
        "scenario_id",
        "dopant",
        "dose_cm2",
        "Rp_um",
        "sigma_um",
        "temperature_C",
        "time_s"
    ]
)


# ============================================================
# FEATURES
# ============================================================

dopants = [
    "B",
    "P",
    "As",
    "Sb"
]

dopant_map = {
    d: i
    for i, d in enumerate(
        dopants
    )
}

unknown_dopants = set(
    meta["dopant"]
) - set(
    dopants
)

if unknown_dopants:

    raise RuntimeError(
        "Unknown dopants: "
        + str(unknown_dopants)
    )


dopant_onehot = np.zeros(
    (
        N_PROFILES,
        len(dopants)
    ),
    dtype=np.float32
)

for i, d in enumerate(
    meta["dopant"]
):

    dopant_onehot[
        i,
        dopant_map[d]
    ] = 1.0


features_numeric = np.column_stack([

    np.log10(
        np.clip(
            meta["dose_cm2"].to_numpy(),
            1.0,
            None
        )
    ),

    meta["Rp_um"].to_numpy(),

    meta["sigma_um"].to_numpy(),

    meta["temperature_C"].to_numpy(),

    np.log10(
        np.clip(
            meta["time_s"].to_numpy(),
            1.0,
            None
        )
    )
])


# ============================================================
# SPLIT BY PROFILE
# ============================================================

indices = np.arange(
    N_PROFILES
)

train_idx, test_idx = train_test_split(
    indices,
    test_size=TEST_SIZE,
    random_state=SEED,
    shuffle=True
)

train_idx, val_idx = train_test_split(
    train_idx,
    test_size=VAL_SIZE / (1.0 - TEST_SIZE),
    random_state=SEED,
    shuffle=True
)


print()
print(
    "Train profiles:",
    len(train_idx)
)

print(
    "Validation profiles:",
    len(val_idx)
)

print(
    "Test profiles:",
    len(test_idx)
)


# ============================================================
# STANDARDIZE NUMERIC FEATURES
# ============================================================

scaler = StandardScaler()

numeric_train = scaler.fit_transform(
    features_numeric[
        train_idx
    ]
)

numeric_all = scaler.transform(
    features_numeric
).astype(
    np.float32
)


# ============================================================
# PROFILE FEATURES
#
# One input vector per profile.
#
# Output = entire 200-point concentration profile.
# ============================================================

X_profile = np.column_stack([
    dopant_onehot,
    numeric_all
]).astype(
    np.float32
)


Y_profile = targets


print()
print(
    "Input dimension:",
    X_profile.shape[1]
)

print(
    "Output dimension:",
    Y_profile.shape[1]
)


# ============================================================
# SANITY CHECK
# ============================================================

def check_finite(name, arr):

    arr = np.asarray(
        arr
    )

    print(
        f"{name}: "
        f"finite={np.isfinite(arr).all()} "
        f"min={np.nanmin(arr):.6e} "
        f"max={np.nanmax(arr):.6e}"
    )

    if not np.isfinite(arr).all():

        raise RuntimeError(
            f"{name} contains NaN or Inf."
        )


check_finite(
    "X_train",
    X_profile[train_idx]
)

check_finite(
    "Y_train",
    Y_profile[train_idx]
)

check_finite(
    "X_validation",
    X_profile[val_idx]
)

check_finite(
    "Y_validation",
    Y_profile[val_idx]
)


# ============================================================
# MODEL
# ============================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(
            X_profile.shape[1],
        )
    ),

    tf.keras.layers.Dense(
        256,
        activation="relu"
    ),

    tf.keras.layers.Dropout(
        0.05
    ),

    tf.keras.layers.Dense(
        256,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        256,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        512,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        N_POINTS,
        activation="linear"
    )
])


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-3,
        clipnorm=1.0
    ),

    loss="mse",

    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        )
    ]
)


# ============================================================
# GPU INFORMATION
# ============================================================

gpus = tf.config.list_physical_devices(
    "GPU"
)

print()

if gpus:

    print(
        "GPU detected:",
        gpus
    )

else:

    print(
        "WARNING: No GPU detected."
    )


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("TRAINING FINAL MULTI-PROFILE MODEL")
print("=" * 70)


callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=30,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=10,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(
            OUT / "best_model.keras"
        ),
        monitor="val_loss",
        save_best_only=True
    )
]


history = model.fit(

    X_profile[
        train_idx
    ],

    Y_profile[
        train_idx
    ],

    validation_data=(

        X_profile[
            val_idx
        ],

        Y_profile[
            val_idx
        ]

    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=callbacks,

    verbose=1
)


# ============================================================
# PREDICTION
# ============================================================

print()
print("=" * 70)
print("FINAL EVALUATION")
print("=" * 70)


pred_train = model.predict(
    X_profile[
        train_idx
    ],
    verbose=0
)

pred_val = model.predict(
    X_profile[
        val_idx
    ],
    verbose=0
)

pred_test = model.predict(
    X_profile[
        test_idx
    ],
    verbose=0
)


# ============================================================
# METRICS
# ============================================================

def metrics(
    true,
    pred
):

    true = np.asarray(
        true,
        dtype=np.float64
    )

    pred = np.asarray(
        pred,
        dtype=np.float64
    )

    mask = (
        np.isfinite(true)
        &
        np.isfinite(pred)
    )

    true = true[mask]
    pred = pred[mask]

    mae = np.mean(
        np.abs(
            true - pred
        )
    )

    rmse = np.sqrt(
        np.mean(
            (true - pred) ** 2
        )
    )

    ss_res = np.sum(
        (true - pred) ** 2
    )

    ss_tot = np.sum(
        (true - np.mean(true)) ** 2
    )

    r2 = (
        1.0
        -
        ss_res / ss_tot
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2)
    }


train_metrics = metrics(
    Y_profile[train_idx],
    pred_train
)

val_metrics = metrics(
    Y_profile[val_idx],
    pred_val
)

test_metrics = metrics(
    Y_profile[test_idx],
    pred_test
)


print()
print(
    "TRAIN"
)

print(
    train_metrics
)

print()
print(
    "VALIDATION"
)

print(
    val_metrics
)

print()
print(
    "TEST"
)

print(
    test_metrics
)


# ============================================================
# PER-DOPANT TEST METRICS
# ============================================================

print()
print("=" * 70)
print("PER-DOPANT TEST RESULTS")
print("=" * 70)

per_dopant = []

for dopant in dopants:

    local = np.where(
        meta.iloc[
            test_idx
        ]["dopant"].to_numpy()
        ==
        dopant
    )[0]

    if len(local) == 0:
        continue

    true_d = Y_profile[
        test_idx[local]
    ]

    pred_d = pred_test[
        local
    ]

    m = metrics(
        true_d,
        pred_d
    )

    per_dopant.append({

        "dopant":
            dopant,

        "n_profiles":
            int(len(local)),

        **m

    })

per_dopant_df = pd.DataFrame(
    per_dopant
)

print(
    per_dopant_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE METRICS
# ============================================================

all_metrics = {

    "train": train_metrics,

    "validation": val_metrics,

    "test": test_metrics,

    "per_dopant":
        per_dopant

}


with open(
    OUT / "metrics.json",
    "w"
) as f:

    json.dump(
        all_metrics,
        f,
        indent=2
    )


# ============================================================
# SAVE HISTORY
# ============================================================

pd.DataFrame(
    history.history
).to_csv(
    OUT / "training_history.csv",
    index=False
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

test_rows = []

for row_idx, profile_idx in enumerate(
    test_idx
):

    sid = meta.iloc[
        profile_idx
    ]["scenario_id"]

    dopant = meta.iloc[
        profile_idx
    ]["dopant"]

    for j in range(
        N_POINTS
    ):

        test_rows.append({

            "scenario_id":
                sid,

            "dopant":
                dopant,

            "depth_index":
                j,

            "depth_um":
                j
                *
                2.0
                /
                (N_POINTS - 1),

            "true_log10_C":
                Y_profile[
                    profile_idx,
                    j
                ],

            "pred_log10_C":
                pred_test[
                    row_idx,
                    j
                ]

        })


test_prediction_df = pd.DataFrame(
    test_rows
)

test_prediction_df.to_csv(
    OUT / "test_predictions.csv",
    index=False
)


# ============================================================
# SAVE PROFILE-LEVEL METRICS
# ============================================================

profile_errors = []

for row_idx, profile_idx in enumerate(
    test_idx
):

    true_p = Y_profile[
        profile_idx
    ]

    pred_p = pred_test[
        row_idx
    ]

    profile_errors.append({

        "scenario_id":
            meta.iloc[
                profile_idx
            ]["scenario_id"],

        "dopant":
            meta.iloc[
                profile_idx
            ]["dopant"],

        "temperature_C":
            meta.iloc[
                profile_idx
            ]["temperature_C"],

        "time_s":
            meta.iloc[
                profile_idx
            ]["time_s"],

        "mae_log10":
            float(
                np.mean(
                    np.abs(
                        true_p
                        -
                        pred_p
                    )
                )
            )

    })


pd.DataFrame(
    profile_errors
).to_csv(
    OUT / "test_profile_errors.csv",
    index=False
)


# ============================================================
# SAVE MODEL
# ============================================================

final_model_path = (
    OUT
    /
    "final_dopant_profile_model.keras"
)

model.save(
    final_model_path
)


# ============================================================
# SAVE SCALER PARAMETERS
# ============================================================

np.save(
    OUT / "feature_scaler_mean.npy",
    scaler.mean_
)

np.save(
    OUT / "feature_scaler_scale.npy",
    scaler.scale_
)


# ============================================================
# REPRESENTATIVE PROFILES
# ============================================================

import matplotlib.pyplot as plt

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 8)
)

axes = axes.ravel()


for ax_idx in range(
    min(
        4,
        len(test_idx)
    )
):

    profile_idx = test_idx[
        ax_idx
    ]

    pred_idx = ax_idx

    ax = axes[
        ax_idx
    ]

    depth_plot = np.linspace(
        0,
        2.0,
        N_POINTS
    )

    ax.semilogy(
        depth_plot,
        np.power(
            10.0,
            Y_profile[
                profile_idx
            ]
        ),
        label="Reference"
    )

    ax.semilogy(
        depth_plot,
        np.power(
            10.0,
            pred_test[
                pred_idx
            ]
        ),
        "--",
        label="Prediction"
    )

    ax.set_xlabel(
        "Depth (um)"
    )

    ax.set_ylabel(
        "Concentration (cm^-3)"
    )

    ax.set_title(
        str(
            meta.iloc[
                profile_idx
            ]["scenario_id"]
        )
    )

    ax.grid(
        True,
        alpha=0.25
    )

    ax.legend()


plt.tight_layout()

plt.savefig(
    OUT
    /
    "representative_test_profiles.png",
    dpi=180
)

plt.close()


# ============================================================
# ERROR VS DEPTH
# ============================================================

depth_mae = np.mean(
    np.abs(
        Y_profile[
            test_idx
        ]
        -
        pred_test
    ),
    axis=0
)

plt.figure(
    figsize=(8, 5)
)

plt.plot(
    np.linspace(
        0,
        2.0,
        N_POINTS
    ),
    depth_mae
)

plt.xlabel(
    "Depth (um)"
)

plt.ylabel(
    "MAE log10(C)"
)

plt.title(
    "Test error vs depth"
)

plt.grid(
    True,
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    OUT
    /
    "test_error_vs_depth.png",
    dpi=180
)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL MULTI-PROFILE MODEL COMPLETE")
print("=" * 70)

print(
    f"Profiles          : {N_PROFILES}"
)

print(
    f"Train             : {len(train_idx)}"
)

print(
    f"Validation        : {len(val_idx)}"
)

print(
    f"Test              : {len(test_idx)}"
)

print(
    f"Test R2           : "
    f"{test_metrics['r2']:.8f}"
)

print(
    f"Test MAE          : "
    f"{test_metrics['mae']:.8f}"
)

print(
    f"Test RMSE         : "
    f"{test_metrics['rmse']:.8f}"
)

print()
print(
    "Saved model:"
)

print(
    final_model_path
)

print()
print(
    "Saved metrics:"
)

print(
    OUT / "metrics.json"
)

print()
print(
    "Saved predictions:"
)

print(
    OUT / "test_predictions.csv"
)

print()
print(
    "DONE."
)
