import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Simulator | Dopant Diffusion AI",
    page_icon="🧪",
    layout="wide",
)


# ============================================================
# MODEL FILES
# ============================================================

MODEL_PATH = (
    "ml_results/final_multiprofile_model_v2/"
    "final_dopant_profile_model.keras"
)

MEAN_PATH = (
    "ml_results/final_multiprofile_model_v2/"
    "feature_scaler_mean.npy"
)

SCALE_PATH = (
    "ml_results/final_multiprofile_model_v2/"
    "feature_scaler_scale.npy"
)

TEST_PATH = (
    "ml_results/final_multiprofile_model_v2/"
    "test_predictions.csv"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
    )


@st.cache_resource
def load_scaler():

    if not os.path.exists(MEAN_PATH):
        raise FileNotFoundError(
            f"Scaler mean not found:\n{MEAN_PATH}"
        )

    if not os.path.exists(SCALE_PATH):
        raise FileNotFoundError(
            f"Scaler scale not found:\n{SCALE_PATH}"
        )

    mean = np.load(MEAN_PATH)
    scale = np.load(SCALE_PATH)

    return mean, scale


@st.cache_data
def load_test_data():

    if os.path.exists(TEST_PATH):
        return pd.read_csv(TEST_PATH)

    return None


model = load_model()
feature_mean, feature_scale = load_scaler()
test_data = load_test_data()


# ============================================================
# DEPTH GRID
# ============================================================

def get_depth_grid(data):

    if data is not None:

        possible_columns = [
            "depth_um",
            "depth",
            "x_um",
            "x",
            "Depth_um",
            "Depth",
        ]

        for column in possible_columns:

            if column in data.columns:

                values = np.sort(
                    data[column]
                    .dropna()
                    .unique()
                )

                if len(values) >= 2:
                    return values

    # Final fallback.
    # The model produces 200 profile points.
    return np.linspace(
        0.0,
        1.0,
        200,
    )


depth_um = get_depth_grid(test_data)


# ============================================================
# FEATURE CREATION
# ============================================================

def build_features(
    dopant,
    dose,
    rp,
    sigma,
    temperature,
    time_s,
):
    """
    Exact model feature order:

    [B, P, As, Sb,
     log10(dose),
     Rp,
     sigma,
     temperature,
     log10(time)]
    """

    dopants = [
        "B",
        "P",
        "As",
        "Sb",
    ]

    one_hot = np.array(
        [
            1.0 if dopant == d else 0.0
            for d in dopants
        ],
        dtype=np.float32,
    )

    numeric = np.array(
        [
            np.log10(dose),
            rp,
            sigma,
            temperature,
            np.log10(time_s),
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [
            one_hot,
            numeric,
        ]
    )


# ============================================================
# FEATURE SCALING
# ============================================================

def scale_features(features):
    """
    The saved scaler was fitted only to the five numeric
    features.

    Therefore:

        B/P/As/Sb -> unchanged
        numeric features -> standardized
    """

    features = np.asarray(
        features,
        dtype=np.float32,
    )

    if len(features) != 9:

        raise ValueError(
            f"Expected 9 features, got {len(features)}."
        )

    if len(feature_mean) != 5:

        raise ValueError(
            "Expected 5 scaler means."
        )

    if len(feature_scale) != 5:

        raise ValueError(
            "Expected 5 scaler scales."
        )

    dopant_features = features[:4]
    numeric_features = features[4:]

    scaled_numeric = (
        numeric_features - feature_mean
    ) / feature_scale

    return np.concatenate(
        [
            dopant_features,
            scaled_numeric,
        ]
    ).astype(np.float32)


# ============================================================
# HEADER
# ============================================================

st.title("🧪 Diffusion Simulator")

st.write(
    "Enter semiconductor process conditions and generate "
    "an AI-predicted dopant concentration profile."
)

st.divider()


# ============================================================
# INPUT / OUTPUT
# ============================================================

input_col, result_col = st.columns(
    [0.36, 0.64],
    gap="large",
)


# ============================================================
# INPUT PANEL
# ============================================================

with input_col:

    st.subheader("Process Parameters")

    dopant = st.selectbox(
        "Dopant",
        [
            "B",
            "P",
            "As",
            "Sb",
        ],
        format_func=lambda value: {
            "B": "B — Boron",
            "P": "P — Phosphorus",
            "As": "As — Arsenic",
            "Sb": "Sb — Antimony",
        }[value],
    )

    dose = st.number_input(
        "Implant dose (cm⁻²)",
        min_value=1e13,
        max_value=5e15,
        value=1e14,
        step=1e13,
        format="%.3e",
        help="Training range: 1×10¹³ to 5×10¹⁵ cm⁻²",
    )

    rp = st.number_input(
        "Projected range Rp (µm)",
        min_value=0.03,
        max_value=0.25,
        value=0.14,
        step=0.001,
        format="%.4f",
        help="Training range: 0.03–0.25 µm",
    )

    sigma = st.number_input(
        "Straggle σ (µm)",
        min_value=0.006,
        max_value=0.0875,
        value=0.05,
        step=0.001,
        format="%.4f",
        help="Training range: 0.006–0.0875 µm",
    )

    temperature = st.slider(
        "Annealing temperature (°C)",
        min_value=700,
        max_value=1200,
        value=1000,
        step=10,
        help="Training range: 700–1200 °C",
    )

    time_s = st.number_input(
        "Annealing time (s)",
        min_value=60,
        max_value=28800,
        value=3600,
        step=60,
        help="Training range: 60–28,800 s",
    )

    st.write("")

    run_prediction = st.button(
        "🚀 Run Simulation",
        type="primary",
        use_container_width=True,
    )

    st.caption(
        "Predictions are intended for the parameter window "
        "represented in the MATLAB training dataset."
    )


# ============================================================
# RESULT PANEL
# ============================================================

with result_col:

    st.subheader("Predicted Profile")

    if not run_prediction:

        st.info(
            "Choose the process conditions and click "
            "**Run Simulation**."
        )

        st.write(
            "**Model:** Final multi-profile neural network"
        )

        st.write(
            "**Output:** 200-point concentration-depth profile"
        )

        st.write(
            "**Supported dopants:** B, P, As, Sb"
        )

    else:

        try:

            # ------------------------------------------------
            # BUILD INPUT
            # ------------------------------------------------

            raw_features = build_features(
                dopant=dopant,
                dose=dose,
                rp=rp,
                sigma=sigma,
                temperature=temperature,
                time_s=time_s,
            )

            scaled_features = scale_features(
                raw_features
            )

            X = scaled_features.reshape(
                1,
                -1,
            )

            # ------------------------------------------------
            # MODEL PREDICTION
            # ------------------------------------------------

            prediction = model.predict(
                X,
                verbose=0,
            )

            predicted_log10 = np.asarray(
                prediction
            ).reshape(-1)

            # ------------------------------------------------
            # MATCH DEPTH AND PROFILE LENGTH
            # ------------------------------------------------

            n = min(
                len(predicted_log10),
                len(depth_um),
            )

            predicted_log10 = (
                predicted_log10[:n]
            )

            plot_depth = depth_um[:n]

            # ------------------------------------------------
            # CONVERT LOG10(C) -> C
            # ------------------------------------------------

            concentration = (
                10.0 ** predicted_log10
            )

            # ------------------------------------------------
            # PEAK
            # ------------------------------------------------

            peak_index = int(
                np.argmax(
                    concentration
                )
            )

            peak_concentration = float(
                concentration[peak_index]
            )

            peak_depth = float(
                plot_depth[peak_index]
            )

            # ------------------------------------------------
            # STATUS
            # ------------------------------------------------

            st.success(
                "Simulation completed successfully."
            )

            # ------------------------------------------------
            # SUMMARY
            # ------------------------------------------------

            m1, m2, m3 = st.columns(3)

            with m1:

                st.metric(
                    "Peak concentration",
                    f"{peak_concentration:.3e}",
                )

            with m2:

                st.metric(
                    "Peak depth",
                    f"{peak_depth:.4f} µm",
                )

            with m3:

                st.metric(
                    "Profile points",
                    str(n),
                )

            # ------------------------------------------------
            # INTERACTIVE LOG PROFILE
            # ------------------------------------------------

            st.markdown("#### Concentration Profile")

            fig_log = go.Figure()

            fig_log.add_trace(
                go.Scatter(
                    x=plot_depth,
                    y=predicted_log10,
                    mode="lines",
                    name=f"{dopant} profile",
                    line=dict(
                        width=3,
                    ),
                    hovertemplate=(
                        "Depth: %{x:.4f} µm"
                        "<br>"
                        "log₁₀(C): %{y:.4f}"
                        "<extra></extra>"
                    ),
                )
            )

            fig_log.add_trace(
                go.Scatter(
                    x=[peak_depth],
                    y=[predicted_log10[peak_index]],
                    mode="markers",
                    name="Peak",
                    marker=dict(
                        size=9,
                    ),
                    hovertemplate=(
                        "Peak depth: "
                        f"{peak_depth:.4f} µm"
                        "<br>"
                        "Peak concentration: "
                        f"{peak_concentration:.4e} cm⁻³"
                        "<extra></extra>"
                    ),
                )
            )

            fig_log.update_layout(
                height=500,
                margin=dict(
                    l=20,
                    r=20,
                    t=30,
                    b=20,
                ),
                xaxis_title="Depth (µm)",
                yaxis_title="log₁₀(C) (cm⁻³)",
                hovermode="x",
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0,
                ),
            )

            st.plotly_chart(
                fig_log,
                use_container_width=True,
            )

            # ------------------------------------------------
            # LINEAR CONCENTRATION
            # ------------------------------------------------

            with st.expander(
                "View linear concentration profile"
            ):

                fig_linear = go.Figure()

                fig_linear.add_trace(
                    go.Scatter(
                        x=plot_depth,
                        y=concentration,
                        mode="lines",
                        name=f"{dopant} concentration",
                        line=dict(
                            width=3,
                        ),
                        hovertemplate=(
                            "Depth: %{x:.4f} µm"
                            "<br>"
                            "C: %{y:.4e} cm⁻³"
                            "<extra></extra>"
                        ),
                    )
                )

                fig_linear.update_layout(
                    height=450,
                    margin=dict(
                        l=20,
                        r=20,
                        t=30,
                        b=20,
                    ),
                    xaxis_title="Depth (µm)",
                    yaxis_title="Concentration (cm⁻³)",
                    hovermode="x",
                )

                st.plotly_chart(
                    fig_linear,
                    use_container_width=True,
                )

            # ------------------------------------------------
            # CONDITIONS
            # ------------------------------------------------

            st.markdown(
                "#### Simulation Conditions"
            )

            condition_col1, condition_col2 = (
                st.columns(2)
            )

            with condition_col1:

                st.write(
                    f"**Dopant:** {dopant}"
                )

                st.write(
                    f"**Dose:** {dose:.3e} cm⁻²"
                )

                st.write(
                    f"**Rp:** {rp:.4f} µm"
                )

            with condition_col2:

                st.write(
                    f"**σ:** {sigma:.4f} µm"
                )

                st.write(
                    f"**Temperature:** {temperature} °C"
                )

                st.write(
                    f"**Time:** {time_s:.0f} s"
                )

            # ------------------------------------------------
            # DOWNLOAD
            # ------------------------------------------------

            output = pd.DataFrame(
                {
                    "depth_um": plot_depth,
                    "log10_concentration": (
                        predicted_log10
                    ),
                    "concentration_cm3": (
                        concentration
                    ),
                }
            )

            csv_bytes = output.to_csv(
                index=False
            ).encode(
                "utf-8"
            )

            st.download_button(
                "⬇️ Download Profile CSV",
                data=csv_bytes,
                file_name=(
                    f"{dopant}_diffusion_profile.csv"
                ),
                mime="text/csv",
                use_container_width=True,
            )

            # ------------------------------------------------
            # DEBUG / MODEL INPUT
            # ------------------------------------------------

            with st.expander(
                "View model input"
            ):

                feature_table = pd.DataFrame(
                    {
                        "Feature": [
                            "B",
                            "P",
                            "As",
                            "Sb",
                            "log10(dose)",
                            "Rp",
                            "sigma",
                            "temperature",
                            "log10(time)",
                        ],
                        "Before scaling": raw_features,
                        "Sent to model": scaled_features,
                    }
                )

                st.dataframe(
                    feature_table,
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as exc:

            st.error(
                "Simulation failed."
            )

            st.exception(exc)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Dopant Diffusion AI • Prediction powered by the "
    "final multi-profile Keras model"
)
