import json
import os

import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Validation | Dopant Diffusion AI",
    page_icon="💻",
    layout="wide",
)


# ============================================================
# PATHS
# ============================================================

VALIDATION_DIR = (
    "ml_results/tcad_external_validation_v3"
)

SUMMARY_PATH = os.path.join(
    VALIDATION_DIR,
    "tcad_validation_summary.json",
)

TEMPERATURE_PATH = os.path.join(
    VALIDATION_DIR,
    "tcad_temperature_metrics.csv",
)

TIME_PATH = os.path.join(
    VALIDATION_DIR,
    "tcad_time_metrics.csv",
)

TILT_PATH = os.path.join(
    VALIDATION_DIR,
    "tcad_tilt_metrics.csv",
)

PARAMETERS_PATH = os.path.join(
    VALIDATION_DIR,
    "tcad_extracted_parameters.csv",
)

POINTS_PATH = os.path.join(
    VALIDATION_DIR,
    "tcad_point_predictions.csv",
)


# ============================================================
# HEADER
# ============================================================

st.title("💻 Independent Validation")

st.write(
    "Evaluation of the MATLAB-trained model against independent "
    "Sentaurus TCAD diffusion profiles."
)

st.divider()


# ============================================================
# HEADLINE RESULT
# ============================================================

st.subheader("Independent TCAD Result")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "R²",
        "-1.001744",
    )

with c2:
    st.metric(
        "MAE",
        "1.980241",
    )

with c3:
    st.metric(
        "RMSE",
        "3.719481",
    )


st.caption(
    "Errors are reported in log₁₀ concentration space."
)


# ============================================================
# TEST SET SIZE
# ============================================================

st.divider()

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric(
        "TCAD scenarios",
        "192",
    )

with c2:
    st.metric(
        "Profile points",
        "3,840",
    )

with c3:
    st.metric(
        "Dopant",
        "Boron",
    )

with c4:
    st.metric(
        "Dose",
        "1×10¹⁴ cm⁻²",
    )


# ============================================================
# TCAD CONDITIONS
# ============================================================

st.divider()

st.subheader("TCAD Conditions")

left, right = st.columns(2)

with left:

    st.write("**Temperature**")
    st.write("850–1000 °C")

    st.write("**Anneal time**")
    st.write("10–30 min")

    st.write("**Implant energy**")
    st.write("30 keV")


with right:

    st.write("**Tilt**")
    st.write("0–7°")

    st.write("**Rotation**")
    st.write("0° or 90°")

    st.write("**Dopant**")
    st.write("Boron")


# ============================================================
# TEMPERATURE
# ============================================================

st.divider()

st.subheader("Performance by Temperature")

if os.path.exists(TEMPERATURE_PATH):

    temperature_df = pd.read_csv(
        TEMPERATURE_PATH
    )

    st.dataframe(
        temperature_df,
        use_container_width=True,
        hide_index=True,
    )

else:

    temperature_df = pd.DataFrame(
        {
            "Temperature (°C)": [
                850,
                900,
                950,
                1000,
            ],
            "MAE log10(C)": [
                2.237782,
                2.156201,
                1.970417,
                1.556562,
            ],
            "RMSE log10(C)": [
                4.351231,
                4.077104,
                3.513575,
                2.727080,
            ],
            "R²": [
                -1.819279,
                -1.378549,
                -0.728984,
                -0.097816,
            ],
        }
    )

    st.dataframe(
        temperature_df,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TIME
# ============================================================

st.divider()

st.subheader("Performance by Anneal Time")

if os.path.exists(TIME_PATH):

    time_df = pd.read_csv(
        TIME_PATH
    )

    st.dataframe(
        time_df,
        use_container_width=True,
        hide_index=True,
    )

else:

    time_df = pd.DataFrame(
        {
            "Anneal time (min)": [
                10,
                20,
                30,
            ],
            "MAE log10(C)": [
                2.046823,
                1.935057,
                1.958842,
            ],
            "RMSE log10(C)": [
                3.896488,
                3.662056,
                3.593097,
            ],
            "R²": [
                -1.161413,
                -0.940783,
                -0.900156,
            ],
        }
    )

    st.dataframe(
        time_df,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# TILT
# ============================================================

st.divider()

st.subheader("Performance by Implant Tilt")

if os.path.exists(TILT_PATH):

    tilt_df = pd.read_csv(
        TILT_PATH
    )

    st.dataframe(
        tilt_df,
        use_container_width=True,
        hide_index=True,
    )

else:

    tilt_df = pd.DataFrame(
        {
            "Tilt (°)": [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
            ],
            "R²": [
                -1.150358,
                -0.777251,
                -1.080650,
                -1.048060,
                -1.018299,
                -0.997755,
                -0.984170,
                -0.974782,
            ],
        }
    )

    st.dataframe(
        tilt_df,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# EFFECTIVE Rp / SIGMA
# ============================================================

st.divider()

st.subheader("TCAD Profile Parameters")

st.write(
    "Effective Rp and σ were extracted from the TCAD as-implanted "
    "boron profiles using concentration-weighted moments."
)

if os.path.exists(PARAMETERS_PATH):

    parameters_df = pd.read_csv(
        PARAMETERS_PATH
    )

    st.dataframe(
        parameters_df.head(50),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Showing the first 50 extracted TCAD cases."
    )

else:

    st.info(
        "tcad_extracted_parameters.csv was not found."
    )


# ============================================================
# DOMAIN GAP
# ============================================================

st.divider()

st.subheader("Training-Domain Comparison")

c1, c2 = st.columns(2)

with c1:

    st.write("### MATLAB training range")

    st.write(
        "**Rp:** 0.03–0.25 µm"
    )

    st.write(
        "**σ:** 0.006–0.0875 µm"
    )

    st.write(
        "**Temperature:** 700–1200 °C"
    )


with c2:

    st.write("### TCAD-derived range")

    st.write(
        "**Rp:** approximately 0.139–0.232 µm"
    )

    st.write(
        "**σ:** approximately 0.0728–0.1133 µm"
    )

    st.write(
        "**Temperature:** 850–1000 °C"
    )


st.warning(
    """
    The TCAD results cannot be explained solely by σ extrapolation.
    A subset of the TCAD profiles falls inside the MATLAB parameter range,
    yet those profiles also show poor predictive agreement. This indicates
    a broader simulation/domain gap between the MATLAB-generated profiles
    and the independent Sentaurus profiles.
    """
)


# ============================================================
# DATA ACCESS
# ============================================================

st.divider()

with st.expander("View point-level TCAD predictions"):

    if os.path.exists(POINTS_PATH):

        points_df = pd.read_csv(
            POINTS_PATH
        )

        st.dataframe(
            points_df.head(500),
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Showing the first 500 point-level predictions."
        )

    else:

        st.info(
            "tcad_point_predictions.csv was not found."
        )


# ============================================================
# CONCLUSION
# ============================================================

st.divider()

st.subheader("Validation Summary")

st.write(
    """
    The final neural network performs extremely well on the held-out
    MATLAB-generated test distribution, but its independent Sentaurus TCAD
    evaluation is substantially poorer.

    This comparison therefore demonstrates that the current model is a good
    surrogate for the MATLAB-generated distribution, while additional
    domain adaptation, TCAD-generated training data, or a physics-informed
    bridge would be needed before treating it as a validated TCAD replacement.
    """
)
