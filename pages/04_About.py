import streamlit as st


st.set_page_config(
    page_title="About | Dopant Diffusion AI",
    page_icon="ℹ️",
    layout="wide",
)


# ============================================================
# HEADER
# ============================================================

st.title("ℹ️ About Dopant Diffusion AI")

st.write(
    "A machine-learning based semiconductor dopant diffusion "
    "simulation platform."
)

st.divider()


# ============================================================
# PLATFORM
# ============================================================

st.subheader("What this platform does")

st.write(
    """
    Dopant Diffusion AI predicts semiconductor dopant concentration
    profiles from implant and annealing process conditions.

    The trained model accepts:
    """
)

st.code(
    """
Dopant
Dose
Projected range (Rp)
Straggle (σ)
Temperature
Anneal time
""",
    language="text",
)

st.write(
    "and produces a concentration-versus-depth profile."
)


# ============================================================
# MODEL
# ============================================================

st.divider()

st.subheader("Machine-learning model")

left, right = st.columns(2)

with left:

    st.write("**Training dataset**")
    st.write("5,000 MATLAB-generated diffusion profiles")

    st.write("**Depth resolution**")
    st.write("200 points per profile")

    st.write("**Dopants**")
    st.write("B · P · As · Sb")


with right:

    st.write("**Test R²**")
    st.write("0.999903")

    st.write("**Test MAE**")
    st.write("0.045900 log₁₀(C)")

    st.write("**Test RMSE**")
    st.write("0.083006 log₁₀(C)")


# ============================================================
# PROCESS WINDOW
# ============================================================

st.divider()

st.subheader("Supported process window")

process = {
    "Parameter": [
        "Temperature",
        "Anneal time",
        "Dose",
        "Projected range (Rp)",
        "Straggle (σ)",
    ],
    "Range": [
        "700–1200 °C",
        "60–28,800 s",
        "1×10¹³–5×10¹⁵ cm⁻²",
        "0.03–0.25 µm",
        "0.006–0.0875 µm",
    ],
}

st.table(process)


# ============================================================
# VALIDATION
# ============================================================

st.divider()

st.subheader("Independent validation")

st.write(
    """
    The model was also evaluated against 192 independent Sentaurus TCAD
    boron diffusion scenarios.

    The independent evaluation produced:
    """
)

v1, v2, v3 = st.columns(3)

with v1:
    st.metric(
        "TCAD R²",
        "-1.001744",
    )

with v2:
    st.metric(
        "TCAD MAE",
        "1.980241",
    )

with v3:
    st.metric(
        "TCAD RMSE",
        "3.719481",
    )

st.warning(
    "The TCAD results show a substantial simulation-domain gap. "
    "The current model should therefore be treated as a surrogate "
    "for the MATLAB-generated distribution rather than as a validated "
    "replacement for Sentaurus TCAD."
)


# ============================================================
# MODEL INPUT
# ============================================================

st.divider()

st.subheader("Model input order")

st.code(
    """
[B, P, As, Sb,
 log10(dose),
 Rp,
 sigma,
 temperature,
 log10(time)]
""",
    language="text",
)

st.caption(
    "The four dopant indicators are one-hot encoded. "
    "The five continuous process variables are standardized "
    "using the saved training scaler."
)


# ============================================================
# TECHNOLOGY STACK
# ============================================================

st.divider()

st.subheader("Technology")

st.write(
    "Python · TensorFlow / Keras · Streamlit · MATLAB · Sentaurus TCAD"
)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Dopant Diffusion AI • ML + Physics + TCAD"
)
