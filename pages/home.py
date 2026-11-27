import streamlit as st


st.set_page_config(
    page_title="Dopant Diffusion AI",
    page_icon="🧪",
    layout="wide",
)


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

st.title("🧪 Dopant Diffusion AI")

st.subheader(
    "Interactive semiconductor diffusion simulation"
)

st.write(
    "Predict dopant concentration profiles from implant and "
    "annealing conditions using our trained machine-learning model."
)


# ------------------------------------------------------------
# Main action
# ------------------------------------------------------------

st.divider()

st.header("Run a Diffusion Simulation")

st.write(
    "Choose process parameters, generate a predicted profile, "
    "and inspect the resulting concentration distribution."
)

if st.button(
    "🚀 Open Diffusion Simulator",
    type="primary",
    use_container_width=True,
):
    st.switch_page("pages/01_AI_Predictor.py")


# ------------------------------------------------------------
# Key project numbers
# ------------------------------------------------------------

st.divider()

st.header("Platform")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric(
        "Profiles",
        "5,000",
    )

with c2:
    st.metric(
        "Data points",
        "1,000,000",
    )

with c3:
    st.metric(
        "Dopants",
        "4",
    )

with c4:
    st.metric(
        "TCAD cases",
        "192",
    )


# ------------------------------------------------------------
# Supported dopants
# ------------------------------------------------------------

st.divider()

st.header("Supported Dopants")

d1, d2, d3, d4 = st.columns(4)

with d1:
    st.subheader("B")
    st.caption("Boron")

with d2:
    st.subheader("P")
    st.caption("Phosphorus")

with d3:
    st.subheader("As")
    st.caption("Arsenic")

with d4:
    st.subheader("Sb")
    st.caption("Antimony")


# ------------------------------------------------------------
# Supported process window
# ------------------------------------------------------------

st.divider()

st.header("Supported Process Window")

left, right = st.columns(2)

with left:

    st.write("**Temperature**")
    st.write("700 – 1200 °C")

    st.write("**Anneal time**")
    st.write("60 – 28,800 s")

    st.write("**Implant dose**")
    st.write("10¹³ – 5×10¹⁵ cm⁻²")


with right:

    st.write("**Projected range, Rp**")
    st.write("0.03 – 0.25 µm")

    st.write("**Straggle, σ**")
    st.write("0.006 – 0.0875 µm")

    st.write("**Profile resolution**")
    st.write("200 depth points")


# ------------------------------------------------------------
# Model benchmark
# ------------------------------------------------------------

st.divider()

st.header("Model Benchmark")

st.write(
    "Held-out test performance on the MATLAB-generated dataset."
)

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "R²",
        "0.999903",
    )

with m2:
    st.metric(
        "MAE",
        "0.045900",
    )

with m3:
    st.metric(
        "RMSE",
        "0.083006",
    )


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

st.divider()

st.header("Independent Validation")

st.write(
    "The model was additionally evaluated against 192 independent "
    "Sentaurus TCAD diffusion scenarios."
)

st.metric(
    "TCAD R²",
    "-1.001744",
)

st.caption(
    "The TCAD result indicates a substantial simulation-domain gap "
    "between the MATLAB training distribution and the independent "
    "Sentaurus profiles."
)


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "Dopant Diffusion AI • Machine Learning • Physics • TCAD"
)
