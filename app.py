import streamlit as st


# ============================================================
# WEBSITE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Dopant Diffusion AI",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PAGE DEFINITIONS
# ============================================================

home = st.Page(
    "pages/home.py",
    title="Home",
    icon="🏠",
    url_path="home",
    default=True,
)

simulator = st.Page(
    "pages/01_AI_Predictor.py",
    title="Simulator",
    icon="🧪",
    url_path="simulator",
)

results = st.Page(
    "pages/02_Model_Performance.py",
    title="Results",
    icon="📊",
    url_path="results",
)

validation = st.Page(
    "pages/03_Validation.py",
    title="Validation",
    icon="💻",
    url_path="validation",
)

about = st.Page(
    "pages/04_About.py",
    title="About",
    icon="ℹ️",
    url_path="about",
)


# ============================================================
# NAVIGATION
# ============================================================

page = st.navigation(
    {
        "Dopant Diffusion AI": [
            home,
            simulator,
            results,
            validation,
            about,
        ]
    },
    position="sidebar",
)


# ============================================================
# RUN PAGE
# ============================================================

page.run()
