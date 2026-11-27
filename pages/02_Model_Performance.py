import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Results | Dopant Diffusion AI",
    page_icon="📊",
    layout="wide",
)


RESULTS_DIR = "ml_results/final_multiprofile_model_v2"

HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "training_history.csv",
)

PROFILE_PLOT_PATH = os.path.join(
    RESULTS_DIR,
    "representative_test_profiles.png",
)

ERROR_PLOT_PATH = os.path.join(
    RESULTS_DIR,
    "test_error_vs_depth.png",
)

ERROR_TABLE_PATH = os.path.join(
    RESULTS_DIR,
    "test_profile_errors.csv",
)


# ============================================================
# HEADER
# ============================================================

st.title("📊 Model Results")

st.write(
    "Performance of the final neural-network model on the "
    "held-out MATLAB diffusion dataset."
)

st.divider()


# ============================================================
# TOP METRICS
# ============================================================

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "R²",
        "0.999903",
    )

with c2:
    st.metric(
        "MAE",
        "0.045900",
        help="Mean absolute error in log10 concentration.",
    )

with c3:
    st.metric(
        "RMSE",
        "0.083006",
        help="Root mean squared error in log10 concentration.",
    )


st.caption(
    "Evaluation is on 500 unseen MATLAB-generated profiles."
)


# ============================================================
# DATASET SUMMARY
# ============================================================

st.divider()

st.subheader("Dataset")

d1, d2, d3, d4 = st.columns(4)

with d1:
    st.metric("Profiles", "5,000")

with d2:
    st.metric("Test profiles", "500")

with d3:
    st.metric("Points / profile", "200")

with d4:
    st.metric("Dopants", "4")


# ============================================================
# DOPANT PERFORMANCE
# ============================================================

st.divider()

st.subheader("Performance by Dopant")

dopant_df = pd.DataFrame(
    {
        "Dopant": ["B", "P", "As", "Sb"],
        "R²": [
            0.999918,
            0.999911,
            0.999892,
            0.999874,
        ],
        "MAE log10(C)": [
            0.043629,
            0.045611,
            0.047650,
            0.047118,
        ],
        "RMSE log10(C)": [
            0.076806,
            0.079773,
            0.086362,
            0.089900,
        ],
        "Test profiles": [
            141,
            122,
            126,
            111,
        ],
    }
)

st.dataframe(
    dopant_df,
    use_container_width=True,
    hide_index=True,
)


# ============================================================
# PROFILE RESULTS
# ============================================================

st.divider()

st.subheader("Representative Predictions")

if os.path.exists(PROFILE_PLOT_PATH):

    st.image(
        PROFILE_PLOT_PATH,
        use_container_width=True,
    )

else:

    st.warning(
        "Representative prediction plot not found."
    )


# ============================================================
# ERROR VS DEPTH
# ============================================================

st.divider()

st.subheader("Prediction Error vs Depth")

if os.path.exists(ERROR_PLOT_PATH):

    st.image(
        ERROR_PLOT_PATH,
        use_container_width=True,
    )

else:

    st.warning(
        "Error-vs-depth plot not found."
    )


# ============================================================
# TRAINING HISTORY
# ============================================================

st.divider()

st.subheader("Training Progress")

if os.path.exists(HISTORY_PATH):

    history = pd.read_csv(
        HISTORY_PATH
    )

    # Identify epoch column
    epoch_column = None

    for column in history.columns:

        if column.lower() == "epoch":
            epoch_column = column
            break

    # Identify loss columns
    loss_columns = [
        column
        for column in history.columns
        if column.lower() == "loss"
    ]

    validation_loss_columns = [
        column
        for column in history.columns
        if "val" in column.lower()
        and "loss" in column.lower()
    ]

    if loss_columns:

        fig, ax = plt.subplots(
            figsize=(10, 4.5)
        )

        x = (
            history[epoch_column]
            if epoch_column is not None
            else range(1, len(history) + 1)
        )

        ax.plot(
            x,
            history[loss_columns[0]],
            linewidth=2,
            label="Training",
        )

        if validation_loss_columns:

            ax.plot(
                x,
                history[
                    validation_loss_columns[0]
                ],
                linewidth=2,
                label="Validation",
            )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training History")

        ax.grid(
            True,
            alpha=0.25,
        )

        ax.legend()

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True,
        )

else:

    st.info(
        "Training history file not found."
    )


# ============================================================
# PROFILE-LEVEL ERROR TABLE
# ============================================================

st.divider()

with st.expander("View test-profile error data"):

    if os.path.exists(ERROR_TABLE_PATH):

        error_df = pd.read_csv(
            ERROR_TABLE_PATH
        )

        st.dataframe(
            error_df,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "Test-profile error file not found."
        )


# ============================================================
# IMPORTANT NOTE
# ============================================================

st.divider()

st.info(
    """
    **Important:** These metrics describe the held-out MATLAB-generated
    test distribution. Independent Sentaurus TCAD validation is reported
    separately because it represents a different simulation domain.
    """
)
