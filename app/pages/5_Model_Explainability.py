
import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Model Explainability",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Model Explainability – SHAP")
st.write(
    "Understand which customer features influence the "
    "machine learning model's churn predictions."
)

# Project root directory
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "reports", "experiment_results"
)

FIGURES_DIR = os.path.join(
    BASE_DIR, "reports", "figures"
)

# Load SHAP feature importance
importance_path = os.path.join(
    RESULTS_DIR, "shap_feature_importance.csv"
)

if os.path.exists(importance_path):

    importance_df = pd.read_csv(importance_path)

    st.subheader("1. Global Feature Importance")

    st.write(
        "This table shows the features that had the "
        "strongest influence on model predictions."
    )

    st.dataframe(
        importance_df,
        use_container_width=True
    )

    st.download_button(
        "Download SHAP Feature Importance",
        data=importance_df.to_csv(index=False),
        file_name="shap_feature_importance.csv",
        mime="text/csv"
    )

else:
    st.warning("SHAP feature importance file was not found.")

st.divider()

# Global SHAP bar plot
st.subheader("2. SHAP Global Feature Importance")

global_plot = os.path.join(
    FIGURES_DIR,
    "shap_global_feature_importance.png"
)

if os.path.exists(global_plot):
    st.image(
        global_plot,
        caption="Global SHAP Feature Importance",
        use_container_width=True
    )
else:
    st.warning("Global SHAP plot was not found.")

st.divider()

# SHAP beeswarm plot
st.subheader("3. SHAP Summary – Beeswarm Plot")

beeswarm_plot = os.path.join(
    FIGURES_DIR,
    "shap_summary_beeswarm.png"
)

if os.path.exists(beeswarm_plot):
    st.image(
        beeswarm_plot,
        caption="SHAP Summary Beeswarm Plot",
        use_container_width=True
    )
else:
    st.warning("SHAP beeswarm plot was not found.")

st.divider()

st.subheader("4. Understanding SHAP")

st.markdown("""
- **SHAP value:** Measures how much a feature contributes to a prediction.
- **Positive SHAP value:** Pushes the prediction towards churn.
- **Negative SHAP value:** Pushes the prediction away from churn.
- **Global explanation:** Shows which features influence predictions across many customers.
- **Individual explanation:** Explains the prediction for one particular customer.

These explanations describe the model's behaviour. They do not prove
that a feature causes customer churn.
""")
