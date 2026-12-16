
import streamlit as st
import pandas as pd
import os
import streamlit.components.v1 as components

st.set_page_config(
    page_title="Data Drift Monitoring",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Drift Monitoring")
st.write(
    "Monitor changes in customer data distributions "
    "using the Evidently data drift report."
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "reports", "experiment_results"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

# Dataset paths
reference_path = os.path.join(
    PROCESSED_DIR,
    "drift_reference_data.csv"
)

current_path = os.path.join(
    PROCESSED_DIR,
    "drift_current_data.csv"
)

# Report path
report_path = os.path.join(
    RESULTS_DIR,
    "data_drift_report.html"
)

st.subheader("1. Dataset Comparison")

col1, col2 = st.columns(2)

with col1:
    if os.path.exists(reference_path):
        reference_df = pd.read_csv(reference_path)
        st.metric("Reference Records", f"{len(reference_df):,}")
        st.caption("Reference dataset")
    else:
        st.warning("Reference dataset not found.")

with col2:
    if os.path.exists(current_path):
        current_df = pd.read_csv(current_path)
        st.metric("Current Records", f"{len(current_df):,}")
        st.caption("Comparison dataset")
    else:
        st.warning("Current dataset not found.")

st.divider()

st.subheader("2. Reference Dataset Preview")

if os.path.exists(reference_path):
    st.dataframe(
        reference_df.head(10),
        use_container_width=True
    )

st.subheader("3. Current Dataset Preview")

if os.path.exists(current_path):
    st.dataframe(
        current_df.head(10),
        use_container_width=True
    )

st.divider()

st.subheader("4. Evidently Data Drift Report")

if os.path.exists(report_path):

    with open(report_path, "r", encoding="utf-8") as file:
        report_html = file.read()

    components.html(
        report_html,
        height=800,
        scrolling=True
    )

    with open(report_path, "rb") as file:
        st.download_button(
            "Download Complete Drift Report",
            data=file.read(),
            file_name="data_drift_report.html",
            mime="text/html"
        )

else:
    st.warning("Evidently HTML report was not found.")

st.divider()

st.subheader("5. Understanding Data Drift")

st.markdown("""
- **Reference data:** The dataset used as the baseline for comparison.
- **Current data:** The dataset being compared against the reference.
- **Data drift:** A change in the statistical distribution of input features.
- **Drift monitoring:** Helps identify changes that may require further
  investigation or model evaluation.

**Research limitation:** The current project uses randomly separated
reference and comparison samples from the available dataset. This
demonstrates the drift-monitoring process but does not establish genuine
time-based production drift.

A drift alert does not automatically mean model accuracy has decreased.
Performance should also be checked using labelled new data.
""")
