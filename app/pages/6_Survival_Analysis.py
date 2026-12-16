
import streamlit as st
import pandas as pd
import os

st.set_page_config(
    page_title="Survival Analysis",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Customer Survival Analysis")
st.write(
    "Explore customer retention patterns using "
    "Kaplan-Meier survival analysis."
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

RESULTS_DIR = os.path.join(
    BASE_DIR, "reports", "experiment_results"
)

FIGURES_DIR = os.path.join(
    BASE_DIR, "reports", "figures"
)

# Load overall survival data
overall_path = os.path.join(
    RESULTS_DIR,
    "kaplan_meier_survival_data.csv"
)

contract_path = os.path.join(
    RESULTS_DIR,
    "survival_by_contract.csv"
)

st.subheader("1. Overall Customer Survival")

if os.path.exists(overall_path):

    survival_df = pd.read_csv(overall_path)

    st.write("Kaplan-Meier survival estimates:")

    st.dataframe(
        survival_df,
        use_container_width=True
    )

    st.download_button(
        "Download Overall Survival Data",
        data=survival_df.to_csv(index=False),
        file_name="kaplan_meier_survival_data.csv",
        mime="text/csv"
    )

else:
    st.warning("Overall survival data was not found.")

st.divider()

# Overall Kaplan-Meier figure
st.subheader("2. Kaplan-Meier Survival Curve")

overall_plot = os.path.join(
    FIGURES_DIR,
    "kaplan_meier_survival_curve.png"
)

if os.path.exists(overall_plot):
    st.image(
        overall_plot,
        caption="Overall Customer Survival Curve",
        use_container_width=True
    )
else:
    st.warning("Overall survival curve was not found.")

st.divider()

# Contract comparison
st.subheader("3. Survival by Contract Type")

if os.path.exists(contract_path):

    contract_df = pd.read_csv(contract_path)

    st.dataframe(
        contract_df,
        use_container_width=True
    )

    st.download_button(
        "Download Contract Survival Results",
        data=contract_df.to_csv(index=False),
        file_name="survival_by_contract.csv",
        mime="text/csv"
    )

else:
    st.warning("Contract survival results were not found.")

st.divider()

# Contract survival figure
st.subheader("4. Contract-wise Survival Curves")

contract_plot = os.path.join(
    FIGURES_DIR,
    "survival_by_contract_type.png"
)

if os.path.exists(contract_plot):
    st.image(
        contract_plot,
        caption="Customer Survival by Contract Type",
        use_container_width=True
    )
else:
    st.warning("Contract survival figure was not found.")

st.divider()

st.subheader("5. Interpretation")

st.markdown("""
- **Survival probability:** The estimated probability that a customer
  remains with the company beyond a given tenure.
- **Kaplan-Meier curve:** Shows how estimated customer retention changes
  over tenure.
- **Contract comparison:** Helps identify differences in retention
  patterns between contract groups.
- **Log-rank test:** Compares survival patterns between selected groups.

**Research limitation:** The dataset contains customer tenure and churn
status, but not exact churn dates. Therefore, this is a tenure-based
survival analysis and does not predict the exact date a customer will churn.
""")
