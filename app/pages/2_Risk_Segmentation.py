
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Churn Risk Segmentation",
    page_icon="⚠️",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RISK_PATH = (
    PROJECT_ROOT / "reports" / "experiment_results" /
    "customer_churn_risk_predictions.csv"
)

st.title("Customer Churn Risk Segmentation")
st.write(
    "Explore customers according to their predicted probability "
    "of leaving the service."
)

if not RISK_PATH.exists():
    st.error("Risk prediction file not found. Complete Phase 11 first.")
    st.stop()

risk_df = pd.read_csv(RISK_PATH)

required_columns = [
    "CustomerID",
    "Churn_Probability",
    "Risk_Category",
    "Actual_Churn"
]

missing = [c for c in required_columns if c not in risk_df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

risk_df["Churn_Probability"] = pd.to_numeric(
    risk_df["Churn_Probability"], errors="coerce"
)

risk_df = risk_df.dropna(subset=["Churn_Probability"])

# Overview metrics
st.subheader("Risk Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Customers Analysed", len(risk_df))
col2.metric(
    "Low Risk",
    int((risk_df["Risk_Category"] == "Low").sum())
)
col3.metric(
    "High Risk",
    int((risk_df["Risk_Category"] == "High").sum())
)
col4.metric(
    "Critical Risk",
    int((risk_df["Risk_Category"] == "Critical").sum())
)

st.divider()

# Risk distribution
st.subheader("Customer Risk Distribution")

risk_order = ["Low", "Medium", "High", "Critical"]

risk_counts = (
    risk_df["Risk_Category"]
    .value_counts()
    .reindex(risk_order, fill_value=0)
    .rename_axis("Risk Category")
    .reset_index(name="Customer Count")
)

fig = px.bar(
    risk_counts,
    x="Risk Category",
    y="Customer Count",
    color="Risk Category",
    title="Number of Customers in Each Risk Category",
    text="Customer Count"
)

st.plotly_chart(fig, use_container_width=True)

# Risk probability distribution
st.subheader("Churn Probability Distribution")

fig2 = px.histogram(
    risk_df,
    x="Churn_Probability",
    color="Risk_Category",
    nbins=20,
    title="Distribution of Predicted Churn Probabilities"
)

st.plotly_chart(fig2, use_container_width=True)

st.divider()

# Filter customers
st.subheader("Explore Customers by Risk")

selected_risk = st.selectbox(
    "Select Risk Category",
    ["All"] + risk_order
)

if selected_risk == "All":
    filtered_df = risk_df.copy()
else:
    filtered_df = risk_df[
        risk_df["Risk_Category"] == selected_risk
    ].copy()

display_df = filtered_df.copy()
display_df["Churn_Probability"] = (
    display_df["Churn_Probability"] * 100
).round(2)

st.write("Customers displayed:", len(display_df))

st.dataframe(
    display_df[
        [
            "CustomerID",
            "Churn_Probability",
            "Risk_Category",
            "Actual_Churn"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

# Actual churn rate by risk category
st.subheader("Actual Churn Rate by Predicted Risk")

actual_summary = (
    risk_df.groupby("Risk_Category", observed=False)
    .agg(
        Customers=("CustomerID", "count"),
        Actual_Churned=("Actual_Churn", "sum")
    )
    .reindex(risk_order)
    .fillna(0)
    .reset_index()
)

actual_summary["Actual_Churn_Rate"] = (
    actual_summary["Actual_Churned"] /
    actual_summary["Customers"].replace(0, float("nan")) * 100
).round(2)

st.dataframe(actual_summary, use_container_width=True)

# Download filtered results
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Risk Segmentation CSV",
    data=csv,
    file_name="customer_risk_segmentation.csv",
    mime="text/csv"
)

st.caption(
    "Risk categories represent model-estimated churn probabilities. "
    "They do not guarantee that a customer will leave."
)
