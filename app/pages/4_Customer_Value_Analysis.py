
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Customer Value Analysis",
    page_icon="💰",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "reports" / "experiment_results" /
    "customer_value_analysis.csv"
)

st.title("Customer Value Analysis")
st.write(
    "Analyse customer historical revenue contribution, "
    "churn risk and business retention priorities."
)

if not DATA_PATH.exists():
    st.error("Customer value analysis file not found. Complete Phase 13.")
    st.stop()

df = pd.read_csv(DATA_PATH)

required_columns = [
    "customerID",
    "HistoricalRevenueProxy",
    "Value_Category",
    "Risk_Category",
    "Churn_Probability",
    "Business_Priority"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

# Overview metrics
st.subheader("Customer Value Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Customers Analysed", len(df))

col2.metric(
    "Average Historical Revenue",
    f"{df['HistoricalRevenueProxy'].mean():,.2f}"
)

col3.metric(
    "High-Value Customers",
    int(df["Value_Category"].isin(
        ["High Value", "Very High Value"]
    ).sum())
)

col4.metric(
    "High-Value Customers at Risk",
    int((
        df["Value_Category"].isin(
            ["High Value", "Very High Value"]
        )
        & df["Risk_Category"].isin(["High", "Critical"])
    ).sum())
)

st.divider()

# Customer value distribution
st.subheader("Customer Value Distribution")

value_order = [
    "Low Value",
    "Medium Value",
    "High Value",
    "Very High Value"
]

value_counts = (
    df["Value_Category"]
    .value_counts()
    .reindex(value_order, fill_value=0)
    .rename_axis("Value Category")
    .reset_index(name="Customer Count")
)

fig1 = px.bar(
    value_counts,
    x="Value Category",
    y="Customer Count",
    color="Value Category",
    text="Customer Count",
    title="Customers by Historical Revenue Category"
)

st.plotly_chart(fig1, use_container_width=True)

# Revenue distribution
st.subheader("Historical Revenue Distribution")

fig2 = px.box(
    df,
    x="Value_Category",
    y="HistoricalRevenueProxy",
    category_orders={"Value_Category": value_order},
    color="Value_Category",
    title="Historical Revenue Proxy Across Value Categories"
)

st.plotly_chart(fig2, use_container_width=True)

# Value and risk relationship
st.subheader("Customer Value vs Churn Risk")

fig3 = px.scatter(
    df,
    x="HistoricalRevenueProxy",
    y="Churn_Probability",
    color="Risk_Category",
    hover_data=["customerID", "Value_Category"],
    title="Historical Customer Value and Predicted Churn Probability"
)

st.plotly_chart(fig3, use_container_width=True)

st.divider()

# Business priority distribution
st.subheader("Business Retention Priority")

priority_counts = (
    df["Business_Priority"]
    .value_counts()
    .rename_axis("Business Priority")
    .reset_index(name="Customer Count")
)

fig4 = px.bar(
    priority_counts,
    x="Business Priority",
    y="Customer Count",
    color="Business Priority",
    text="Customer Count",
    title="Customers by Business Priority"
)

st.plotly_chart(fig4, use_container_width=True)

# Filter customer records
st.subheader("Explore Customer Value Records")

selected_category = st.selectbox(
    "Select Customer Value Category",
    ["All"] + value_order
)

if selected_category == "All":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["Value_Category"] == selected_category
    ].copy()

display_df = filtered_df.copy()

display_df["Churn_Probability"] = (
    display_df["Churn_Probability"] * 100
).round(2)

st.write("Customers displayed:", len(display_df))

st.dataframe(
    display_df[
        [
            "customerID",
            "HistoricalRevenueProxy",
            "Value_Category",
            "Churn_Probability",
            "Risk_Category",
            "Business_Priority"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

# High-value at-risk customers
st.subheader("High-Value Customers at Risk")

at_risk_df = df[
    df["Value_Category"].isin(
        ["High Value", "Very High Value"]
    )
    & df["Risk_Category"].isin(["High", "Critical"])
].copy()

at_risk_df = at_risk_df.sort_values(
    "Churn_Probability",
    ascending=False
)

st.write("High-value customers at risk:", len(at_risk_df))

st.dataframe(
    at_risk_df[
        [
            "customerID",
            "HistoricalRevenueProxy",
            "Churn_Probability",
            "Risk_Category",
            "Business_Priority"
        ]
    ],
    use_container_width=True,
    hide_index=True
)

# Download
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Customer Value Analysis",
    data=csv,
    file_name="customer_value_analysis.csv",
    mime="text/csv"
)

st.caption(
    "Historical Revenue Proxy is an approximate historical "
    "revenue measure, not true future Customer Lifetime Value."
)
