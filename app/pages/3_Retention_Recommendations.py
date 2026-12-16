
import streamlit as st
import pandas as pd
import plotly.express as px
import ast
from pathlib import Path

st.set_page_config(
    page_title="Retention Recommendations",
    page_icon="💡",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "reports" / "experiment_results" /
    "personalised_retention_recommendations.csv"
)

st.title("Personalised Retention Recommendation Engine")

st.write(
    "Explore customer-specific retention suggestions based on "
    "predicted churn risk and customer characteristics."
)

if not DATA_PATH.exists():
    st.error("Recommendation file not found. Complete Phase 12 first.")
    st.stop()

df = pd.read_csv(DATA_PATH)

required_columns = [
    "customerID",
    "Risk_Category",
    "Churn_Probability",
    "Retention_Priority",
    "Retention_Recommendations",
    "Recommendation_Count"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error(f"Missing required columns: {missing}")
    st.stop()

# Convert saved recommendation strings back to lists
def parse_recommendations(value):
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else [str(value)]
    except (ValueError, SyntaxError, TypeError):
        return [str(value)]

df["Retention_Recommendations"] = (
    df["Retention_Recommendations"].apply(parse_recommendations)
)

# Overview metrics
st.subheader("Retention Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Customers Analysed", len(df))

col2.metric(
    "Immediate Attention",
    int((df["Retention_Priority"] == "Immediate Attention").sum())
)

col3.metric(
    "High Priority",
    int((df["Retention_Priority"] == "High Priority").sum())
)

st.divider()

# Priority distribution
st.subheader("Customer Retention Priority")

priority_summary = (
    df["Retention_Priority"]
    .value_counts()
    .rename_axis("Priority")
    .reset_index(name="Customer Count")
)

fig = px.bar(
    priority_summary,
    x="Priority",
    y="Customer Count",
    color="Priority",
    text="Customer Count",
    title="Customers by Retention Priority"
)

st.plotly_chart(fig, use_container_width=True)

# Recommendation distribution
st.subheader("Number of Recommendations per Customer")

fig2 = px.histogram(
    df,
    x="Recommendation_Count",
    nbins=10,
    title="Distribution of Retention Recommendations"
)

st.plotly_chart(fig2, use_container_width=True)

st.divider()

# Customer filters
st.subheader("Explore Customer Recommendations")

priority_options = ["All"] + sorted(
    df["Retention_Priority"].dropna().unique().tolist()
)

selected_priority = st.selectbox(
    "Filter by retention priority",
    priority_options
)

if selected_priority == "All":
    filtered_df = df.copy()
else:
    filtered_df = df[
        df["Retention_Priority"] == selected_priority
    ].copy()

st.write("Customers displayed:", len(filtered_df))

# Customer-level recommendation viewer
if not filtered_df.empty:

    customer_options = filtered_df["customerID"].astype(str).tolist()

    selected_customer = st.selectbox(
        "Select a customer",
        customer_options
    )

    customer = filtered_df[
        filtered_df["customerID"].astype(str) == selected_customer
    ].iloc[0]

    st.markdown("### Customer Retention Profile")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Churn Probability",
        f"{customer['Churn_Probability'] * 100:.2f}%"
    )

    col2.metric(
        "Risk Category",
        str(customer["Risk_Category"])
    )

    col3.metric(
        "Retention Priority",
        str(customer["Retention_Priority"])
    )

    st.markdown("### Recommended Retention Actions")

    for recommendation in customer["Retention_Recommendations"]:
        st.info(recommendation)

    st.markdown("### Customer Recommendation Table")

    display_df = filtered_df[
        [
            "customerID",
            "Risk_Category",
            "Churn_Probability",
            "Retention_Priority",
            "Recommendation_Count"
        ]
    ].copy()

    display_df["Churn_Probability"] = (
        display_df["Churn_Probability"] * 100
    ).round(2)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("No customers found for the selected priority.")

# Download
download_df = filtered_df.copy()

download_df["Retention_Recommendations"] = (
    download_df["Retention_Recommendations"].apply(
        lambda items: "; ".join(items)
    )
)

csv = download_df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Retention Recommendations",
    data=csv,
    file_name="retention_recommendations.csv",
    mime="text/csv"
)

st.caption(
    "Recommendations are rule-based suggestions. Their effectiveness "
    "must be evaluated using actual retention campaign outcomes."
)
