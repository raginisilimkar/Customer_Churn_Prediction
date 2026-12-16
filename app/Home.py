import streamlit as st

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Intelligent Customer Churn Prediction System")

st.markdown("""
### Explainable AI-Based Customer Retention Analytics

An MSc Data Science and AI research project integrating
machine learning, explainable AI and customer analytics.
""")

st.divider()

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Dataset Customers", "7,043")
col2.metric("ML Models Implemented", "4")
col3.metric("Research Modules", "7")

st.divider()

st.subheader("Research Pipeline")

st.markdown("""
- Data preprocessing and exploratory analysis
- Feature engineering
- Machine learning model comparison
- Class imbalance handling
- Threshold optimization
- SHAP explainable AI
- Customer churn risk segmentation
- Personalised retention recommendations
- Customer value analysis
- Survival analysis
- Data drift monitoring
""")

st.success("Welcome to the Customer Churn Research Dashboard!")

st.caption("MSc Data Science and Artificial Intelligence Project")