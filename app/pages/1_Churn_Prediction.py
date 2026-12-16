
# import streamlit as st
# import pandas as pd
# import joblib
# import numpy as np
# from pathlib import Path

# st.set_page_config(
#     page_title="Churn Prediction",
#     page_icon="🔍",
#     layout="wide"
# )

# st.title("Customer Churn Prediction")
# st.write("Upload customer data to predict churn probability and risk.")

# # Locate project root
# PROJECT_ROOT = Path(__file__).resolve().parents[2]

# MODEL_PATH = (
#     PROJECT_ROOT / "models" / "xgboost_class_weight.joblib"
# )

# # Load model
# @st.cache_resource
# def load_model():
#     return joblib.load(MODEL_PATH)

# try:
#     model = load_model()
#     st.success("Trained XGBoost model loaded successfully.")
# except Exception as e:
#     st.error(f"Model loading failed: {e}")
#     st.stop()

# # Upload dataset
# uploaded_file = st.file_uploader(
#     "Upload customer CSV file",
#     type=["csv"]
# )

# if uploaded_file is not None:

#     input_df = pd.read_csv(uploaded_file)

#     st.subheader("Dataset Preview")
#     st.dataframe(input_df.head())

#     st.write("Total records:", len(input_df))

#     required_columns = [
#         "customerID", "gender", "SeniorCitizen", "Partner",
#         "Dependents", "tenure", "PhoneService", "MultipleLines",
#         "InternetService", "OnlineSecurity", "OnlineBackup",
#         "DeviceProtection", "TechSupport", "StreamingTV",
#         "StreamingMovies", "Contract", "PaperlessBilling",
#         "PaymentMethod", "MonthlyCharges", "TotalCharges"
#     ]

#     missing_columns = [
#         col for col in required_columns
#         if col not in input_df.columns
#     ]

#     if missing_columns:
#         st.error(
#             "Missing required columns: " + ", ".join(missing_columns)
#         )
#         st.stop()

#     if st.button("Predict Customer Churn"):

#         try:
#             # Remove target if present
#             input_features = input_df.drop(
#                 columns=["Churn"],
#                 errors="ignore"
#             ).copy()

#             # Clean TotalCharges
#             input_features["TotalCharges"] = pd.to_numeric(
#                 input_features["TotalCharges"].astype(str).str.strip(),
#                 errors="coerce"
#             ).fillna(0)

#             # Feature engineering: recreate training features
#             input_features["TenureGroup"] = pd.cut(
#                 input_features["tenure"],
#                 bins=[-1, 12, 24, 48, 72],
#                 labels=["New", "Early", "Established", "Loyal"]
#             ).astype(str)

#             service_columns = [
#                 "PhoneService", "MultipleLines", "OnlineSecurity",
#                 "OnlineBackup", "DeviceProtection", "TechSupport",
#                 "StreamingTV", "StreamingMovies"
#             ]

#             # Count additional services with Yes
#             input_features["AdditionalServicesCount"] = (
#                 input_features[service_columns]
#                 .eq("Yes")
#                 .sum(axis=1)
#             )

#             input_features["HasSupportServices"] = (
#                 (
#                     input_features["OnlineSecurity"].eq("Yes")
#                     | input_features["TechSupport"].eq("Yes")
#                 ).astype(int)
#             )

#             input_features["MonthlyChargeGroup"] = pd.cut(
#                 input_features["MonthlyCharges"],
#                 bins=[-np.inf, 35, 65, 90, np.inf],
#                 labels=["Low", "Medium", "High", "Very High"]
#             ).astype(str)

#             input_features["AverageHistoricalMonthlyCharge"] = np.where(
#                 input_features["tenure"] > 0,
#                 input_features["TotalCharges"] /
#                 input_features["tenure"].replace(0, np.nan),
#                 0
#             )

#             input_features["AverageHistoricalMonthlyCharge"] = (
#                 input_features["AverageHistoricalMonthlyCharge"]
#                 .fillna(0)
#             )

#             input_features["IsMonthToMonth"] = (
#                 input_features["Contract"]
#                 .eq("Month-to-month")
#                 .astype(int)
#             )

#             input_features["UsesElectronicCheck"] = (
#                 input_features["PaymentMethod"]
#                 .eq("Electronic check")
#                 .astype(int)
#             )

#             input_features["HasFiberOptic"] = (
#                 input_features["InternetService"]
#                 .eq("Fiber optic")
#                 .astype(int)
#             )

#             input_features["HistoricalRevenueProxy"] = (
#                 input_features["MonthlyCharges"] *
#                 input_features["tenure"]
#             )

#             # Remove customer identifier before prediction
#             customer_ids = input_features["customerID"].copy()

#             X = input_features.drop(
#                 columns=["customerID"],
#                 errors="ignore"
#             )

#             # Match the trained model's feature order
#             expected_features = model.feature_names_in_

#             X = X.reindex(
#                 columns=expected_features
#             )

#             # Predict
#             probabilities = model.predict_proba(X)[:, 1]

#             predictions = (probabilities >= 0.5).astype(int)

#             # Risk classification
#             risk_categories = pd.cut(
#                 probabilities,
#                 bins=[0, 0.25, 0.50, 0.75, 1.000001],
#                 labels=["Low", "Medium", "High", "Critical"],
#                 right=False,
#                 include_lowest=True
#             )

#             results = pd.DataFrame({
#                 "CustomerID": customer_ids.values,
#                 "Churn_Probability": probabilities,
#                 "Predicted_Churn": np.where(
#                     predictions == 1, "Yes", "No"
#                 ),
#                 "Risk_Category": risk_categories.astype(str)
#             })

#             st.success("Churn predictions completed!")

#             col1, col2, col3 = st.columns(3)

#             col1.metric("Customers Analysed", len(results))

#             col2.metric(
#                 "Predicted Churn",
#                 int((predictions == 1).sum())
#             )

#             col3.metric(
#                 "Average Churn Probability",
#                 f"{probabilities.mean() * 100:.2f}%"
#             )

#             st.subheader("Prediction Results")
#             st.dataframe(results, use_container_width=True)

#             csv = results.to_csv(index=False).encode("utf-8")

#             st.download_button(
#                 "Download Predictions CSV",
#                 data=csv,
#                 file_name="customer_churn_predictions.csv",
#                 mime="text/csv"
#             )

#         except Exception as e:
#             st.error(f"Prediction error: {e}")



import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

st.set_page_config(
    page_title="Churn Prediction",
    page_icon="🔍",
    layout="wide"
)

st.title("Customer Churn Prediction")
st.write(
    "Upload customer data to predict churn probability and risk."
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "xgboost_class_weight.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
    st.success("Trained XGBoost model loaded successfully.")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


uploaded_file = st.file_uploader(
    "Upload customer CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    input_df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(input_df.head(), use_container_width=True)
    st.write("Total records:", len(input_df))

    required_columns = [
        "customerID", "gender", "SeniorCitizen", "Partner",
        "Dependents", "tenure", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling",
        "PaymentMethod", "MonthlyCharges", "TotalCharges"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in input_df.columns
    ]

    if missing_columns:
        st.error(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )
        st.stop()

    if st.button("Predict Customer Churn"):

        try:
            input_features = input_df.drop(
                columns=["Churn"],
                errors="ignore"
            ).copy()

            # Clean numeric columns
            input_features["TotalCharges"] = pd.to_numeric(
                input_features["TotalCharges"].astype(str).str.strip(),
                errors="coerce"
            ).fillna(0)

            input_features["tenure"] = pd.to_numeric(
                input_features["tenure"],
                errors="raise"
            )

            input_features["MonthlyCharges"] = pd.to_numeric(
                input_features["MonthlyCharges"],
                errors="raise"
            )

            # 1. TenureGroup
            input_features["TenureGroup"] = pd.cut(
                input_features["tenure"],
                bins=[-1, 12, 24, 48, 72],
                labels=[
                    "New", "Early", "Established", "Loyal"
                ]
            ).astype(str)

            # 2. AdditionalServicesCount
            # Exactly six service columns, as in Phase 5
            service_columns = [
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies"
            ]

            input_features["AdditionalServicesCount"] = (
                input_features[service_columns]
                .eq("Yes")
                .sum(axis=1)
            )

            # 3. HasSupportServices
            support_columns = [
                "OnlineSecurity",
                "TechSupport"
            ]

            input_features["HasSupportServices"] = (
                input_features[support_columns]
                .eq("Yes")
                .any(axis=1)
                .astype(int)
            )

            # 4. MonthlyChargeGroup
            input_features["MonthlyChargeGroup"] = pd.cut(
                input_features["MonthlyCharges"],
                bins=[-np.inf, 35, 65, 90, np.inf],
                labels=[
                    "Low", "Medium", "High", "Very High"
                ]
            ).astype(str)

            # 5. AverageHistoricalMonthlyCharge
            input_features["AverageHistoricalMonthlyCharge"] = np.where(
                input_features["tenure"] > 0,
                input_features["TotalCharges"] /
                input_features["tenure"].replace(0, np.nan),
                0
            )

            input_features["AverageHistoricalMonthlyCharge"] = (
                input_features[
                    "AverageHistoricalMonthlyCharge"
                ].fillna(0)
            )

            # 6. IsMonthToMonth
            input_features["IsMonthToMonth"] = (
                input_features["Contract"]
                .eq("Month-to-month")
                .astype(int)
            )

            # 7. UsesElectronicCheck
            input_features["UsesElectronicCheck"] = (
                input_features["PaymentMethod"]
                .eq("Electronic check")
                .astype(int)
            )

            # 8. HasFiberOptic
            input_features["HasFiberOptic"] = (
                input_features["InternetService"]
                .eq("Fiber optic")
                .astype(int)
            )

            # 9. HistoricalRevenueProxy
            input_features["HistoricalRevenueProxy"] = (
                input_features["MonthlyCharges"] *
                input_features["tenure"]
            )

            customer_ids = input_features["customerID"].copy()

            X = input_features.drop(
                columns=["customerID"],
                errors="ignore"
            )

            # Verify and match model feature columns
            expected_features = list(model.feature_names_in_)

            missing_model_features = [
                col for col in expected_features
                if col not in X.columns
            ]

            if missing_model_features:
                raise ValueError(
                    "Missing model features: "
                    + ", ".join(missing_model_features)
                )

            X = X.reindex(columns=expected_features)

            # Predict churn
            probabilities = model.predict_proba(X)[:, 1]

            predictions = (probabilities >= 0.5).astype(int)

            risk_categories = pd.cut(
                probabilities,
                bins=[0, 0.25, 0.50, 0.75, 1.000001],
                labels=["Low", "Medium", "High", "Critical"],
                right=False,
                include_lowest=True
            )

            results = pd.DataFrame({
                "CustomerID": customer_ids.values,
                "Churn_Probability": probabilities,
                "Predicted_Churn": np.where(
                    predictions == 1, "Yes", "No"
                ),
                "Risk_Category": risk_categories.astype(str)
            })

            st.success("Churn predictions completed!")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Customers Analysed",
                len(results)
            )

            col2.metric(
                "Predicted Churn",
                int((predictions == 1).sum())
            )

            col3.metric(
                "Average Churn Probability",
                f"{probabilities.mean() * 100:.2f}%"
            )

            st.subheader("Prediction Results")
            st.dataframe(results, use_container_width=True)

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions CSV",
                data=csv,
                file_name="customer_churn_predictions.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")
