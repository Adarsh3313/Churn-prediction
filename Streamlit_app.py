import streamlit as st
import pandas as pd
import joblib, json
from pathlib import Path

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
st.title("Telco Customer Churn Prediction")

MODEL_PATH = Path(__file__).parent / "customer_churn_model.pkl"
COLS_PATH = Path(__file__).parent / "expected_columns.json"

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    with open(COLS_PATH, "r") as f:
        expected = json.load(f)
    return model, expected

model, expected_columns = load_model()

# Sidebar for inputs (subset + others)
st.sidebar.header("Customer details")
def user_inputs():
    data = {}
    # numeric and categorical inputs (keep names matching expected columns)
    data["gender"] = st.sidebar.selectbox("gender", ["Female","Male"])
    data["SeniorCitizen"] = st.sidebar.selectbox("SeniorCitizen", [0,1])
    data["Partner"] = st.sidebar.selectbox("Partner", ["No","Yes"])
    data["Dependents"] = st.sidebar.selectbox("Dependents", ["No","Yes"])
    data["tenure"] = st.sidebar.slider("tenure", 0, 72, 12)
    data["PhoneService"] = st.sidebar.selectbox("PhoneService", ["No","Yes"])
    data["MultipleLines"] = st.sidebar.selectbox("MultipleLines", ["No phone service","No","Yes"])
    data["InternetService"] = st.sidebar.selectbox("InternetService", ["DSL","Fiber optic","No"])
    data["OnlineSecurity"] = st.sidebar.selectbox("OnlineSecurity", ["No","Yes","No internet service"])
    data["OnlineBackup"] = st.sidebar.selectbox("OnlineBackup", ["No","Yes","No internet service"])
    data["DeviceProtection"] = st.sidebar.selectbox("DeviceProtection", ["No","Yes","No internet service"])
    data["TechSupport"] = st.sidebar.selectbox("TechSupport", ["No","Yes","No internet service"])
    data["StreamingTV"] = st.sidebar.selectbox("StreamingTV", ["No","Yes","No internet service"])
    data["StreamingMovies"] = st.sidebar.selectbox("StreamingMovies", ["No","Yes","No internet service"])
    data["Contract"] = st.sidebar.selectbox("Contract", ["Month-to-month","One year","Two year"])
    data["PaperlessBilling"] = st.sidebar.selectbox("PaperlessBilling", ["No","Yes"])
    data["PaymentMethod"] = st.sidebar.selectbox("PaymentMethod", ["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
    data["MonthlyCharges"] = st.sidebar.number_input("MonthlyCharges", min_value=0.0, max_value=10000.0, value=70.0)
    data["TotalCharges"] = st.sidebar.number_input("TotalCharges", min_value=0.0, max_value=100000.0, value=1000.0)
    return pd.DataFrame([data])

input_df = user_inputs()
st.subheader("Customer Input")
st.write(input_df)

# Ensure expected columns are present and in order
for col in expected_columns:
    if col not in input_df.columns:
        input_df[col] = 0  # default placeholder
# reorder
input_df = input_df[expected_columns]

if st.button("Predict"):
    try:
        proba = model.predict_proba(input_df)[:,1][0]
        pred = model.predict(input_df)[0]
        st.write(f"Churn probability: {proba:.2%}")
        if pred==1:
            st.error("⚠ This customer is likely to churn.")
        else:
            st.success("✅ This customer is unlikely to churn.")
    except Exception as e:
        st.error(f"Prediction error: {e}")