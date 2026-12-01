"""Minimal Streamlit interface for the trained churn model."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "models" / "churn_model.joblib"

st.set_page_config(page_title="Customer Churn Risk Demo", page_icon="📊")
st.title("Customer Churn Risk Demo")
st.write(
    "Educational demo using the IBM Telco sample dataset. "
    "The score is a model estimate, not a certainty or a real-world decision."
)

if not MODEL_PATH.exists():
    st.warning("Model not found. Run `python -m src.models.train` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("customer_form"):
    tenure = st.slider("Customer tenure (months)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly charges", min_value=0.0, value=70.0)
    total_charges = st.number_input("Total charges", min_value=0.0, value=840.0)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    tech_support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    payment = st.selectbox(
        "Payment method",
        [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ],
    )
    paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    submit = st.form_submit_button("Estimate churn risk")

if submit:
    # Use sensible defaults for remaining model columns; this is a demo form,
    # not a substitute for supplying a complete customer record.
    customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": internet,
        "OnlineSecurity": "No" if internet != "No" else "No internet service",
        "OnlineBackup": "No" if internet != "No" else "No internet service",
        "DeviceProtection": "No" if internet != "No" else "No internet service",
        "TechSupport": tech_support,
        "StreamingTV": "No" if internet != "No" else "No internet service",
        "StreamingMovies": "No" if internet != "No" else "No internet service",
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    probability = float(model.predict_proba(pd.DataFrame([customer]))[0, 1])
    st.metric("Estimated churn probability", f"{probability:.1%}")
    if probability >= 0.5:
        st.warning("The model assigns this example a higher churn score.")
    else:
        st.success("The model assigns this example a lower churn score.")
    st.caption("The 50% threshold is illustrative and should be selected using business costs and validation data.")
