
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Fintech AI Dashboard",
    page_icon="💰",
    layout="wide"
)

# Load Model
model = joblib.load("models/random_forest_model.pkl")
model_features = joblib.load("models/model_features.pkl")

# Dashboard Title
st.title("Fintech AI Loan Approval Dashboard")
st.write("AI-powered loan application prediction system")

st.divider()

# Applicant Information
st.header("Applicant Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Applicant Age",
        min_value=18,
        max_value=100,
        value=30
    )

    monthly_income = st.number_input(
        "Monthly Income (₹)",
        min_value=1.0,
        value=50000.0
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=700
    )

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=1.0,
        value=200000.0
    )

with col2:
    existing_emi = st.number_input(
        "Existing EMI (₹)",
        min_value=0.0,
        value=3000.0
    )

    employment_type = st.selectbox(
        "Employment Type",
        ["Salaried", "Self-employed"]
    )

    kyc_status = st.selectbox(
        "KYC Status",
        ["Complete", "Incomplete"]
    )

    city_tier = st.selectbox(
        "City Tier",
        ["Tier 1", "Tier 2", "Tier 3"]
    )

st.divider()

# Prediction Button
if st.button("Predict Loan Status", type="primary"):

    proposed_emi = loan_amount * 0.035

    foir = (
        (existing_emi + proposed_emi)
        / monthly_income
    ) * 100

    applicant = pd.DataFrame([{
        "age": age,
        "monthly_income": monthly_income,
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "existing_emi": existing_emi,
        "proposed_emi": proposed_emi,
        "foir": foir,
        "employment_type": employment_type,
        "kyc_status": kyc_status,
        "city_tier": city_tier
    }])

    applicant = pd.get_dummies(
        applicant,
        columns=[
            "employment_type",
            "kyc_status",
            "city_tier"
        ],
        drop_first=True,
        dtype=int
    )

    applicant = applicant.reindex(
        columns=model_features,
        fill_value=0
    )

    prediction = model.predict(applicant)[0]
    probabilities = model.predict_proba(applicant)[0]

    st.divider()
    st.header("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Proposed EMI",
        f"₹{proposed_emi:,.2f}"
    )

    col2.metric(
        "FOIR",
        f"{foir:.2f}%"
    )

    col3.metric(
        "Predicted Class Probability",
        f"{max(probabilities) * 100:.2f}%"
    )

    if prediction == 1:
        st.success("Predicted Status: APPROVED")
    else:
        st.error("Predicted Status: DECLINED")

    st.warning(
        "Educational demonstration only. "
        "This model uses synthetic data and must not "
        "be used for real loan decisions."
    )
