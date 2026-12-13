
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/random_forest_model.pkl")

# Load feature names
model_features = joblib.load("models/model_features.pkl")

print("\n================================")
print("FINTECH AI APPLICATION PREDICTION")
print("================================")

# Applicant details
age = int(input("Enter Age: "))
monthly_income = float(input("Enter Monthly Income: "))
credit_score = int(input("Enter Credit Score: "))
loan_amount = float(input("Enter Loan Amount: "))
existing_emi = float(input("Enter Existing EMI: "))

employment_type = input(
    "Employment Type (Salaried/Self-employed): "
)

kyc_status = input(
    "KYC Status (Complete/Incomplete): "
)

city_tier = input(
    "City Tier (Tier 1/Tier 2/Tier 3): "
)

# Calculate proposed EMI and FOIR
proposed_emi = loan_amount * 0.035

foir = (
    (existing_emi + proposed_emi)
    / monthly_income
) * 100

# Create applicant dataframe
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

# Encode categorical columns
applicant = pd.get_dummies(
    applicant,
    columns=["employment_type", "kyc_status", "city_tier"],
    drop_first=True,
    dtype=int
)

# Match training columns
applicant = applicant.reindex(
    columns=model_features,
    fill_value=0
)

# Prediction
prediction = model.predict(applicant)[0]

probabilities = model.predict_proba(applicant)[0]

# Display result
print("\n================================")
print("PREDICTION RESULT")
print("================================")

print("Proposed EMI:", round(proposed_emi, 2))
print("FOIR:", round(foir, 2), "%")

if prediction == 1:
    print("Predicted Status: APPROVED")
else:
    print("Predicted Status: DECLINED")

print(
    "Predicted Class Probability:",
    round(max(probabilities) * 100, 2),
    "%"
)

print("\nPREDICTION COMPLETED!")
