
import pandas as pd
import numpy as np
import os

# Reproducible random data
np.random.seed(42)

# Number of applications
n = 5000

print("Generating Fintech Dataset...")

# 1. Customer Information
df = pd.DataFrame({
    "application_id": range(10001, 10001 + n),

    "age": np.random.randint(21, 60, n),

    "monthly_income": np.random.randint(
        15000, 150001, n
    ),

    "credit_score": np.random.randint(
        300, 901, n
    ),

    "employment_type": np.random.choice(
        ["Salaried", "Self-employed"],
        n,
        p=[0.70, 0.30]
    ),

    "loan_amount": np.random.randint(
        10000, 500001, n
    ),

    "existing_emi": np.random.randint(
        0, 30001, n
    ),

    "kyc_status": np.random.choice(
        ["Complete", "Incomplete"],
        n,
        p=[0.85, 0.15]
    ),

    "city_tier": np.random.choice(
        ["Tier 1", "Tier 2", "Tier 3"],
        n,
        p=[0.40, 0.35, 0.25]
    )
})

# 2. Proposed EMI (illustrative approximation)
df["proposed_emi"] = (
    df["loan_amount"] * 0.035
).round(2)

# 3. FOIR Calculation
df["foir"] = (
    (df["existing_emi"] + df["proposed_emi"])
    / df["monthly_income"]
    * 100
).round(2)

# 4. Illustrative decline rules
conditions = [
    df["kyc_status"] == "Incomplete",
    df["credit_score"] < 600,
    df["foir"] > 60
]

reasons = [
    "KYC Incomplete",
    "Low Credit Score",
    "High FOIR"
]

df["decline_reason"] = np.select(
    conditions,
    reasons,
    default="None"
)

df["application_status"] = np.where(
    df["decline_reason"] == "None",
    "Approved",
    "Declined"
)

# 5. Create data folder
os.makedirs("data", exist_ok=True)

# 6. Export dataset
output_path = os.path.join(
    "data",
    "fintech_applications.csv"
)

df.to_csv(output_path, index=False)

# 7. Display results
print("\nDataset Generated Successfully!")

print("Total Applications:", len(df))

print("\nApplication Status:")
print(df["application_status"].value_counts())

print("\nDecline Reasons:")
print(
    df[df["application_status"] == "Declined"]
    ["decline_reason"]
    .value_counts()
)

print("\nFirst 5 Applications:")
print(df.head())

print("\nDataset Saved At:", output_path)
