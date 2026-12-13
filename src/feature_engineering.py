
import pandas as pd
import numpy as np

# Load original dataset
df = pd.read_csv("data/fintech_applications.csv")

print("Original Dataset Shape:", df.shape)

# 1. Loan to Annual Income Ratio
df["loan_to_annual_income"] = (
    df["loan_amount"] / (df["monthly_income"] * 12)
)

# 2. Proposed EMI
df["proposed_emi"] = df["loan_amount"] * 0.035

# 3. Total Monthly EMI
df["total_monthly_emi"] = (
    df["existing_emi"] + df["proposed_emi"]
)

# 4. EMI to Income Ratio
df["emi_to_income_ratio"] = (
    df["total_monthly_emi"] / df["monthly_income"]
)

# 5. Credit Score Band
df["credit_score_band"] = pd.cut(
    df["credit_score"],
    bins=[299, 500, 600, 700, 800, 900],
    labels=["Very Low", "Low", "Fair", "Good", "Excellent"]
)

# 6. Age Group
df["age_group"] = pd.cut(
    df["age"],
    bins=[17, 25, 35, 45, 55, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "55+"]
)

# Save engineered dataset
df.to_csv("data/fintech_features.csv", index=False)

print("\nFEATURE ENGINEERING COMPLETED!")
print("New Dataset Shape:", df.shape)

print("\nNew Features:")
print([
    "loan_to_annual_income",
    "proposed_emi",
    "total_monthly_emi",
    "emi_to_income_ratio",
    "credit_score_band",
    "age_group"
])

print("\nSample Data:")
print(df.head())
