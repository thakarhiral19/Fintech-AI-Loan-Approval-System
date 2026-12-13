
import pandas as pd

# Load dataset
df = pd.read_csv("data/fintech_applications.csv")

# Select input features
features = [
    "age",
    "monthly_income",
    "credit_score",
    "loan_amount",
    "existing_emi",
    "proposed_emi",
    "foir",
    "employment_type",
    "kyc_status",
    "city_tier"
]

# Input data
X = df[features].copy()

# Target variable
y = df["application_status"].map({
    "Approved": 1,
    "Declined": 0
})

# Convert categorical columns into numeric columns
X = pd.get_dummies(
    X,
    columns=["employment_type", "kyc_status", "city_tier"],
    drop_first=True,
    dtype=int
)

print("FEATURE DATA SHAPE:", X.shape)
print("TARGET DATA SHAPE:", y.shape)

print("\nFEATURE COLUMNS:")
print(X.columns.tolist())

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())

print("\nMISSING VALUES:")
print(X.isnull().sum().sum())

print("\nDATA PREPARATION COMPLETED!")
