
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/fintech_applications.csv")

# Select features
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

X = df[features].copy()

# Target
y = df["application_status"].map({
    "Approved": 1,
    "Declined": 0
})

# Encode categorical features
X = pd.get_dummies(
    X,
    columns=["employment_type", "kyc_status", "city_tier"],
    drop_first=True,
    dtype=int
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/random_forest_model.pkl")

# Save feature columns
joblib.dump(X_train.columns.tolist(), "models/model_features.pkl")

print("MODEL SAVED SUCCESSFULLY!")
print("Location: models/random_forest_model.pkl")
