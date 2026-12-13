
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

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

# Target encoding
y = df["application_status"].map({
    "Approved": 1,
    "Declined": 0
})

# Categorical encoding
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

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\nRANDOM FOREST RESULTS")
print("==============================")

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Declined", "Approved"]
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

# Feature Importance Analysis
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE:")
print(importance.to_string(index=False))


print("\nRANDOM FOREST TRAINING COMPLETED!")
