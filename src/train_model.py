
import pandas as pd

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

# Target encoding
y = df["application_status"].map({
    "Approved": 1,
    "Declined": 0
})

# Convert categorical features
X = pd.get_dummies(
    X,
    columns=["employment_type", "kyc_status", "city_tier"],
    drop_first=True,
    dtype=int
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display results
print("TRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)

print("\nTRAINING TARGET DISTRIBUTION:")
print(y_train.value_counts())

print("\nTESTING TARGET DISTRIBUTION:")
print(y_test.value_counts())

print("\nTRAIN-TEST SPLIT COMPLETED!")

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
# Create Logistic Regression pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(max_iter=1000))
])
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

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

print("\nMODEL TRAINING COMPLETED!")
