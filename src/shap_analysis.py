
import pandas as pd
import shap
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/fintech_applications.csv")

# Features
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

# Encode categorical columns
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

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# SHAP explainer
explainer = shap.TreeExplainer(model)

# Select sample of test data
X_sample = X_test.sample(
    n=200,
    random_state=42
)

# Calculate SHAP values
shap_values = explainer.shap_values(X_sample)

# Plot feature importance
shap.summary_plot(
    shap_values[:, :, 1],
    X_sample,
    show=False
)

plt.title("SHAP Feature Importance")
plt.tight_layout()
plt.savefig("reports/shap_summary.png", dpi=300)
plt.show()

print("SHAP ANALYSIS COMPLETED!")
