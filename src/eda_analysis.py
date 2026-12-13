
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/fintech_applications.csv")

print("=" * 45)
print("FINTECH APPLICATION ANALYSIS")
print("=" * 45)

# 1. Total applications
total = len(df)

# 2. Approved and declined
approved = (df["application_status"] == "Approved").sum()
declined = (df["application_status"] == "Declined").sum()

# 3. Calculate percentages
approval_rate = approved / total * 100
decline_rate = declined / total * 100

print("\nTOTAL APPLICATIONS:", total)
print("APPROVED:", approved)
print("DECLINED:", declined)

print("\nAPPROVAL RATE:", round(approval_rate, 2), "%")
print("DECLINE RATE:", round(decline_rate, 2), "%")

# 4. Decline reason analysis
print("\nDECLINE REASON ANALYSIS")

decline_reasons = (
    df[df["application_status"] == "Declined"]
    ["decline_reason"]
    .value_counts()
)

print(decline_reasons)

# 5. Credit score analysis
print("\nCREDIT SCORE ANALYSIS")

df["credit_score_group"] = pd.cut(
    df["credit_score"],
    bins=[299, 500, 600, 700, 800, 900],
    labels=[
        "300-500",
        "501-600",
        "601-700",
        "701-800",
        "801-900"
    ]
)

credit_analysis = pd.crosstab(
    df["credit_score_group"],
    df["application_status"],
    normalize="index"
) * 100

print(credit_analysis.round(2))

# 6. Income analysis
print("\nINCOME ANALYSIS")

df["income_group"] = pd.cut(
    df["monthly_income"],
    bins=[0, 25000, 50000, 100000, 200000],
    labels=[
        "Below 25K",
        "25K-50K",
        "50K-100K",
        "Above 100K"
    ]
)

income_analysis = pd.crosstab(
    df["income_group"],
    df["application_status"],
    normalize="index"
) * 100

print(income_analysis.round(2))

# 7. FOIR analysis
print("\nFOIR ANALYSIS")

df["foir_group"] = pd.cut(
    df["foir"],
    bins=[-np.inf, 30, 40, 50, 60, np.inf],
    labels=[
        "Below 30%",
        "30-40%",
        "40-50%",
        "50-60%",
        "Above 60%"
    ]
)

foir_analysis = pd.crosstab(
    df["foir_group"],
    df["application_status"],
    normalize="index"
) * 100

print(foir_analysis.round(2))

print("\nEDA ANALYSIS COMPLETED!")

# Set chart style
sns.set_theme(style="whitegrid")

# Chart 1: Approval vs Decline
plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="application_status"
)

plt.title("Application Approval vs Decline")
plt.xlabel("Application Status")
plt.ylabel("Number of Applications")

plt.tight_layout()
plt.show()


# Chart 2: Decline Reasons
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df[df["application_status"] == "Declined"],
    y="decline_reason",
    order=decline_reasons.index
)

plt.title("Application Decline Reasons")
plt.xlabel("Number of Applications")
plt.ylabel("Decline Reason")

plt.tight_layout()
plt.show()


# Chart 3: Credit Score Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="credit_score",
    hue="application_status",
    bins=25,
    multiple="stack"
)

plt.title("Credit Score Distribution")
plt.tight_layout()
plt.show()


# Chart 4: FOIR vs Application Status
plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="application_status",
    y="foir"
)

plt.title("FOIR vs Application Status")
plt.tight_layout()
plt.show()
