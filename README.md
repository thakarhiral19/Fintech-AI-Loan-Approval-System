# Fintech AI – Loan Approval Prediction System

An end-to-end Fintech Data Science and Machine Learning project that predicts loan application approval status using applicant financial information, machine learning models, and an interactive Streamlit dashboard.

## Project Overview

This project demonstrates how machine learning can be applied to a fintech loan application workflow.

It includes synthetic financial data generation, exploratory data analysis (EDA), feature engineering, machine learning model training, model explainability using SHAP, and an interactive prediction dashboard.

**Important:** This project uses synthetic data generated for educational purposes. It is not intended for real-world lending or credit decisions.

## Key Features

- Synthetic dataset containing 5,000 loan applications.
- Exploratory Data Analysis (EDA).
- Feature engineering and data preprocessing.
- Logistic Regression model.
- Random Forest classification model.
- Model evaluation using Accuracy, Precision, Recall, and F1-score.
- Feature importance analysis.
- SHAP-based model explainability.
- Individual loan application prediction.
- Interactive Streamlit dashboard.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| Model Saving | Joblib |
| Development | VS Code, Jupyter Notebook |

## Machine Learning Models

### 1. Logistic Regression
Used as a baseline classification model.

- Accuracy: 96.20%
- Precision: 94.28%
- Recall: 94.28%
- F1-score: 94.28%

### 2. Random Forest Classifier
Used as the primary prediction model.

- Accuracy: 100%
- Precision: 100%
- Recall: 100%
- F1-score: 100%

**Note:** These results are obtained from a synthetic dataset whose target labels are generated using predefined rules. The high Random Forest score reflects its ability to reproduce those rules, not proven real-world lending performance.

## Dataset Information

The project uses 5,000 synthetically generated loan applications.

Key features include:

- Age
- Monthly Income
- Credit Score
- Employment Type
- Loan Amount
- Existing EMI
- Proposed EMI
- FOIR
- KYC Status
- City Tier

Target variable: `application_status`

- Approved
- Declined

## Project Structure

```text
Fintech_AI_Project/
│
├── data/
│   └── fintech_applications.csv
│
├── notebooks/
│
├── src/
│   ├── generate_data.py
│   ├── prepare_data.py
│   ├── train_model.py
│   ├── random_forest_model.py
│   ├── shap_analysis.py
│   ├── save_model.py
│   └── predict_application.py
│
├── models/
│   ├── random_forest_model.pkl
│   └── model_features.pkl
│
├── reports/
│   └── shap_summary.png
│
├── dashboard/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Fintech-AI-Loan-Approval-System.git
```

### 2. Navigate to the project folder

```bash
cd Fintech-AI-Loan-Approval-System
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

## Dashboard

The Streamlit dashboard allows users to enter applicant details and generate loan application status predictions using the trained Random Forest model.

## Model Explainability

SHAP (SHapley Additive exPlanations) is used to understand how different features contribute to the model's predictions.

The analysis helps demonstrate model interpretability and feature-level contributions.

## Limitations

- The dataset is entirely synthetic.
- Approval labels are generated using predefined business rules.
- There are no actual loan repayment or default outcomes.
- The model does not estimate real-world credit default risk.
- The reported model metrics should not be interpreted as real-world performance.

## Future Improvements

- Integrate real, appropriately governed financial datasets.
- Add model monitoring and validation.
- Improve dashboard visualizations.
- Add model comparison and performance tracking.
- Explore responsible and explainable credit risk modelling.

## Author

**HIRAL THAKAR**

Fintech | Data Science | Machine Learning | Artificial Intelligence

---

*Built as an educational Data Science and Machine Learning project.*