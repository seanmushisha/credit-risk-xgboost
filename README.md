# Credit Risk Modeling: Predicting Loan Default with XGBoost

## Project Overview
This project builds and compares machine learning models to predict loan default using the Home Credit Default Risk dataset. The goal is to identify which model performs best for credit risk assessment and to understand the key drivers of default.

**Key Question:** Can we predict whether a borrower will default on a loan using application and payment history data?

**Models Used:** Logistic Regression (baseline) vs. XGBoost (advanced)

**Best Performance:** XGBoost achieved **65.9% recall** after tuning, outperforming Logistic Regression on all key metrics.

---

## Dataset
- **Source:** Home Credit Default Risk (Kaggle)
- **Size:** ~300,000 loan records
- **Target Variable:** `TARGET` (1 = default, 0 = no default)
- **Key Features:**
  - `AMT_INCOME_TOTAL` – Borrower income
  - `AMT_CREDIT` – Loan amount
  - `DAYS_BIRTH` – Age (converted to years)
  - `EXT_SOURCE_1, 2, 3` – External credit scores
  - `DEBT_TO_INCOME_RATIO` – Engineered feature

---

## Key Findings
- **Top Predictors:** External credit scores (`EXT_SOURCE_1`, `2`, `3`), education level, employment status, and credit bureau inquiries.
- **Model Comparison:**
  | Model | Accuracy | Recall | Precision | F1 |
  |-------|----------|--------|-----------|-----|
  | Logistic Regression | 58.9% | 61.0% | 11.6% | 19.5% |
  | XGBoost (tuned) | **70.7%** | **65.9%** | **16.9%** | **26.9%** |
- **Insight:** XGBoost is the preferred model for this use case, as it catches more defaults while maintaining higher overall performance.

---

## Tools & Technologies
- **Python:** pandas, numpy, scikit-learn, XGBoost, matplotlib, seaborn
- **SQL:** pandasql, SQLite
- **Visualization:** matplotlib, seaborn
- **Version Control:** Git, GitHub

---

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/credit-risk-xgboost.git
---

## Project Structure
