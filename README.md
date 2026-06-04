# Loan Default Predictor

XGBoost credit risk model with SHAP explainability. Scores loan applicants with a default probability, risk tier (Low/Medium/High), and the top 3 factors driving the decision.

## Features
- 5-fold stratified cross-validation with ROC-AUC, F1, precision, recall
- Decision threshold tuned to minimise false negatives
- Per-applicant SHAP waterfall charts
- Global SHAP beeswarm + feature importance
- Batch scoring via CSV upload

## Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tests
```bash
pytest tests/ -v
```
