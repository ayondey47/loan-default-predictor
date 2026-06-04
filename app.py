import streamlit as st

st.set_page_config(page_title="Loan Default Predictor", page_icon="🏦", layout="wide")
st.title("🏦 Loan Default Predictor")
st.markdown(
    "XGBoost credit risk model with SHAP explainability. "
    "Train on synthetic loan data, score individual applicants, or batch-score a CSV."
)
st.page_link("pages/1_Train.py", label="Train model →", icon="🔧")
