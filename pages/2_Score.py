import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
from src.scorer import score_one

st.set_page_config(page_title="Score — Loan Default Predictor", page_icon="📊", layout="wide")
st.title("📊 Score Applicant")

if "model" not in st.session_state:
    st.warning("Train the model first on the **1 Train** page.")
    st.stop()

with st.form("applicant"):
    c1, c2, c3 = st.columns(3)
    credit_score = c1.number_input("Credit Score", 300, 850, 680)
    annual_income = c2.number_input("Annual Income ($)", 10000, 500000, 65000, step=1000)
    loan_amount = c3.number_input("Loan Amount ($)", 500, 50000, 15000, step=500)
    c4, c5, c6 = st.columns(3)
    loan_term = c4.selectbox("Loan Term (months)", [36, 60])
    employment_years = c5.number_input("Employment Years", 0.0, 40.0, 5.0, step=0.5)
    debt_to_income = c6.number_input("Debt-to-Income Ratio", 0.0, 1.0, 0.25, step=0.01)
    c7, c8, c9 = st.columns(3)
    num_open_accounts = c7.number_input("Open Accounts", 1, 30, 6)
    num_derogatory_marks = c8.number_input("Derogatory Marks", 0, 10, 0)
    home_ownership = c9.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE"])
    loan_purpose = st.selectbox("Loan Purpose", ["debt_consolidation","home_improvement","major_purchase","other"])
    submitted = st.form_submit_button("Score", use_container_width=True)

if submitted:
    features = {
        "credit_score": credit_score, "annual_income": float(annual_income),
        "loan_amount": float(loan_amount), "loan_term": loan_term,
        "employment_years": float(employment_years), "debt_to_income": float(debt_to_income),
        "num_open_accounts": num_open_accounts, "num_derogatory_marks": num_derogatory_marks,
        "home_ownership": home_ownership, "loan_purpose": loan_purpose,
    }
    prob, tier, factors = score_one(st.session_state["model"], features)
    color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}[tier]
    col1, col2 = st.columns(2)
    col1.metric("Default Probability", f"{prob:.1%}")
    col1.markdown(f"### Risk Tier: {color} {tier}")
    with col2:
        st.subheader("Top Risk Factors (SHAP)")
        for f in factors:
            direction_icon = "⬆️" if "increases" in f["direction"] else "⬇️"
            st.markdown(f"**{f['feature']}** — {direction_icon} {f['direction']} (SHAP: {f['shap_value']:+.3f})")
