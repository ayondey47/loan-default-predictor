import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
import pandas as pd
from src.generator import generate_loans
from src.features import engineer_features, get_feature_columns
from src.explainer import beeswarm_figure

st.set_page_config(page_title="Explain — Loan Default Predictor", page_icon="🔍", layout="wide")
st.title("🔍 Global SHAP Explainability")

if "model" not in st.session_state:
    st.warning("Train the model first on the **1 Train** page.")
    st.stop()

if st.button("Generate Global SHAP Plots"):
    with st.spinner("Computing SHAP values for 500 samples…"):
        df = engineer_features(generate_loans(500, seed=123))
        X = df[get_feature_columns(df)].values
        fig = beeswarm_figure(st.session_state["model"], X)
    st.pyplot(fig)
    st.caption("Each point is one loan. Red = high feature value, Blue = low. Horizontal position = SHAP impact on default probability.")
