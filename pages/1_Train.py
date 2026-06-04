import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
import pandas as pd
from src.generator import generate_loans
from src.features import engineer_features, get_feature_columns, TARGET_COL
from src.model import train_model, load_model

st.set_page_config(page_title="Train — Loan Default Predictor", page_icon="🔧", layout="wide")
st.title("🔧 Train Model")

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "loans.csv")
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "model.pkl")

if st.button("Train on Sample Data (5,000 loans)", type="primary"):
    with st.spinner("Training XGBoost with 5-fold CV…"):
        df = pd.read_csv(DATA_PATH)
        df_eng = engineer_features(df)
        X = df_eng[get_feature_columns(df_eng)].values
        y = df_eng[TARGET_COL].values
        result = train_model(X, y, get_feature_columns(df_eng))
        result.save(MODEL_PATH)
        st.session_state["model"] = result
    st.success("Model trained and saved.")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROC-AUC", f"{result.roc_auc:.3f}")
    col2.metric("F1", f"{result.f1:.3f}")
    col3.metric("Precision", f"{result.precision:.3f}")
    col4.metric("Recall", f"{result.recall:.3f}")
    st.info(f"Decision threshold: {result.threshold}")

if os.path.exists(MODEL_PATH) and "model" not in st.session_state:
    st.session_state["model"] = load_model(MODEL_PATH)
    st.info("Loaded previously trained model.")
