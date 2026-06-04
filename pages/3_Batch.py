import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import streamlit as st
import pandas as pd
from src.scorer import score_batch

st.set_page_config(page_title="Batch Score — Loan Default Predictor", page_icon="📋", layout="wide")
st.title("📋 Batch Score")

if "model" not in st.session_state:
    st.warning("Train the model first on the **1 Train** page.")
    st.stop()

uploaded = st.file_uploader("Upload loan CSV", type="csv")
if uploaded:
    df = pd.read_csv(uploaded)
    st.dataframe(df.head(), use_container_width=True)
    if st.button("Score All", type="primary"):
        with st.spinner("Scoring…"):
            result_df = score_batch(st.session_state["model"], df)
        st.success(f"Scored {len(result_df)} applicants.")
        st.dataframe(result_df[["default_probability","risk_tier"] + list(df.columns[:5])],
                     use_container_width=True, hide_index=True)
        st.download_button("Download Scored CSV", result_df.to_csv(index=False).encode(),
                           "scored_loans.csv", "text/csv", use_container_width=True)
