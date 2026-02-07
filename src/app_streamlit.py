from __future__ import annotations
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="FraudShield Prototype", layout="wide")
st.title("FraudShield: AI Fraud Detection Prototype")
st.caption("Upload transactions CSV, choose a threshold, and flag suspicious activity.")

model_path = st.text_input("Model path", "models/model.joblib")
threshold = st.slider("Fraud threshold", 0.01, 0.99, 0.50, 0.01)

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)

try:
    clf = load_model(model_path)
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

uploaded = st.file_uploader("Upload CSV (feature columns only; no label required)", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to run predictions. Tip: first train model using src/train.py")
    st.stop()

df = pd.read_csv(uploaded)
st.subheader("Input Preview")
st.dataframe(df.head(20), use_container_width=True)

try:
    proba = clf.predict_proba(df)[:, 1]
except Exception as e:
    st.error(f"Prediction failed. Ensure CSV columns match training features. Error: {e}")
    st.stop()

out = df.copy()
out["fraud_probability"] = proba
out["fraud_pred"] = (proba >= threshold).astype(int)

st.subheader("Results")
c1, c2, c3 = st.columns(3)
c1.metric("Flagged Fraud", int(out["fraud_pred"].sum()))
c2.metric("Total Transactions", len(out))
c3.metric("Threshold", f"{threshold:.2f}")

st.subheader("Top Suspicious (sorted by probability)")
st.dataframe(out.sort_values("fraud_probability", ascending=False).head(50), use_container_width=True)

csv = out.to_csv(index=False).encode("utf-8")
st.download_button("Download results CSV", data=csv, file_name="fraudshield_results.csv", mime="text/csv")
