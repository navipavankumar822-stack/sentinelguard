import joblib
import pandas as pd
import streamlit as st

st.title("SentinelGuard Fraud Checker")
bundle = joblib.load("models/fraud.joblib")

amount = st.number_input("Amount", value=500.0)
hour = st.slider("Hour (0-23)", 0, 23, 2)
device_risk = st.slider("Device Risk", 0.0, 1.0, 0.8)
ip_risk = st.slider("IP Risk", 0.0, 1.0, 0.75)

if st.button("Check Transaction"):
    row = pd.DataFrame([{"amount": amount, "hour": hour, "device_risk": device_risk, "ip_risk": ip_risk}])[bundle["features"]]
    score = float(bundle["model"].predict_proba(row)[:, 1][0])
    st.metric("Fraud Probability", f"{score:.2%}")
    st.warning("HIGH RISK — Flag for review") if score >= bundle["threshold"] else st.success("LOW RISK — Looks normal")