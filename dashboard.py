import streamlit as st
import pandas as pd
import joblib

st.title("Fraud Detection Dashboard")

model = joblib.load("models/xgb_fraud_model.pkl")

uploaded = st.file_uploader("Upload CSV for predictions")

if uploaded:
    df = pd.read_csv(uploaded)
    st.write("Input data:", df.head())

    probs = model.predict_proba(df)[:,1]
    preds = (probs > 0.5).astype(int)

    df["fraud_proba"] = probs
    df["prediction"] = preds

    st.write("Predictions:", df.head())
    st.download_button("Download predictions", df.to_csv(index=False), file_name="predictions.csv")
