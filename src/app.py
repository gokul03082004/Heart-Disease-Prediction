import streamlit as st
import pandas as pd
import joblib
import os

# Dynamically detect path (works on laptop + cloud)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "..", "models", "heart_model.pkl")
preprocessor_path = os.path.join(BASE_DIR, "..", "models", "preprocessor.pkl")
data_path = os.path.join(BASE_DIR, "..", "data", "heart.csv")

model = joblib.load(model_path)
preprocessor = joblib.load(preprocessor_path)
df = pd.read_csv(data_path)

st.title("❤️ Heart Disease Prediction")

inputs = {}

for col in df.columns:
    if col in ["HadHeartAttack", "HadAngina", "target"]:
        continue

    if df[col].dtype == "object":
        inputs[col] = st.selectbox(col, sorted(df[col].dropna().unique()))
    else:
        inputs[col] = st.number_input(col, value=float(df[col].median()))

if st.button("Predict"):
    sample = pd.DataFrame([inputs])
    processed = preprocessor.transform(sample)
    proba = model.predict_proba(processed)[0][1] * 100

    st.write(f"📊 **Risk Probability: `{proba:.2f}%`**")

    if proba > 50:
        st.error("🚨 HIGH RISK — Seek medical consultation.")
    else:
        st.success("💚 LOW RISK — No major risk detected.")
