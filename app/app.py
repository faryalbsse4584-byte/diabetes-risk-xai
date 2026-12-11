from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Type 2 Diabetes Risk & XAI", layout="wide")

# Load serialized model bundle and SHAP TreeExplainer at startup
@st.cache_resource
def load_artifacts():
    model_path = Path(__file__).resolve().parent.parent / "models" / "xgb_diabetes_bundle.joblib"
    bundle = joblib.load(model_path)
    explainer = shap.TreeExplainer(bundle["model"])
    return bundle, explainer

bundle, explainer = load_artifacts()
model = bundle["model"]
threshold = bundle["threshold"]
feature_order = bundle["features"]

st.title("Explainable AI: Early Risk Prediction of Type 2 Diabetes")
st.warning(
    "**Medical Disclaimer (Non-Diagnostic Tool):** This application is an academic research "
    "prototype developed for clinical decision-support demonstration only. It does not provide "
    "a medical diagnosis. Always consult a qualified healthcare professional for medical advice."
)

# Preset patient profiles for quick demonstration
PRESETS = {
    "Custom Input": None,
    "Preset 1: Low-Risk Young Adult": {
        "HighBP": 0, "HighChol": 0, "CholCheck": 1, "BMI": 22.0, "Smoker": 0,
        "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 1,
        "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 1, "MentHlth": 0, "PhysHlth": 0, "DiffWalk": 0, "Sex": 0,
        "Age": 3, "Education": 6, "Income": 7
    },
    "Preset 2: Moderate-Risk Middle-Aged": {
        "HighBP": 1, "HighChol": 0, "CholCheck": 1, "BMI": 29.0, "Smoker": 1,
        "Stroke": 0, "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 0,
        "Veggies": 1, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 3, "MentHlth": 5, "PhysHlth": 4, "DiffWalk": 0, "Sex": 1,
        "Age": 8, "Education": 5, "Income": 5
    },
    "Preset 3: High-Risk Clinical Profile": {
        "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 36.0, "Smoker": 1,
        "Stroke": 0, "HeartDiseaseorAttack": 1, "PhysActivity": 0, "Fruits": 0,
        "Veggies": 0, "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0,
        "GenHlth": 5, "MentHlth": 10, "PhysHlth": 15, "DiffWalk": 1, "Sex": 1,
        "Age": 11, "Education": 4, "Income": 3
    }
}

selected_preset = st.sidebar.selectbox("Load Patient Profile", list(PRESETS.keys()))
defaults = PRESETS[selected_preset] or PRESETS["Preset 2: Moderate-Risk Middle-Aged"]

st.sidebar.header("Clinical & Lifestyle Indicators")
def yn(label, key):
    return 1 if st.sidebar.selectbox(label, ["No", "Yes"], index=defaults[key]) == "Yes" else 0

inputs = {
    "HighBP": yn("High Blood Pressure", "HighBP"),
    "HighChol": yn("High Cholesterol", "HighChol"),
    "CholCheck": yn("Cholesterol Check (Past 5 Yrs)", "CholCheck"),
    "BMI": st.sidebar.slider("Body Mass Index (BMI)", 12.0, 70.0, float(defaults["BMI"]), 0.5),
    "Smoker": yn("Smoked >= 100 Cigarettes in Life", "Smoker"),
    "Stroke": yn("History of Stroke", "Stroke"),
    "HeartDiseaseorAttack": yn("Coronary Heart Disease / MI", "HeartDiseaseorAttack"),
    "PhysActivity": yn("Physical Activity (Past 30 Days)", "PhysActivity"),
    "Fruits": yn("Consumes Fruit >= 1x/Day", "Fruits"),
    "Veggies": yn("Consumes Vegetables >= 1x/Day", "Veggies"),
    "HvyAlcoholConsump": yn("Heavy Alcohol Consumption", "HvyAlcoholConsump"),
    "AnyHealthcare": yn("Has Healthcare Coverage", "AnyHealthcare"),
    "NoDocbcCost": yn("Avoided Doctor Due to Cost", "NoDocbcCost"),
    "GenHlth": st.sidebar.slider("General Health (1=Excellent, 5=Poor)", 1, 5, int(defaults["GenHlth"])),
    "MentHlth": st.sidebar.slider("Poor Mental Health Days (Past 30)", 0, 30, int(defaults["MentHlth"])),
    "PhysHlth": st.sidebar.slider("Poor Physical Health Days (Past 30)", 0, 30, int(defaults["PhysHlth"])),
    "DiffWalk": yn("Difficulty Walking or Climbing Stairs", "DiffWalk"),
    "Sex": 1 if st.sidebar.selectbox("Sex", ["Female", "Male"], index=defaults["Sex"]) == "Male" else 0,
    "Age": st.sidebar.slider("Age Category (1=18-24 ... 13=80+)", 1, 13, int(defaults["Age"])),
    "Education": st.sidebar.slider("Education Level (1-6)", 1, 6, int(defaults["Education"])),
    "Income": st.sidebar.slider("Income Scale (1-8)", 1, 8, int(defaults["Income"])),
}

input_df = pd.DataFrame([inputs])[feature_order]

# Run prediction and single-row SHAP explanation
prob = float(model.predict_proba(input_df)[0, 1])
is_high_risk = prob >= threshold

col1, col2 = st.columns([1, 1.4])

with col1:
    st.subheader("Risk Assessment")
    st.metric(label="Predicted Diabetes Risk Probability", value=f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    if is_high_risk:
        st.error(f"**Elevated Risk Detected** (Probability ≥ Tuned Threshold of {threshold:.2f})")
    else:
        st.success(f"**Lower Risk Profile** (Probability < Tuned Threshold of {threshold:.2f})")
    st.caption("Model: Tuned XGBoost Classifier | Dataset: CDC BRFSS Health Indicators")

with col2:
    st.subheader("Patient-Level SHAP Explanation")
    shap_exp = explainer(input_df)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    shap.plots.waterfall(shap_exp[0], max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig)
