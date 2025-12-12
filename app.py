import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load trained model and scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# Streamlit app settings
st.set_page_config(page_title="Diabetes Mellitus Prediction", page_icon="🩺")
st.title("🩺 Diabetes Mellitus Prediction App")
st.markdown("Enter your health parameters below and predict the risk of diabetes:")

# Input fields
preg = st.number_input("Pregnancies", 0, 20, 0)
glucose = st.number_input("Glucose (mg/dL)", 0, 300, 100)
bp = st.number_input("Blood Pressure (mm Hg)", 0, 200, 70)
skin = st.number_input("Skin Thickness (mm)", 0, 100, 20)
insulin = st.number_input("Insulin (mu U/ml)", 0, 1000, 80)
bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.number_input("Age", 0, 120, 30)

# Threshold
st.markdown("---")
threshold = st.slider("Decision Threshold (default: 0.5)", 0.0, 1.0, 0.5, step=0.01)

# Predict button
if st.button("🔍 Predict"):
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    scaled_data = scaler.transform(input_data)
    prob = model.predict_proba(scaled_data)[0][1]
    prediction = 1 if prob >= threshold else 0

# Risk levels
    if prob < 0.4:
        risk = "Low"
        color = "green"
    elif prob < 0.7:
        risk = "Moderate"
        color = "orange"
    else:
        risk = "High"
        color = "red"

    st.markdown("---")
    if prediction == 1:
        st.error(f"🚨 **Prediction: Diabetic**")
    else:
        st.success(f"✅ **Prediction: Not Diabetic**")

    st.markdown(f"**🧪 Probability:** `{prob:.2f}`")
    st.markdown(f"**⚠️ Risk Level:** :{color}[{risk}]")

