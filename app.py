import streamlit as st
import pandas as pd
import pickle

model = pickle.load(open("heart_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Heart Disease Prediction")

age = st.number_input("Age", 1, 120, 50)
sex = st.selectbox("Sex (1 = male, 0 = female)", [0, 1])
cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120", [0, 1])
restecg = st.selectbox("Resting ECG", [0, 1, 2])
thalach = st.number_input("Max Heart Rate", 50, 250, 150)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])
thal = st.selectbox("Thal", [0, 1, 2, 3])

if st.button("Predict"):
    data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]],
                         columns=["age", "sex", "chest_pain_type", "resting_bp", "cholestoral", "fasting_blood_sugar", "restecg", "max_hr", "exang", "oldpeak", "slope", "num_major_vessels", "thal"])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    if prediction[0] == 1:
        st.error("The model predicts heart disease")
    else:
        st.success("The model predicts no heart disease")
