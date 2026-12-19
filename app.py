#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("model.pkl")

st.set_page_config(page_title="Diabetis Diagnosis Prediction", page_icon="🩺")

st.title("🩺 Diabetis Diagnosis Prediction")

st.write("Enter the feature values below to predict the diagnosis.")

# User Inputs
Pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
Glucose = st.number_input("Glucose", min_value=0, step=1)
BloodPressure = st.number_input("BloodPressure", min_value=0, step=1)
SkinThickness = st.number_input("SkinThickness", min_value=0, step=1)
Insulin = st.number_input("Insulin", min_value=0, step=1)
BMI = st.number_input("BMI", min_value=0.0, format="%.4f")
DiabetesPedigreeFunction = st.number_input("DiabetesPedigreeFunction", min_value=0.0, format="%.4f")
Age = st.number_input("Age", min_value=0, step=1)


if st.button("Predict Diagnosis"):

    input_data = np.array([[
        Pregnancies,
        Glucose,
        BloodPressure,
        SkinThickness,
        Insulin,
        BMI,
        DiabetesPedigreeFunction,
        Age
    ]])
    # Predict
    prediction = model.predict(input_data)

    # Display Result
    if prediction[0] == "Yes" or prediction[0] == 1:
        st.error("🔴 Diagnosis: Patient is Daibetic")
    else:
        st.success("🟢 Diagnosis: Patient is Not Daibetic")

