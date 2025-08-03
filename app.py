import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow import keras
from keras.models import load_model

# Load model and preprocessor
model = load_model("model.h5")
preprocessor = joblib.load("preprocessor.pkl")

# App title
st.set_page_config(page_title="Customer Exit Prediction", layout="centered")
st.markdown("""
    <h1 style='text-align: center; color: #3c8dbc;'>🔍 Customer Churn Prediction</h1>
    <p style='text-align: center;'>Enter customer details below to predict the probability of exit.</p>
""", unsafe_allow_html=True)

# Input form
with st.form("prediction_form"):
    st.subheader("📋 Customer Information")
    credit_score = st.slider("Credit Score", 300, 850, 650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.slider("Age", 18, 100, 40)
    tenure = st.number_input("Tenure (years with bank)", min_value=0, max_value=10, value=3)
    balance = st.number_input("Account Balance", min_value=0.0, max_value=300000.0, value=50000.0)
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
    has_cr_card = st.radio("Has Credit Card?", ["Yes", "No"])
    is_active = st.radio("Is Active Member?", ["Yes", "No"])
    salary = st.number_input("Estimated Salary", min_value=0.0, value=60000.0)

    submitted = st.form_submit_button("🔮 Predict")

# On submit
if submitted:
    # Map categorical values
    has_cr_card = 1 if has_cr_card == "Yes" else 0
    is_active = 1 if is_active == "Yes" else 0

    # Prepare input DataFrame
    input_df = pd.DataFrame([{
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_cr_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary
    }])

    # Preprocess input
    X_input = preprocessor.transform(input_df)

    # Predict
    prob = model.predict(X_input)[0][0] # type: ignore
    pred = int(prob > 0.5)

    # Result
    st.markdown("---")
    st.subheader("📊 Prediction Result")

    st.success(f"Probability of customer exiting: **{prob * 100:.2f}%**")
    
    if pred == 1:
        st.error("⚠️ Likely to exit. Consider customer retention strategies.")
    else:
        st.success("✅ Unlikely to exit. Customer seems satisfied.")

    st.markdown("---")
