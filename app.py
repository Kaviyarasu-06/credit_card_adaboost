# app.py
import streamlit as st
import numpy as np
import pickle

# Load trained AdaBoost model
with open("adaboost_credit_model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("💳 Credit Default Prediction App")
st.write("Predict whether a customer will default on their next payment using AdaBoost.")

# Features to input (including 'ID' since the model expects 24 features)
feature_names = [
    'ID',
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
]

st.subheader("Enter customer details:")

# Collect input values
inputs = []
for feature in feature_names:
    value = st.number_input(f"{feature}:", step=1.0, value=0.0)
    inputs.append(value)

# Make prediction
if st.button("Predict Default"):
    input_data = np.array(inputs).reshape(1, -1)  # include ID
    prediction = model.predict(input_data)[0]

    st.write(f"**Customer ID:** {inputs[0]}")
    if prediction == 1:
        st.error("⚠️ Prediction: The customer is likely to **default** on payment.")
    else:
        st.success("✅ Prediction: The customer is **not likely** to default.")

st.write("---")
st.caption("Model: AdaBoostClassifier (trained on UCI Credit Dataset including ID)")
