# streamlit_app_raw_only.py
import streamlit as st
import numpy as np
import joblib
import pandas as pd

# ----------------- Load trained model and scaler -----------------
model = joblib.load("model2.pkl")    # your trained Random Forest
scaler = joblib.load("scaler1.pkl")  # the scaler used during training

st.title("House Price Prediction")
st.write("Enter house details to predict the price:")

# ----------------- Inputs (Raw Values Only) -----------------
st.subheader("Enter house details (human-friendly values)")
area = st.number_input("Area (sq ft)", min_value=100.0, max_value=10000.0, value=1200.0)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
stories = st.number_input("Stories", min_value=1, max_value=5, value=1)
mainroad = st.selectbox("Main Road?", ["Yes", "No"])
guestroom = st.selectbox("Guest Room?", ["Yes", "No"])
basement = st.selectbox("Basement?", ["Yes", "No"])
hotwaterheating = st.selectbox("Hot Water Heating?", ["Yes", "No"])
airconditioning = st.selectbox("Air Conditioning?", ["Yes", "No"])
parking = st.number_input("Parking", min_value=0, max_value=5, value=1)
prefarea = st.selectbox("Preferred Area?", ["Yes", "No"])
furnishingstatus = st.selectbox("Furnishing Status", ["Furnished", "Semi-furnished", "Unfurnished"])

# ----------------- Preprocess raw inputs -----------------
mainroad = 1 if mainroad == "Yes" else 0
guestroom = 1 if guestroom == "Yes" else 0
basement = 1 if basement == "Yes" else 0
hotwaterheating = 1 if hotwaterheating == "Yes" else 0
airconditioning = 1 if airconditioning == "Yes" else 0
prefarea = 1 if prefarea == "Yes" else 0
furnishing_semi = 1 if furnishingstatus == "Semi-furnished" else 0
furnishing_unfurnished = 1 if furnishingstatus == "Unfurnished" else 0

# Build DataFrame with correct column names
columns = ['area','bedrooms','bathrooms','stories',
           'mainroad','guestroom','basement',
           'hotwaterheating','airconditioning','parking',
           'prefarea','furnishingstatus_semi-furnished',
           'furnishingstatus_unfurnished']

input_df = pd.DataFrame([[area, bedrooms, bathrooms, stories,
                          mainroad, guestroom, basement,
                          hotwaterheating, airconditioning, parking,
                          prefarea, furnishing_semi, furnishing_unfurnished]],
                        columns=columns)

# Scale input exactly like training
input_scaled = scaler.transform(input_df)

# ----------------- Predict -----------------
if st.button("Predict Price"):
    predicted_price = model.predict(input_scaled)[0]
    st.success(f"Predicted House Price: {predicted_price:.2f} lakhs")
