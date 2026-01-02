import streamlit as st
import joblib
import numpy as np
# Load trained model and scaler
model = joblib.load("linear_regression_model.pkl")
scaler = joblib.load("scaler.pkl")

# App Title & Description
st.title("⚡ Household Energy Consumption Prediction")
st.write("This app predicts daily household energy consumption using a trained regression model.")

st.markdown("---")

# User Inputs
household_size = st.number_input("Household Size", min_value=1, max_value=10, value=3)
avg_temperature = st.number_input("Average Temperature (°C)", min_value=-5.0, max_value=50.0, value=25.0)
has_ac = st.selectbox("Does the household have AC?", ["Yes", "No"])
is_weekend = st.selectbox("Is it a weekend?", ["Yes", "No"])


# Convert categorical inputs to numeric
has_ac = 1 if has_ac == "Yes" else 0
is_weekend = 1 if is_weekend == "Yes" else 0
# Prediction Button
if st.button("Predict Energy Consumption"):
    
    # Arrange input features (same order as training)
    input_data = np.array([[household_size,
                             avg_temperature,
                             has_ac,
                             is_weekend]])
    
    
    # Scale input
    input_scaled = scaler.transform(input_data)
    
    # Prediction
    prediction = model.predict(input_scaled)
    
    st.success(f"🔮 Predicted Energy Consumption: {prediction[0]:.2f} kWh")