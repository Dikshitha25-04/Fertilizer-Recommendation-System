import streamlit as st
import numpy as np

# --- Use the same objects you defined in app.py ---
# Make sure to import them
from app import xgb_model, tabnet_model, scaler, le_crop, le_fert, meta_model, le_soil

st.set_page_config(page_title="🌱 Fertilizer Recommendation System", layout="centered")
st.title("🌾 Fertilizer Recommendation System")
st.markdown("Enter soil nutrients (N, P, K) and crop type to get fertilizer recommendation")

# ---------------- Inputs ----------------
N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=50)
P = st.number_input("Phosphorous (P)", min_value=0, max_value=200, value=50)
K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=50)

# Crop input
crop_options = list(le_crop.classes_)
crop = st.selectbox("Crop Type", crop_options)

# Encode crop
crop_encoded = le_crop.transform([crop])[0]

soil_options = list(le_soil.classes_)   # Soil encoder from app.py
soil = st.selectbox("Soil Type", soil_options)
soil_encoded = le_soil.transform([soil])[0]

temparature = st.number_input("Temparature (°C)", min_value=0, max_value=60, value=25)
humidity = st.number_input("Humidity (%)", min_value=0, max_value=100, value=50)
moisture = st.number_input("Moisture (%)", min_value=0, max_value=100, value=30)

# ---------------- Prediction ----------------
if st.button("🔍 Recommend Fertilizer"):
    # Prepare input
    input_features = np.array([[crop_encoded, N, P, K, soil_encoded, 
                            temparature, humidity, moisture]])


    # Base model probabilities
    proba_xgb = xgb_model.predict_proba(input_features)
    proba_tabnet = tabnet_model.predict_proba(scaler.transform(input_features))

    # Stacking input
    stack_input = np.hstack((proba_xgb, proba_tabnet))

    # Final prediction
    fert_pred_encoded = meta_model.predict(stack_input)[0]
    fert_pred = le_fert.inverse_transform([fert_pred_encoded])[0]

    st.success(f"🌱 Recommended Fertilizer for {crop}: **{fert_pred}**")
