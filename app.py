import streamlit as st
import joblib
import numpy as np

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Crop Recommendation System",
    page_icon="🌾",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
h1, h2, h3 {
    color: white;
    text-align: center;
}
.stButton > button {
    background-color: #2ecc71;
    color: black;
    font-size: 18px;
    padding: 12px;
    border-radius: 12px;
    width: 100%;
}
.result-box {
    background-color: #1abc9c;
    padding: 20px;
    border-radius: 12px;
    color: black;
    font-size: 20px;
    margin-top: 20px;
}
.gen-box {
    background-color: #34495e;
    padding: 18px;
    border-radius: 12px;
    color: white;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
model = joblib.load("model/crop_model.pkl")

# ---------------- GENERATIVE AI FUNCTION ----------------
def generate_crop_advice(crop, temp, humidity, rainfall, ph):
    advice = f"""
🌱 **Why {crop.upper()} is Recommended?**

Based on the provided soil and climate conditions, **{crop}** is the most suitable crop.

🌡 **Temperature**: {temp}°C — Ideal for healthy crop growth  
💧 **Humidity**: {humidity}% — Supports moisture-loving crops  
🌧 **Rainfall**: {rainfall} mm — Sufficient water availability  
🧪 **Soil pH**: {ph} — Suitable nutrient absorption  

📌 **AI Advisory Tips**
• Use balanced fertilizers  
• Maintain proper irrigation  
• Monitor pests regularly  
• Follow seasonal best practices  


"""
    return advice

# ---------------- TITLE ----------------
st.markdown("<h1>🌾 AI-Powered Crop Recommendation System</h1>", unsafe_allow_html=True)
st.markdown("<h3>Machine Learning + Generative AI</h3>", unsafe_allow_html=True)
st.markdown("---")

# ---------------- INPUT SECTION ----------------
st.subheader("🧪 Enter Soil & Climate Details")

col1, col2 = st.columns(2)

with col1:
    N = st.text_input("Nitrogen (N)")
    P = st.text_input("Phosphorus (P)")
    K = st.text_input("Potassium (K)")
    ph = st.text_input("Soil pH")

with col2:
    temp = st.text_input("Temperature (°C)")
    humidity = st.text_input("Humidity (%)")
    rainfall = st.text_input("Rainfall (mm)")

# ---------------- PREDICTION ----------------
if st.button("🌾 Predict & Generate AI Advice"):
    try:
        data = np.array([[float(N), float(P), float(K),
                          float(temp), float(humidity),
                          float(ph), float(rainfall)]])

        crop = model.predict(data)[0]

        st.markdown(
            f"<div class='result-box'>✅ Recommended Crop: <b>{crop.upper()}</b></div>",
            unsafe_allow_html=True
        )

        explanation = generate_crop_advice(
            crop, temp, humidity, rainfall, ph
        )

        st.markdown(
            f"<div class='gen-box'>{explanation}</div>",
            unsafe_allow_html=True
        )

    except:
        st.error("❌ Please enter valid numeric values")
