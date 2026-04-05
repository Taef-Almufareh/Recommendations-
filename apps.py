import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎯 Hybrid Career Recommendation System")

# =========================
# Load saved models
# =========================
ann_model = tf.keras.models.load_model("career_hybrid_ann_model.keras")
preprocessor = joblib.load("career_preprocessor.pkl")
label_encoder = joblib.load("career_label_encoder.pkl")

# =========================
# User Input UI
# =========================
st.sidebar.header("Enter Student Information")

def user_input():
    data = {
        "programming": st.sidebar.slider("Programming", 0, 100, 80),
        "algorithms": st.sidebar.slider("Algorithms", 0, 100, 80),
        "databases": st.sidebar.slider("Databases", 0, 100, 70),
        "networks": st.sidebar.slider("Networks", 0, 100, 60),
        "software_engineering": st.sidebar.slider("Software Engineering", 0, 100, 85),
        "machine_learning": st.sidebar.slider("Machine Learning", 0, 100, 65),
        "security": st.sidebar.slider("Security", 0, 100, 60),
        "problem_solving": st.sidebar.slider("Problem Solving", 1.0, 5.0, 4.5),
        "programming_tools": st.sidebar.slider("Programming Tools", 1.0, 5.0, 4.5),
        "adaptability": st.sidebar.slider("Adaptability", 1.0, 5.0, 4.0),
        "teamwork": st.sidebar.slider("Teamwork", 1.0, 5.0, 4.0),
        "communication": st.sidebar.slider("Communication", 1.0, 5.0, 4.0),
        "leadership": st.sidebar.slider("Leadership", 1.0, 5.0, 3.5),
        "preferred_environment": st.sidebar.selectbox("Environment", ["private sector", "government"]),
        "preferred_role_area": st.sidebar.selectbox("Role", ["software", "data", "security"]),
        "work_style": st.sidebar.selectbox("Work Style", ["builder", "analyst"]),
        "gpa_equivalent": st.sidebar.slider("GPA", 0.0, 5.0, 4.0)
    }
    return pd.DataFrame([data])

input_df = user_input()

# =========================
# Preprocess
# =========================
encoded = preprocessor.transform(input_df)
encoded = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)

# =========================
# Prediction
# =========================
probs = ann_model.predict(encoded)[0]
pred_index = np.argmax(probs)
pred_label = label_encoder.inverse_transform([pred_index])[0]

# =========================
# Output
# =========================
st.subheader("🎓 Top Career Recommendation")
st.success(pred_label)

# Show probabilities
results = pd.DataFrame({
    "Career": label_encoder.classes_,
    "Probability": probs
}).sort_values(by="Probability", ascending=False)

st.subheader("📊 All Predictions")
st.dataframe(results)
