import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# Page Config
st.set_page_config(page_title="AI Sports Match Predictor", page_icon="🏏", layout="centered")

# Custom Title & UI
st.title("🏆 AI Sports Match Predictor")
st.write("Apni pasand ki teams aur match parameters select karke AI prediction check karein.")

st.markdown("---")

# User Inputs
st.subheader("⚙️ Match Details Enter Karein")

col1, col2 = st.columns(2)

with col1:
    team_a = st.text_input("Team A Ka Naam", "Pakistan")
    rating_a = st.slider(f"{team_a} Rating (Points)", 1000, 2000, 1750)
    form_a = st.slider(f"{team_a} Recent Form (Win %)", 0, 100, 70) / 100.0

with col2:
    team_b = st.text_input("Team B Ka Naam", "India")
    rating_b = st.slider(f"{team_b} Rating (Points)", 1000, 2000, 1800)
    form_b = st.slider(f"{team_b} Recent Form (Win %)", 0, 100, 75) / 100.0

st.markdown("---")
venue = st.selectbox("Venue / Advantage", [f"{team_a} Home Ground", f"{team_b} Home Ground", "Neutral Venue"])

# ML Model Training on the fly
# Demo Dataset for Logistic Regression
X_train = np.array([
    [1800, 1600, 1, 0.8],
    [1650, 1700, 0, 0.4],
    [1720, 1680, 1, 0.6],
    [1500, 1580, 0, 0.2],
    [1850, 1600, 1, 0.9],
    [1600, 1650, 0, 0.5]
])
y_train = np.array([1, 0, 1, 0, 1, 0])

model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction Logic
if st.button("🚀 Predict Match Result"):
    home_val = 1 if venue == f"{team_a} Home Ground" else (0 if venue == f"{team_b} Home Ground" else 0.5)
    
    # Feature Input Array
    input_data = np.array([[rating_a, rating_b, home_val, form_a]])
    
    # Predict Probability
    probabilities = model.predict_proba(input_data)[0]
    prob_a = round(probabilities[1] * 100, 1) if len(probabilities) > 1 else 50.0
    prob_b = round(100 - prob_a, 1)

    st.markdown("### 📊 Prediction Results")
    
    col_res1, col_res2 = st.columns(2)
    with col_res1:
        st.metric(label=f"{team_a} Win Chance", value=f"{prob_a}%")
    with col_res2:
        st.metric(label=f"{team_b} Win Chance", value=f"{prob_b}%")

    st.progress(int(prob_a))

    if prob_a > prob_b:
        st.success(f"🎯 **Predicted Winner:** {team_a}")
    elif prob_b > prob_a:
        st.success(f"🎯 **Predicted Winner:** {team_b}")
    else:
        st.info("🎯 **Match Result:** 50-50 Equal Chance")