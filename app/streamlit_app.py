
import streamlit as st

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header
st.title("🪐 Planetary Defense Analytics")

st.markdown("""
### AI-Powered Asteroid Analysis Platform

Explore asteroid characteristics using Machine Learning models
trained on NASA Small-Body Database data.
""")

st.divider()

# Dataset overview
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Asteroids", "958,524")

with col2:
    st.metric("PHA Records", "2,066")

with col3:
    st.metric("Diameter Records", "136,209")

st.divider()

# Prediction modules
st.subheader("Prediction Modules")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### ☄️ PHA Classification")
    st.write(
        "Identify whether an asteroid is classified as "
        "Potentially Hazardous (PHA)."
    )
    st.info("Model: Random Forest Classifier")

with col2:
    st.markdown("### 📏 Diameter Prediction")
    st.write(
        "Estimate asteroid diameter based on its "
        "physical and orbital characteristics."
    )
    st.info("Model: Random Forest Regressor")

st.divider()

# Model information
st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("PHA Test F1 Score", "0.6462")
    st.metric("PHA Test PR-AUC", "0.6881")

with col2:
    st.metric("Diameter Test R² Score", "0.9414")
    st.metric("Diameter Test MAE", "0.4351 km")

st.divider()

st.markdown("""
### How to use this application

1. Select **PHA Classification** from the sidebar to classify an asteroid.
2. Select **Diameter Prediction** to estimate its diameter.
3. Enter the required asteroid characteristics and view the predictions.

---
""")

st.caption(
    "Planetary Defense Analytics | AI/ML Mini Project"
)
