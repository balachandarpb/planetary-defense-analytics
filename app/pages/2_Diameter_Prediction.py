
import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add project root to Python path
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.diameter_predict import predict_diameter

st.set_page_config(
    page_title="Diameter Prediction",
    page_icon="📏",
    layout="wide"
)

st.title("📏 Asteroid Diameter Prediction")

st.markdown("""
Estimate asteroid diameter in kilometres using our
trained Random Forest Regression model.
""")

st.divider()

st.subheader("Enter Asteroid Characteristics")

with st.form("diameter_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        H = st.number_input(
            "Absolute Magnitude (H)",
            value=18.5
        )

        albedo = st.number_input(
            "Albedo",
            min_value=0.0,
            max_value=1.0,
            value=0.15
        )

        e = st.number_input(
            "Eccentricity (e)",
            min_value=0.0,
            value=0.15
        )

        a = st.number_input(
            "Semi-major Axis (a) [AU]",
            min_value=0.001,
            value=1.8
        )

        i = st.number_input(
            "Inclination (i) [Degrees]",
            min_value=0.0,
            max_value=180.0,
            value=10.0
        )

        n = st.number_input(
            "Mean Motion (n)",
            min_value=0.0,
            value=0.5
        )

        per_y = st.number_input(
            "Orbital Period (Years)",
            min_value=0.0,
            value=2.4
        )

    with col2:
        om = st.number_input(
            "Longitude of Ascending Node (om) [Degrees]",
            min_value=0.0,
            max_value=360.0,
            value=80.0
        )

        w = st.number_input(
            "Argument of Perihelion (w) [Degrees]",
            min_value=0.0,
            max_value=360.0,
            value=150.0
        )

        ma = st.number_input(
            "Mean Anomaly (ma) [Degrees]",
            min_value=0.0,
            max_value=360.0,
            value=120.0
        )

    submitted = st.form_submit_button(
        "Predict Asteroid Diameter",
        use_container_width=True
    )

if submitted:

    # Convert angles to radians
    om_rad = np.deg2rad(om)
    w_rad = np.deg2rad(w)
    ma_rad = np.deg2rad(ma)

    # Prepare 13 model features
    input_data = pd.DataFrame([{
        "H": H,
        "albedo": albedo,
        "e": e,
        "a": a,
        "i": i,
        "n": n,
        "per_y": per_y,
        "om_sin": np.sin(om_rad),
        "om_cos": np.cos(om_rad),
        "w_sin": np.sin(w_rad),
        "w_cos": np.cos(w_rad),
        "ma_sin": np.sin(ma_rad),
        "ma_cos": np.cos(ma_rad)
    }])

    try:
        results = predict_diameter(input_data)

        predicted_diameter = results[
            "Predicted Diameter (km)"
        ].iloc[0]

        st.divider()
        st.subheader("Diameter Prediction Result")

        st.metric(
            "Estimated Asteroid Diameter",
            f"{predicted_diameter:.4f} km"
        )

        st.info(
            "Prediction generated using the trained "
            "Random Forest Regression model."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
