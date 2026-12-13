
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

from src.pha_predict import predict_pha

st.set_page_config(
    page_title="PHA Classification",
    page_icon="☄️",
    layout="wide"
)

st.title("☄️ PHA Classification")

st.markdown("""
Predict whether an asteroid is classified as a
**Potentially Hazardous Asteroid (PHA)** using our
trained Random Forest classification model.
""")

st.divider()

st.subheader("Enter Asteroid Characteristics")

with st.form("pha_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        H = st.number_input(
            "Absolute Magnitude (H)",
            min_value=-10.0,
            max_value=40.0,
            value=18.5
        )

        e = st.number_input(
            "Eccentricity (e)",
            min_value=0.0,
            max_value=0.99,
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
        "Predict PHA Classification",
        use_container_width=True
    )

if submitted:

    # Convert angular features into sine and cosine
    om_rad = np.deg2rad(om)
    w_rad = np.deg2rad(w)
    ma_rad = np.deg2rad(ma)

    input_data = pd.DataFrame([{
        "H": H,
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
        results = predict_pha(input_data)

        prediction = results["PHA Prediction"].iloc[0]
        probability = results["PHA Probability"].iloc[0]

        st.divider()
        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == "Y":
                st.error("Potentially Hazardous Asteroid")
            else:
                st.success("Not Classified as PHA")

        with col2:
            st.metric(
                "PHA Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        st.caption(
            "Prediction generated using the trained "
            "Random Forest classification model."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
