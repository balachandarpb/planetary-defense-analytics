
import pandas as pd

from src.model_loader import load_diameter_model

# Features used during regression model training
DIAMETER_FEATURES = [
    "H", "albedo", "e", "a", "i", "n", "per_y",
    "om_sin", "om_cos",
    "w_sin", "w_cos",
    "ma_sin", "ma_cos"
]


def predict_diameter(input_data):
    """
    Predict asteroid diameter in kilometres.

    Parameters:
        input_data: DataFrame containing 13 regression features.

    Returns:
        DataFrame containing predicted diameter.
    """

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # Check required features
    missing_features = [
        col for col in DIAMETER_FEATURES
        if col not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing diameter features: {missing_features}"
        )

    # Maintain exact training feature order
    input_data = input_data[DIAMETER_FEATURES].copy()

    # Load trained regression model
    model = load_diameter_model()

    # Predict diameter
    predictions = model.predict(input_data)

    return pd.DataFrame({
        "Predicted Diameter (km)": predictions
    })
