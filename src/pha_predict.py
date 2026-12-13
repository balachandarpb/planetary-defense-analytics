
import pandas as pd

from src.model_loader import (
    load_pha_model,
    load_pha_threshold
)

PHA_FEATURES = [
    "H", "e", "a", "i", "n", "per_y",
    "om_sin", "om_cos",
    "w_sin", "w_cos",
    "ma_sin", "ma_cos"
]


def predict_pha(input_data):

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_features = [
        col for col in PHA_FEATURES
        if col not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing PHA features: {missing_features}"
        )

    # Select only the 12 required PHA features
    pha_input = input_data[PHA_FEATURES].copy()

    model = load_pha_model()
    threshold = load_pha_threshold()

    probabilities = model.predict_proba(pha_input)[:, 1]

    predictions = [
        "Y" if probability >= threshold else "N"
        for probability in probabilities
    ]

    return pd.DataFrame({
        "PHA Prediction": predictions,
        "PHA Probability": probabilities
    })
