
import pandas as pd

from src.pha_predict import predict_pha
from src.diameter_predict import predict_diameter


def predict_asteroid(input_data):

    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # PHA classification uses 12 features
    pha_results = predict_pha(input_data)

    # Diameter regression uses 13 features
    diameter_results = predict_diameter(input_data)

    # Combine both predictions
    results = pd.concat(
        [
            pha_results.reset_index(drop=True),
            diameter_results.reset_index(drop=True)
        ],
        axis=1
    )

    return results
