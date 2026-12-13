
import os
import joblib

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model directory
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Model file paths
PHA_MODEL_PATH = os.path.join(
    MODEL_DIR, "pha_random_forest_baseline.pkl"
)

PHA_THRESHOLD_PATH = os.path.join(
    MODEL_DIR, "pha_classification_threshold.pkl"
)

DIAMETER_MODEL_PATH = os.path.join(
    MODEL_DIR, "diameter_random_forest_baseline.pkl"
)


def load_pha_model():
    """Load the trained PHA classification model."""
    return joblib.load(PHA_MODEL_PATH)


def load_pha_threshold():
    """Load the selected PHA classification threshold."""
    return joblib.load(PHA_THRESHOLD_PATH)


def load_diameter_model():
    """Load the trained diameter regression model."""
    return joblib.load(DIAMETER_MODEL_PATH)


def load_all_models():
    """Load all trained models and the PHA threshold."""

    pha_model = load_pha_model()
    pha_threshold = load_pha_threshold()
    diameter_model = load_diameter_model()

    return {
        "pha_model": pha_model,
        "pha_threshold": pha_threshold,
        "diameter_model": diameter_model
    }
