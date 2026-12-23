
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained model
MODEL_PATH = BASE_DIR / "models" / "GSE25055_random_forest_pipeline.joblib"

model = joblib.load(MODEL_PATH)


def predict_response(input_data):
    """
    Predict pCR or RD from gene-expression data.

    input_data must contain the 12,548 gene features
    used during model training.
    """

    # Convert input into DataFrame if necessary
    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    # Check required gene features
    expected_features = model.feature_names_in_

    missing_features = [
        gene for gene in expected_features
        if gene not in input_data.columns
    ]

    extra_features = [
        gene for gene in input_data.columns
        if gene not in expected_features
    ]

    if missing_features:
        raise ValueError(
            f"Missing {len(missing_features)} required gene features."
        )

    # Keep features in the exact training order
    input_data = input_data.loc[:, expected_features]

    # Generate prediction
    predictions = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    # Map probabilities to class names
    class_probabilities = dict(
        zip(model.classes_, probabilities[0])
    )

    return {
        "predicted_class": str(predictions[0]),
        "class_probabilities": {
            str(label): float(probability)
            for label, probability in class_probabilities.items()
        }
    }
