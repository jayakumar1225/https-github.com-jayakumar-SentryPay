import joblib
from pathlib import Path

import pandas as pd


def load_model():
    """Load the trained fraud detection model from disk."""
    model_path = Path(__file__).resolve().parent.parent / 'fraud_model.pkl'
    return joblib.load(model_path)


def predict_transaction(data):
    """Predict whether a single transaction is fraud or legitimate.

    Args:
        data: A single transaction represented as a dictionary, list, or pandas DataFrame row.

    Returns:
        str: 'Fraud' or 'Legitimate'.
    """
    model = load_model()

    # Convert input data into a shape the model can use.
    if isinstance(data, dict):
        data_df = pd.DataFrame([data])
    elif isinstance(data, list):
        data_df = pd.DataFrame([data])
    elif isinstance(data, pd.Series):
        data_df = pd.DataFrame([data])
    else:
        data_df = pd.DataFrame(data)

    prediction = model.predict(data_df)

    # The model returns 1 for fraud and 0 for legitimate.
    if prediction[0] == 1:
        return 'Fraud'
    return 'Legitimate'
