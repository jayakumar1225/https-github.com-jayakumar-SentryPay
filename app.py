import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

# Create the Flask application object.
app = Flask(__name__)

# Load the trained fraud detection model from disk.
MODEL_PATH = Path(__file__).resolve().parent / 'fraud_model.pkl'
MODEL = joblib.load(MODEL_PATH)

# Define the column names used by the trained model.
FEATURE_COLUMNS = [
    'Time',
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9',
    'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17',
    'V18', 'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25',
    'V26', 'V27', 'V28',
    'Amount'
]


def make_transaction_dataframe(transaction_text):
    """Convert comma-separated text input into a DataFrame row."""
    values = [value.strip() for value in transaction_text.split(',') if value.strip() != '']

    if len(values) != len(FEATURE_COLUMNS):
        raise ValueError(
            f'Expected {len(FEATURE_COLUMNS)} values, but received {len(values)}.'
        )

    numeric_values = [float(value) for value in values]
    return pd.DataFrame([numeric_values], columns=FEATURE_COLUMNS)


@app.route('/', methods=['GET'])
def index():
    """Render the home page with the transaction input form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle form submission, make a prediction, and show the result page."""
    transaction_text = request.form.get('transaction_input', '')

    try:
        transaction_df = make_transaction_dataframe(transaction_text)
        prediction = MODEL.predict(transaction_df)[0]
        result = 'Fraud' if prediction == 1 else 'Legitimate'
        return render_template('result.html', result=result)
    except Exception as exc:
        error_message = str(exc)
        return render_template('index.html', error_message=error_message)


@app.route('/health')
def health():
    """A simple health check endpoint for uptime monitoring."""
    return {'status': 'ok'}


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
