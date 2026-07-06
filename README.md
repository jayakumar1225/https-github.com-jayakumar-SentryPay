# SentryPay

SentryPay is a credit card fraud detection web application built with Python, Flask, and machine learning. It allows users to submit transaction data, predicts whether a transaction is fraudulent, and displays the result in a polished Bootstrap UI.

## Project Description

SentryPay demonstrates an end-to-end fraud detection pipeline that includes data loading, preprocessing, model training, model persistence, and a user-friendly web interface for transaction prediction.

## Features

- Web-based fraud detection dashboard
- Transaction input form for model prediction
- Random Forest classifier for fraud detection
- Bootstrap-based responsive UI
- Instant result page with fraud/legitimate status
- Model persistence using `joblib` (`fraud_model.pkl`)
- Clear error handling for invalid transaction input

## Folder Structure

```text
SentryPay/
├── app.py                  # Flask application and web routes
├── train_model.py          # Model training script
├── fraud_model.pkl         # Serialized trained model
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── dataset/
│   └── fraud.csv           # Fraud dataset used for training
├── model/
│   ├── predict.py          # Prediction helper module
│   └── preprocess.py       # Preprocessing utility placeholder
├── static/
│   └── style.css           # Custom stylesheet for the UI
├── templates/
│   ├── index.html          # Home page template
│   └── result.html         # Prediction result page template
├── utils/
│   └── helper.py           # Utility helpers
└── screenshots/            # App screenshots (optional)
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/SentryPay.git
   cd SentryPay
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # macOS/Linux
   venv\Scripts\activate   # Windows
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Train the model (if needed):
   ```bash
   python train_model.py
   ```

5. Run the web application:
   ```bash
   python app.py
   ```

6. Open the site in your browser:
   ```text
   http://127.0.0.1:5000
   ```

## Screenshots

- `screenshots/home-page.png` — transaction input form
- `screenshots/result-page.png` — prediction result page

> Add screenshot files to the `screenshots/` folder to display them here.

## Future Scope

- Add a file upload option for batch transaction prediction
- Improve preprocessing and feature engineering
- Add model versioning and comparison dashboards
- Implement authentication and transaction history storage
- Add API endpoints for mobile or third-party integration
- Integrate alerting for high-risk fraud cases

## Technologies

- Python
- Flask
- pandas
- scikit-learn
- joblib
- Bootstrap

## License

This project is released under the MIT License. Add a `LICENSE` file if you want to publish the license alongside the repository.
