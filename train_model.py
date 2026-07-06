import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split



def load_data(data_path):
    """Load the fraud dataset from a CSV file."""
    return pd.read_csv(data_path)


def preprocess_data(df):
    """Handle missing values and separate features from the target label."""
    # Fill missing values with the column mean for numeric columns
    df = df.copy()
    numeric_columns = df.select_dtypes(include=['number']).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())

    # The target column for fraud detection is assumed to be named 'Class'
    if 'Class' not in df.columns:
        raise ValueError("Expected a 'Class' column in the dataset for fraud labels.")

    X = df.drop(columns=['Class'])
    y = df['Class']
    return X, y


def train_model(X_train, y_train):
    """Train a Random Forest classifier on the training data."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model and print common classification metrics."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")


def save_model(model, output_path):
    """Save the trained model to disk using joblib."""
    joblib.dump(model, output_path)
    print("Model Saved Successfully")


def main():
    data_path = "dataset/fraud.csv"
    model_path = "fraud_model.pkl"

    print(f"Loading data from: {data_path}")
    df = pd.read_csv(data_path)
    X, y = preprocess_data(df)

    print("Splitting data into training and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Random Forest model...")
    model = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate_model(model, X_test, y_test)

    save_model(model, model_path)


if __name__ == '__main__':
    main()