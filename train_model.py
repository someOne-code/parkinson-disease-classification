import pandas as pd
import numpy as np
import os
import requests
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
DATA_FILE = "parkinsons.data"
MODEL_FILE = "parkinson_model.pkl"
SCALER_FILE = "scaler.pkl"
FEATURES_FILE = "selected_features.pkl"

def download_data():
    if not os.path.exists(DATA_FILE):
        print("Downloading dataset...")
        response = requests.get(DATA_URL)
        if response.status_code == 200:
            with open(DATA_FILE, "wb") as f:
                f.write(response.content)
            print("Download complete.")
        else:
            raise Exception("Failed to download dataset.")
    else:
        print("Dataset found locally.")

def train():
    download_data()

    # Load data
    df = pd.read_csv(DATA_FILE)

    # Columns to drop as per instructions
    cols_to_drop = ['name', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']
    existing_cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df = df.drop(columns=existing_cols_to_drop)

    # Separate features and target
    X = df.drop(columns=['status'])
    y = df['status']

    selected_features = X.columns.tolist()
    print("Selected features:", selected_features)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    # Tuned hyperparameters for robustness on healthy samples
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred))

    # Save artifacts
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(selected_features, FEATURES_FILE)
    print("Model and artifacts saved.")

if __name__ == "__main__":
    train()
