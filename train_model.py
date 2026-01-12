import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import joblib
import os
import zipfile
import sys
import requests
import io

def load_data():
    zip_file_path = "parkinsons.zip"
    data_file_name = "parkinsons.data"

    # Define correct column names (24 columns total in CSV: name, 22 features, status)
    # The raw CSV has headers, but we want to ensure we map them correctly.
    # Raw headers: name, MDVP:Fo(Hz), MDVP:Fhi(Hz), MDVP:Flo(Hz), MDVP:Jitter(%), MDVP:Jitter(Abs), MDVP:RAP, MDVP:PPQ, Jitter:DDP, MDVP:Shimmer, MDVP:Shimmer(dB), Shimmer:APQ3, Shimmer:APQ5, MDVP:APQ, Shimmer:DDA, NHR, HNR, status, RPDE, DFA, spread1, spread2, D2, PPE

    # Try local file first
    if os.path.exists(zip_file_path):
        print(f"Loading from {zip_file_path}...")
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            zip_ref.extract(data_file_name)
        data = pd.read_csv(data_file_name)
    elif os.path.exists(data_file_name):
        print(f"Loading from {data_file_name}...")
        data = pd.read_csv(data_file_name)
    else:
        # Download from UCI directly to avoid ucimlrepo duplicate column issues
        print("Local data not found. Downloading from UCI Machine Learning Repository (Raw CSV)...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = pd.read_csv(io.StringIO(response.text))
            print("Data downloaded successfully.")
        except Exception as e:
            print(f"Failed to download data: {e}")
            return None, None

    # Print first row to verify values
    print("First row data sample:")
    print(data.iloc[0])

    # Drop name and status to get X, keep status as y
    X = data.drop(['name', 'status'], axis=1)
    y = data['status']

    return X, y

def train():
    X, y = load_data()

    if X is None or y is None:
        print("Error: Could not load data.")
        return

    # Fill missing values (if any)
    X = X.fillna(X.mean())

    # DROP FEATURES WE CANNOT EXTRACT FROM AUDIO
    # We remove nonlinear features that are hard to calculate with standard Praat
    features_to_drop = ['RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE']
    print(f"Dropping features unavailable in extraction: {features_to_drop}")
    X = X.drop([c for c in features_to_drop if c in X.columns], axis=1)

    print("Starting Feature Selection with Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X, y)

    feature_importances = pd.Series(rf.feature_importances_, index=X.columns)
    # Lower threshold slightly or just take top N, or keep > 0.01
    selected_features = feature_importances[feature_importances > 0.01].index.tolist()

    print(f"Selected {len(selected_features)} features: {selected_features}")
    X_selected = X[selected_features]

    print("Applying SMOTE...")
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_selected, y)

    print("Scaling data...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_resampled)

    print("Training SVM with GridSearchCV...")
    svm = SVC(random_state=42, probability=True)
    param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.01, 0.1], 'kernel': ['rbf', 'linear']}

    grid = GridSearchCV(svm, param_grid, cv=5)
    grid.fit(X_scaled, y_resampled)

    best_model = grid.best_estimator_
    print(f"Best Model Parameters: {grid.best_params_}")

    # Save artifacts
    print("Saving artifacts...")
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(best_model, 'parkinson_model.pkl')
    joblib.dump(selected_features, 'selected_features.pkl')
    print("Training complete. Artifacts saved.")

if __name__ == "__main__":
    train()
