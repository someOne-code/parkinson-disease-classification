from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load artifacts
MODEL_PATH = 'parkinson_model.pkl'
SCALER_PATH = 'scaler.pkl'
FEATURES_PATH = 'selected_features.pkl'

if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(FEATURES_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    selected_features = joblib.load(FEATURES_PATH)
else:
    print("Error: Artifacts not found. Please run train_model.py first.")
    model = None
    scaler = None
    selected_features = []

@app.route('/')
def home():
    return render_template('index.html', features=selected_features)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.json
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        # Create DataFrame from input
        # Input expected to be a dict of feature_name: value
        input_data = pd.DataFrame([data])

        # Verify all selected features are present
        missing_features = [f for f in selected_features if f not in input_data.columns]
        if missing_features:
            return jsonify({'error': f'Missing features: {missing_features}'}), 400

        # Select and order features
        input_data = input_data[selected_features]

        # Scale data
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        result = {
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_message': f'Risk of Parkinson’s detected with {probability:.0%} probability' if prediction == 1 else f'No immediate risk detected ({probability:.0%} probability)'
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
