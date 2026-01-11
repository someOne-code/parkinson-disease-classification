from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
import feature_extractor
import tempfile
import uuid
import subprocess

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
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded'}), 500

    temp_path = None
    wav_path = None
    try:
        # Check if file is part of request
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if file:
            # Save upload to temp file
            filename = str(uuid.uuid4())
            # Save as binary, ffmpeg will auto-detect format
            temp_path = os.path.join(tempfile.gettempdir(), filename + "_original")
            file.save(temp_path)

            # Convert to standard WAV using ffmpeg directly
            # This avoids python dependency issues (like audioop in pydub/python 3.13)
            wav_path = os.path.join(tempfile.gettempdir(), filename + ".wav")

            command = [
                'ffmpeg',
                '-y',               # Overwrite output file
                '-i', temp_path,    # Input file
                '-ac', '1',         # Mono channel
                '-ar', '44100',     # 44.1kHz sample rate
                wav_path            # Output file
            ]

            try:
                # Capture stderr to debug if fails
                result = subprocess.run(command, capture_output=True, text=True, check=True)
            except subprocess.CalledProcessError as e:
                print(f"FFmpeg error: {e.stderr}")
                return jsonify({'error': f'Audio conversion failed. Please ensure ffmpeg is installed. Details: {e.stderr}'}), 500
            except FileNotFoundError:
                 return jsonify({'error': 'FFmpeg not found. Please install FFmpeg and add it to your PATH.'}), 500

            # Extract features from the converted WAV
            try:
                features_dict = feature_extractor.extract_features(wav_path)
            except Exception as e:
                return jsonify({'error': f'Feature extraction failed: {str(e)}'}), 500

            # Create DataFrame
            input_data = pd.DataFrame([features_dict])

            # Verify/Fill missing features if any
            missing_features = [f for f in selected_features if f not in input_data.columns]
            if missing_features:
                return jsonify({'error': f'Missing features for model: {missing_features}'}), 400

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
                'risk_message': f'Risk of Parkinson’s detected with {probability:.0%} probability' if prediction == 1 else f'No immediate risk detected ({probability:.0%} probability)',
                'features': features_dict # Return extracted features for debugging/display
            }

            return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Cleanup
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
