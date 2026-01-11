from flask import Flask, render_template, request, jsonify
import os
import subprocess
import joblib
import pandas as pd
import numpy as np
from feature_extractor import extract_features
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model and artifacts
try:
    model = joblib.load('parkinson_model.pkl')
    scaler = joblib.load('scaler.pkl')
    selected_features = joblib.load('selected_features.pkl')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    # We'll allow the app to start but predictions will fail if model is missing
    model = None

def convert_to_wav(input_path, output_path):
    """
    Converts audio to WAV 44100Hz Mono using ffmpeg.
    """
    command = [
        'ffmpeg', '-y', '-i', input_path,
        '-ac', '1', '-ar', '44100',
        output_path
    ]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Save uploaded file temporarily
    filename = f"{uuid.uuid4()}_{file.filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Output path for converted wav
    wav_filename = f"{uuid.uuid4()}.wav"
    wav_filepath = os.path.join(app.config['UPLOAD_FOLDER'], wav_filename)

    try:
        # Convert audio
        if not convert_to_wav(filepath, wav_filepath):
             return jsonify({'error': 'Audio conversion failed.'}), 500

        # Extract features
        features = extract_features(wav_filepath)

        # Check if features were extracted successfully (not all zeros if we implemented fallback)
        # Actually our extractor returns 0s if pitch not found.
        # We can check 'MDVP:Fo(Hz)'
        if features['MDVP:Fo(Hz)'] == 0:
             return jsonify({'error': 'Could not extract features. Audio might be too short or silent.'}), 400

        # Create DataFrame ensuring order
        df = pd.DataFrame([features])
        # Reorder columns to match training
        df = df[selected_features]

        # Scale features
        X_scaled = scaler.transform(df)

        # Predict
        prediction = model.predict(X_scaled)[0]
        # prediction is 0 or 1
        result = "Parkinson's Detected" if prediction == 1 else "Healthy"

        return jsonify({'result': result, 'features': features})

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # Cleanup
        if os.path.exists(filepath):
            os.remove(filepath)
        if os.path.exists(wav_filepath):
            os.remove(wav_filepath)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
