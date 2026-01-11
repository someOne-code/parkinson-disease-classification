# Parkinson's Disease Detection Web App

This project is a Flask-based web application that detects Parkinson's disease from voice recordings. It uses a Random Forest classifier trained on biomedical voice measurements.

## 📌 Features
- **Live Recording:** Record your voice directly in the browser.
- **File Upload:** Upload existing `.wav` or `.mp3` files.
- **Real-time Analysis:** Extracts acoustic features (Jitter, Shimmer, Pitch, Harmonicity) using `parselmouth`.
- **Robustness:** Handles audio conversion and feature matching automatically.

## 🛠️ Prerequisites
- Python 3.8+
- **FFmpeg** (Required for audio conversion)
  - **Ubuntu/Debian:** `sudo apt-get install ffmpeg`
  - **macOS:** `brew install ffmpeg`
  - **Windows:** Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH.

## 🚀 Installation & Usage

1. **Install Python Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**
   Before running the app, you must train the model and generate the artifacts (`parkinson_model.pkl`, etc.).
   ```bash
   python train_model.py
   ```
   *This will automatically download the dataset if not present.*

3. **Run the Web Application**
   ```bash
   python app.py
   ```

4. **Access the App**
   Open your browser and go to:
   [http://localhost:5000](http://localhost:5000)

## 🧪 Testing
- **Healthy Test:** Try recording a steady vowel "aaaaa" with a stable pitch.
- **Parkinson's Risk:** The model looks for high variation (jitter/shimmer). Noisy recordings may trigger a "Detected" result.

## 📂 Project Structure
- `app.py`: The Flask backend.
- `feature_extractor.py`: logic to extract audio features.
- `train_model.py`: Script to train and save the model.
- `templates/index.html`: The frontend UI.
