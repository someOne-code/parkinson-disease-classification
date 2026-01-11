import parselmouth
from parselmouth.praat import call
import numpy as np
import re

def extract_features(audio_path):
    """
    Extracts features from an audio file using Parselmouth (Praat).
    The features must match the columns used in training.
    """
    sound = parselmouth.Sound(audio_path)

    # Pitch analysis
    pitch = sound.to_pitch()
    f0_values = pitch.selected_array['frequency']
    f0_values = f0_values[f0_values != 0]  # Remove unvoiced frames

    if len(f0_values) == 0:
        # Fallback if no pitch detected
        return {k: 0 for k in [
            'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
            'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
            'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
            'NHR', 'HNR'
        ]}

    # PointProcess for Jitter/Shimmer
    # "To PointProcess (periodic, cc)" is standard for voice analysis
    point_process = call(sound, "To PointProcess (periodic, cc)", 75, 500)

    # Generate Voice Report
    # Parameters: start (0), end (0=all), min_pitch (75), max_pitch (500), max_period_factor (1.3), max_amp_factor (1.6), silence_threshold (0.03), voicing_threshold (0.45)
    report = call([sound, pitch, point_process], "Voice report", 0, 0, 75, 500, 1.3, 1.6, 0.03, 0.45)

    features = {}

    # Helper to parse report
    def get_value(report_str, key):
        try:
            # Escape key for regex
            key_esc = re.escape(key)
            # Regex to find "Key: value unit"
            # It looks for the key, optionally followed by whitespace, then a value.
            # The value might be in scientific notation (e.g. 1.23E-4)
            # And might be followed by units (Hz, %, seconds, dB)

            # Pattern: Key \s* : \s* ( [0-9.]+ (?: E [+-]? \d+ )? ) \s* ( [%a-zA-Z]* )
            pattern = rf"{key_esc}\s*:\s*([0-9.]+(?:E[+-]?\d+)?)\s*([%a-zA-Z]*)"
            match = re.search(pattern, report_str)

            if match:
                value_str = match.group(1)
                unit_str = match.group(2)

                value = float(value_str)

                if unit_str == "%":
                    # If unit is %, the report says e.g. 0.784%
                    # We want 0.00784
                    return value / 100.0

                return value
            else:
                return 0.0
        except Exception as e:
            # print(f"Error parsing {key}: {e}")
            return 0.0

    # Pitch
    features['MDVP:Fo(Hz)'] = get_value(report, "Mean pitch")
    features['MDVP:Fhi(Hz)'] = get_value(report, "Maximum pitch")
    features['MDVP:Flo(Hz)'] = get_value(report, "Minimum pitch")

    # Jitter
    features['MDVP:Jitter(%)'] = get_value(report, "Jitter (local)")
    features['MDVP:Jitter(Abs)'] = get_value(report, "Jitter (local, absolute)")
    features['MDVP:RAP'] = get_value(report, "Jitter (rap)")
    features['MDVP:PPQ'] = get_value(report, "Jitter (ppq5)")
    features['Jitter:DDP'] = get_value(report, "Jitter (ddp)")

    # Shimmer
    features['MDVP:Shimmer'] = get_value(report, "Shimmer (local)")
    features['MDVP:Shimmer(dB)'] = get_value(report, "Shimmer (local, dB)")
    features['Shimmer:APQ3'] = get_value(report, "Shimmer (apq3)")
    features['Shimmer:APQ5'] = get_value(report, "Shimmer (apq5)")
    features['MDVP:APQ'] = get_value(report, "Shimmer (apq11)")
    features['Shimmer:DDA'] = get_value(report, "Shimmer (dda)")

    # Harmonicity
    features['NHR'] = get_value(report, "Mean noise-to-harmonics ratio")
    features['HNR'] = get_value(report, "Mean harmonics-to-noise ratio")

    return features
