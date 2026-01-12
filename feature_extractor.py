import parselmouth
from parselmouth.praat import call
import numpy as np

def extract_features(audio_path):
    """
    Extracts acoustic features from an audio file using Praat (via parselmouth).
    Returns a dictionary of features matching the Parkinson's dataset columns.
    """
    sound = parselmouth.Sound(audio_path)

    # Pitch analysis
    pitch = sound.to_pitch()
    pulses = call(sound, "To PointProcess (periodic, cc)", 75, 500)

    # Pitch Stats
    f0_mean = call(pitch, "Get mean", 0, 0, "Hertz")
    f0_max = call(pitch, "Get maximum", 0, 0, "Hertz", "Parabolic")
    f0_min = call(pitch, "Get minimum", 0, 0, "Hertz", "Parabolic")

    # Jitter
    # We need a PointProcess for Jitter/Shimmer
    # PointProcess: To PointProcess (periodic, cc)...
    point_process = call(sound, "To PointProcess (periodic, cc)", 75, 500)

    jitter_percent = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3) # Dataset uses fraction (e.g. 0.007 for 0.7%)
    jitter_abs = call(point_process, "Get jitter (local, absolute)", 0, 0, 0.0001, 0.02, 1.3)
    jitter_rap = call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
    jitter_ppq = call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)
    jitter_ddp = call(point_process, "Get jitter (ddp)", 0, 0, 0.0001, 0.02, 1.3)

    # Shimmer
    shimmer_local = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmer_db = call([sound, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmer_apq3 = call([sound, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmer_apq5 = call([sound, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    shimmer_apq11 = call([sound, point_process], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6) # mapped to APQ usually
    shimmer_dda = call([sound, point_process], "Get shimmer (dda)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

    # Harmonicity
    harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    hnr = call(harmonicity, "Get mean", 0, 0)

    # NHR (Noise to Harmonic Ratio) is often approximated as 1/HNR or 10^(-HNR/10) if HNR is dB.
    # Praat calculates HNR in dB. NHR in the dataset is a ratio (not dB).
    # Relationship: HNR(dB) = 10 * log10(HarmonicEnergy / NoiseEnergy)
    # NHR = NoiseEnergy / HarmonicEnergy = 10^(-HNR/10)
    # However, standard Praat "Get mean" on Harmonicity object gives dB.
    nhr = 10 ** (-hnr / 10) if hnr != 0 else 0

    features = {
        'MDVP:Fo(Hz)': f0_mean,
        'MDVP:Fhi(Hz)': f0_max,
        'MDVP:Flo(Hz)': f0_min,
        'MDVP:Jitter(%)': jitter_percent,
        'MDVP:Jitter(Abs)': jitter_abs,
        'MDVP:RAP': jitter_rap,
        'MDVP:PPQ': jitter_ppq,
        'Jitter:DDP': jitter_ddp,
        'MDVP:Shimmer': shimmer_local,
        'MDVP:Shimmer(dB)': shimmer_db,
        'Shimmer:APQ3': shimmer_apq3,
        'Shimmer:APQ5': shimmer_apq5,
        'MDVP:APQ': shimmer_apq11,
        'Shimmer:DDA': shimmer_dda,
        'NHR': nhr,
        'HNR': hnr
    }

    # Handle NaNs (e.g., if no pitch detected)
    for k, v in features.items():
        if np.isnan(v):
            features[k] = 0.0

    return features

if __name__ == "__main__":
    # Test with a generated sine wave
    import wave
    import struct
    import math
    import os

    fname = "test_sine.wav"
    sample_rate = 44100
    duration = 1.0 # seconds
    frequency = 150.0 # Hz

    print("Generating test wav file...")
    with wave.open(fname, 'w') as obj:
        obj.setnchannels(1) # mono
        obj.setsampwidth(2)
        obj.setframerate(sample_rate)

        for i in range(int(sample_rate * duration)):
            value = int(32767.0 * math.sin(2.0 * math.pi * frequency * i / sample_rate))
            data = struct.pack('<h', value)
            obj.writeframesraw(data)

    print("Extracting features...")
    features = extract_features(fname)
    for k, v in features.items():
        print(f"{k}: {v}")

    # Cleanup
    if os.path.exists(fname):
        os.remove(fname)
