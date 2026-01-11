import unittest
import os
import joblib
import numpy as np
import feature_extractor
from train_model import train

class TestParkinsonsApp(unittest.TestCase):
    def setUp(self):
        # Ensure model exists
        if not os.path.exists("parkinson_model.pkl"):
            train()

    def test_model_artifacts_exist(self):
        self.assertTrue(os.path.exists("parkinson_model.pkl"))
        self.assertTrue(os.path.exists("scaler.pkl"))
        self.assertTrue(os.path.exists("selected_features.pkl"))

    def test_feature_consistency(self):
        features_list = joblib.load("selected_features.pkl")
        # Check if features to extract match the user request and what was saved
        expected_features = [
            'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)',
            'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP', 'MDVP:PPQ', 'Jitter:DDP',
            'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5', 'MDVP:APQ', 'Shimmer:DDA',
            'NHR', 'HNR'
        ]
        self.assertEqual(sorted(features_list), sorted(expected_features))

    def test_feature_extractor_dummy(self):
        # We can't easily test with a real audio file unless we generate one
        # But we can import the function
        self.assertTrue(hasattr(feature_extractor, 'extract_features'))

if __name__ == '__main__':
    unittest.main()
