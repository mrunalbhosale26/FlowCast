import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from evaluate import evaluate_regression, compare_models
from dl_model import TrafficLSTM, predict, load_model
from dl_inference import predict_traffic_volume


class TestRegressionEvaluation(unittest.TestCase):

    def test_regression_metrics(self):
        actual = [100, 200, 300]
        predicted = [110, 190, 310]

        result = evaluate_regression(actual, predicted)

        self.assertAlmostEqual(result["MAE"], 10.0)
        self.assertAlmostEqual(result["RMSE"], 10.0)
        self.assertAlmostEqual(result["MAPE (%)"], 6.111111, places=4)
        self.assertIn("R2", result)

    def test_rejects_unequal_array_lengths(self):
        with self.assertRaises(ValueError):
            evaluate_regression([10, 20], [10])

    def test_rejects_empty_arrays(self):
        with self.assertRaises(ValueError):
            evaluate_regression([], [])

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            evaluate_regression([10, np.nan], [10, 20])

    def test_zero_actual_values_produce_nan_mape(self):
        result = evaluate_regression([0, 0], [5, 10])
        self.assertTrue(np.isnan(result["MAPE (%)"]))

    def test_compare_models(self):
        actual = [100, 200, 300]
        predictions = {
            "Model A": [100, 200, 300],
            "Model B": [110, 190, 310]
        }

        result = compare_models(actual, predictions)

        self.assertEqual(len(result), 2)
        self.assertIn("Model A", result.index)
        self.assertIn("Model B", result.index)
        self.assertLess(
            result.loc["Model A", "RMSE"],
            result.loc["Model B", "RMSE"]
        )


class TestLSTMModel(unittest.TestCase):

    def test_lstm_prediction_shape(self):
        model = TrafficLSTM(input_size=96, hidden_size=64)
        sample = np.random.rand(2, 8, 96).astype(np.float32)

        result = predict(model, sample)

        self.assertEqual(result.shape, (2,))
        self.assertTrue(np.isfinite(result).all())

    def test_lstm_save_and_load(self):
        model = TrafficLSTM(input_size=96, hidden_size=64)

        checkpoint = {
            "input_size": 96,
            "hidden_size": 64,
            "dropout": 0.2,
            "sequence_length": 8,
            "model_state_dict": model.state_dict()
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "test_model.pt"
            torch.save(checkpoint, model_path)

            loaded_model, loaded_checkpoint = load_model(model_path)

            self.assertIsInstance(loaded_model, TrafficLSTM)
            self.assertEqual(loaded_checkpoint["sequence_length"], 8)


class TestDLInferenceValidation(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.project_dir = Path(self.temp_dir.name)
        models_dir = self.project_dir / "models"
        models_dir.mkdir()

        preprocessing = {
            "scaler": None,
            "encoder": None,
            "numerical_features": ["traffic_volume"],
            "categorical_features": ["road_id"]
        }

        joblib.dump(
            preprocessing,
            models_dir / "m6_lstm_preprocessing.joblib"
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_history(self, rows=8):
        timestamps = pd.date_range(
            "2025-01-01 08:00:00",
            periods=rows,
            freq="30min",
            tz="Asia/Kolkata"
        )

        return pd.DataFrame({
            "timestamp": timestamps,
            "road_id": ["NL-001"] * rows,
            "traffic_volume": [100] * rows
        })

    def test_rejects_missing_columns(self):
        history = pd.DataFrame()

        with self.assertRaisesRegex(ValueError, "Missing columns"):
            predict_traffic_volume(history, self.project_dir)

    def test_rejects_wrong_number_of_observations(self):
        history = self.make_history(rows=7)

        with self.assertRaisesRegex(ValueError, "Exactly 8"):
            predict_traffic_volume(history, self.project_dir)

    def test_rejects_multiple_roads(self):
        history = self.make_history()
        history.loc[7, "road_id"] = "NL-002"

        with self.assertRaisesRegex(ValueError, "one road"):
            predict_traffic_volume(history, self.project_dir)

    def test_rejects_non_consecutive_observations(self):
        history = self.make_history()
        history.loc[4, "timestamp"] += pd.Timedelta(minutes=15)

        with self.assertRaisesRegex(ValueError, "30 minutes apart"):
            predict_traffic_volume(history, self.project_dir)


if __name__ == "__main__":
    unittest.main(verbosity=2)
