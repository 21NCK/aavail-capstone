"""
test_api.py — Unit tests for the AAVAIL forecasting API.
Isolated: uses a temporary model/log directory, never touches production files.

Run:
    pytest tests/test_api.py -v
"""

import os
import json
import pickle
import tempfile
import sys
import unittest
from unittest.mock import patch, MagicMock

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestAPIRoutes(unittest.TestCase):
    """Test Flask route behaviour with mocked model/IO."""

    def setUp(self):
        # Patch directories before importing app so paths resolve correctly
        self.tmp = tempfile.mkdtemp()
        self.model_dir_patch = patch("api.app.MODEL_DIR", self.tmp)
        self.log_dir_patch   = patch("api.app.LOG_DIR",   self.tmp)
        self.model_dir_patch.start()
        self.log_dir_patch.start()

        from api.app import app
        app.config["TESTING"] = True
        self.client = app.test_client()

    def tearDown(self):
        self.model_dir_patch.stop()
        self.log_dir_patch.stop()

    # ------------------------------------------------------------------
    def test_index(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertIn("service", data)
        self.assertIn("endpoints", data)

    # ------------------------------------------------------------------
    def test_predict_no_model_returns_404(self):
        resp = self.client.get("/predict?country=Germany")
        self.assertEqual(resp.status_code, 404)

    # ------------------------------------------------------------------
    def test_predict_unsupported_country_returns_400(self):
        resp = self.client.get("/predict?country=Mars")
        self.assertEqual(resp.status_code, 400)

    # ------------------------------------------------------------------
    def test_train_unsupported_country_returns_400(self):
        resp = self.client.post(
            "/train",
            data=json.dumps({"country": "Atlantis"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    # ------------------------------------------------------------------
    def test_logs_empty_when_no_predictions(self):
        resp = self.client.get("/logs?country=Germany")
        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["logs"], [])
        self.assertEqual(data["count"], 0)

    # ------------------------------------------------------------------
    def test_logs_returns_written_entries(self):
        """Write a fake log entry then verify /logs returns it."""
        import api.app as app_module
        entry = {
            "country": "France",
            "predicted_revenue": 12345.0,
            "currency": "GBP",
            "forecast_start": "2024-01-01",
            "forecast_end": "2024-01-31",
            "timestamp": "2024-01-01T00:00:00",
        }
        log_path = os.path.join(self.tmp, "predictions_france.jsonl")
        with open(log_path, "w") as f:
            f.write(json.dumps(entry) + "\n")

        # Patch log path to point to temp
        with patch("api.app._log_path", return_value=log_path):
            resp = self.client.get("/logs?country=France&n=5")

        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["count"], 1)
        self.assertAlmostEqual(data["logs"][0]["predicted_revenue"], 12345.0)

    # ------------------------------------------------------------------
    def test_predict_with_mock_model(self):
        """Patch _load_model to return a mock Prophet, verify predict response."""
        import pandas as pd

        mock_model = MagicMock()
        mock_forecast = pd.DataFrame({
            "ds":   pd.date_range("2024-01-01", periods=30),
            "yhat": [500.0] * 30,
        })
        mock_model.predict.return_value = mock_forecast

        with patch("api.app._load_model", return_value=mock_model), \
             patch("api.app._write_log"):
            resp = self.client.get("/predict?country=Germany&date=2024-01-01")

        self.assertEqual(resp.status_code, 200)
        data = json.loads(resp.data)
        self.assertEqual(data["country"], "Germany")
        self.assertAlmostEqual(data["predicted_revenue"], 15000.0)
        self.assertEqual(data["currency"], "GBP")


class TestAPIHelpers(unittest.TestCase):
    """Test internal helper functions."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_model_path_format(self):
        import api.app as app_module
        with patch("api.app.MODEL_DIR", self.tmp):
            path = app_module._model_path("United Kingdom")
        self.assertIn("united_kingdom", path)
        self.assertTrue(path.endswith(".pkl"))

    def test_log_path_format(self):
        import api.app as app_module
        with patch("api.app.LOG_DIR", self.tmp):
            path = app_module._log_path("United Kingdom")
        self.assertIn("united_kingdom", path)
        self.assertTrue(path.endswith(".jsonl"))

    def test_write_and_read_log(self):
        import api.app as app_module
        log_path = os.path.join(self.tmp, "predictions_test.jsonl")
        entry = {"country": "test", "predicted_revenue": 999.0}
        with patch("api.app._log_path", return_value=log_path):
            app_module._write_log("test", entry)
        with open(log_path) as f:
            saved = json.loads(f.read().strip())
        self.assertEqual(saved["predicted_revenue"], 999.0)


if __name__ == "__main__":
    unittest.main()
