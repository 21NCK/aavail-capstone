"""
test_logging.py — Unit tests for prediction logging.

Verifies that:
  - Log entries are written in valid JSONL format
  - Required fields are present
  - Logs are isolated to temp directories (never touch production logs/)
  - The /logs endpoint correctly reads and paginates entries

Run:
    pytest tests/test_logging.py -v
"""

import os
import sys
import json
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestLogWriter(unittest.TestCase):
    """Unit tests for _write_log helper."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def _write_entry(self, country, entry):
        import api.app as app_module
        log_path = os.path.join(self.tmp, f"predictions_{country.lower()}.jsonl")
        with patch("api.app._log_path", return_value=log_path):
            app_module._write_log(country, entry)
        return log_path

    def test_log_file_created(self):
        entry = {"country": "Germany", "predicted_revenue": 9999.0}
        path = self._write_entry("Germany", entry)
        self.assertTrue(os.path.exists(path))

    def test_log_entry_is_valid_json(self):
        entry = {"country": "Germany", "predicted_revenue": 9999.0, "timestamp": "2024-01-01T00:00:00"}
        path = self._write_entry("Germany", entry)
        with open(path) as f:
            line = f.readline().strip()
        parsed = json.loads(line)
        self.assertIsInstance(parsed, dict)

    def test_multiple_entries_appended(self):
        entries = [
            {"country": "France", "predicted_revenue": float(i * 100)}
            for i in range(5)
        ]
        log_path = os.path.join(self.tmp, "predictions_france.jsonl")
        import api.app as app_module
        for e in entries:
            with patch("api.app._log_path", return_value=log_path):
                app_module._write_log("France", e)

        with open(log_path) as f:
            lines = f.readlines()
        self.assertEqual(len(lines), 5)

    def test_required_fields_present(self):
        """Simulate a full predict cycle and check log fields."""
        import pandas as pd
        from unittest.mock import MagicMock

        mock_model = MagicMock()
        mock_forecast = pd.DataFrame({
            "ds":   pd.date_range("2024-01-01", periods=30),
            "yhat": [300.0] * 30,
        })
        mock_model.predict.return_value = mock_forecast

        log_path = os.path.join(self.tmp, "predictions_germany.jsonl")

        import api.app as app_module
        with patch("api.app._load_model", return_value=mock_model), \
             patch("api.app._log_path", return_value=log_path):
            app_module.predict_revenue("Germany", from_date="2024-01-01")

        with open(log_path) as f:
            entry = json.loads(f.readline().strip())

        required = ["country", "predicted_revenue", "currency", "forecast_start", "forecast_end", "timestamp"]
        for field in required:
            self.assertIn(field, entry, msg=f"Missing field: {field}")

    def test_log_never_written_to_production_dir(self):
        """Confirm all writes go to temp dir, not logs/ in project root."""
        production_log_dir = os.path.join(
            os.path.dirname(__file__), "..", "logs"
        )
        before = set(os.listdir(production_log_dir)) if os.path.exists(production_log_dir) else set()

        entry = {"country": "Spain", "predicted_revenue": 5000.0}
        self._write_entry("Spain", entry)  # writes to self.tmp, not logs/

        after = set(os.listdir(production_log_dir)) if os.path.exists(production_log_dir) else set()
        self.assertEqual(before, after, "Production log directory was modified during test")


class TestLogsEndpoint(unittest.TestCase):
    """Integration tests for the /logs API endpoint."""

    def setUp(self):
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

    def _write_fake_logs(self, country, n):
        path = os.path.join(self.tmp, f"predictions_{country.lower()}.jsonl")
        with open(path, "w") as f:
            for i in range(n):
                entry = {
                    "country": country,
                    "predicted_revenue": float(1000 * (i + 1)),
                    "currency": "GBP",
                    "forecast_start": "2024-01-01",
                    "forecast_end": "2024-01-31",
                    "timestamp": f"2024-01-{i+1:02d}T00:00:00",
                }
                f.write(json.dumps(entry) + "\n")
        return path

    def test_logs_returns_correct_count(self):
        self._write_fake_logs("Germany", 7)
        resp = self.client.get("/logs?country=Germany&n=5")
        data = json.loads(resp.data)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["count"], 5)

    def test_logs_returns_last_n(self):
        self._write_fake_logs("Germany", 10)
        resp = self.client.get("/logs?country=Germany&n=3")
        data = json.loads(resp.data)
        # Last 3 entries → revenues 8000, 9000, 10000
        revenues = [e["predicted_revenue"] for e in data["logs"]]
        self.assertEqual(revenues, [8000.0, 9000.0, 10000.0])

    def test_logs_empty_country(self):
        resp = self.client.get("/logs?country=Sweden")
        data = json.loads(resp.data)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(data["logs"], [])

    def test_logs_invalid_country(self):
        resp = self.client.get("/logs?country=Narnia")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
