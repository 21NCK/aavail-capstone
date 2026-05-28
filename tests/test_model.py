"""
test_model.py — Unit tests for the forecasting model logic.

Tests cover:
  - Data ingestion & cleaning
  - Feature engineering
  - Timeseries construction
  - Prophet model training on synthetic data
  - 30-day forecast output shape and values

Run:
    pytest tests/test_model.py -v
"""

import os
import sys
import unittest
import tempfile
import pickle
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.ingest import clean, add_features, build_timeseries, TOP_COUNTRIES


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_raw_df(n=200, country="Germany"):
    """Generate a minimal synthetic transaction DataFrame."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-12-01", periods=n, freq="3H")
    return pd.DataFrame({
        "InvoiceNo":   range(536000, 536000 + n),
        "StockCode":   ["TEST"] * n,
        "Description": ["Widget"] * n,
        "Quantity":    rng.integers(1, 20, size=n),
        "InvoiceDate": dates,
        "UnitPrice":   rng.uniform(0.5, 15.0, size=n),
        "CustomerID":  rng.integers(10000, 19999, size=n).astype(float),
        "Country":     [country] * n,
    })


def _make_ts(n_days=365, seed=0):
    """Synthetic daily timeseries for Prophet."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-12-01", periods=n_days, freq="D")
    y = 500 + 200 * np.sin(np.linspace(0, 4 * np.pi, n_days)) + rng.normal(0, 30, n_days)
    return pd.DataFrame({"ds": dates, "y": np.clip(y, 0, None), "country": "Germany"})


# ---------------------------------------------------------------------------
# Ingest tests
# ---------------------------------------------------------------------------

class TestClean(unittest.TestCase):

    def test_removes_cancellations(self):
        df = _make_raw_df()
        # Add some cancellation rows
        cancel = df.iloc[:5].copy()
        cancel["InvoiceNo"] = ["C" + str(i) for i in range(5)]
        df = pd.concat([df, cancel], ignore_index=True)
        cleaned = clean(df)
        self.assertTrue(all(~cleaned["InvoiceNo"].astype(str).str.startswith("C")))

    def test_removes_negative_quantity(self):
        df = _make_raw_df()
        df.loc[0, "Quantity"] = -5
        cleaned = clean(df)
        self.assertTrue((cleaned["Quantity"] > 0).all())

    def test_removes_zero_price(self):
        df = _make_raw_df()
        df.loc[1, "UnitPrice"] = 0.0
        cleaned = clean(df)
        self.assertTrue((cleaned["UnitPrice"] > 0).all())

    def test_removes_null_customer(self):
        df = _make_raw_df()
        df.loc[2:4, "CustomerID"] = np.nan
        cleaned = clean(df)
        self.assertEqual(cleaned["CustomerID"].isna().sum(), 0)

    def test_output_has_required_columns(self):
        df = _make_raw_df()
        cleaned = clean(df)
        for col in ["InvoiceNo", "Quantity", "UnitPrice", "InvoiceDate", "Country"]:
            self.assertIn(col, cleaned.columns)


class TestAddFeatures(unittest.TestCase):

    def test_revenue_column_created(self):
        df = add_features(clean(_make_raw_df()))
        self.assertIn("Revenue", df.columns)

    def test_revenue_equals_qty_times_price(self):
        df = add_features(clean(_make_raw_df()))
        expected = df["Quantity"] * df["UnitPrice"]
        pd.testing.assert_series_equal(df["Revenue"], expected, check_names=False)

    def test_date_features_present(self):
        df = add_features(clean(_make_raw_df()))
        for col in ["Year", "Month", "Week", "DayOfWeek", "Date"]:
            self.assertIn(col, df.columns)


class TestBuildTimeseries(unittest.TestCase):

    def setUp(self):
        raw = _make_raw_df(n=500, country="Germany")
        self.df = add_features(clean(raw))

    def test_returns_ds_y_country(self):
        ts = build_timeseries(self.df, country="Germany")
        self.assertIn("ds", ts.columns)
        self.assertIn("y",  ts.columns)
        self.assertIn("country", ts.columns)

    def test_no_missing_dates(self):
        ts = build_timeseries(self.df, country="Germany")
        expected_days = (ts["ds"].max() - ts["ds"].min()).days + 1
        self.assertEqual(len(ts), expected_days)

    def test_all_revenue_non_negative(self):
        ts = build_timeseries(self.df, country="Germany")
        self.assertTrue((ts["y"] >= 0).all())

    def test_unsupported_country_raises(self):
        with self.assertRaises(ValueError):
            build_timeseries(self.df, country="Mars")

    def test_all_aggregates_top10(self):
        # Build multi-country df
        frames = [_make_raw_df(n=100, country=c) for c in TOP_COUNTRIES[:3]]
        df_multi = pd.concat(frames, ignore_index=True)
        df_multi = add_features(clean(df_multi))
        ts = build_timeseries(df_multi, country="all")
        self.assertGreater(ts["y"].sum(), 0)


# ---------------------------------------------------------------------------
# Prophet model tests (lightweight, synthetic data)
# ---------------------------------------------------------------------------

class TestProphetModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            from prophet import Prophet
            cls.Prophet = Prophet
            cls.skip = False
        except ImportError:
            cls.skip = True

    def _skip_if_no_prophet(self):
        if self.skip:
            self.skipTest("prophet not installed")

    def test_model_trains_without_error(self):
        self._skip_if_no_prophet()
        ts = _make_ts(n_days=365)
        m = self.Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
        m.fit(ts[["ds", "y"]])
        self.assertIsNotNone(m)

    def test_forecast_shape(self):
        self._skip_if_no_prophet()
        ts = _make_ts(n_days=365)
        m = self.Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
        m.fit(ts[["ds", "y"]])
        future = m.make_future_dataframe(periods=30)
        forecast = m.predict(future)
        # Should have at least 30 future rows
        future_rows = forecast[forecast["ds"] > ts["ds"].max()]
        self.assertEqual(len(future_rows), 30)

    def test_forecast_columns_present(self):
        self._skip_if_no_prophet()
        ts = _make_ts(n_days=365)
        m = self.Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
        m.fit(ts[["ds", "y"]])
        future = m.make_future_dataframe(periods=30)
        forecast = m.predict(future)
        for col in ["ds", "yhat", "yhat_lower", "yhat_upper"]:
            self.assertIn(col, forecast.columns)

    def test_30day_revenue_is_positive(self):
        self._skip_if_no_prophet()
        ts = _make_ts(n_days=365)
        m = self.Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
        m.fit(ts[["ds", "y"]])
        future = pd.DataFrame({"ds": pd.date_range("2012-01-01", periods=30, freq="D")})
        forecast = m.predict(future)
        total = float(forecast["yhat"].clip(lower=0).sum())
        self.assertGreater(total, 0)

    def test_model_serializable(self):
        self._skip_if_no_prophet()
        ts = _make_ts(n_days=200)
        m = self.Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
        m.fit(ts[["ds", "y"]])
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            pickle.dump(m, f)
            path = f.name
        with open(path, "rb") as f:
            loaded = pickle.load(f)
        future = pd.DataFrame({"ds": pd.date_range("2012-01-01", periods=5, freq="D")})
        forecast = loaded.predict(future)
        self.assertEqual(len(forecast), 5)
        os.unlink(path)


if __name__ == "__main__":
    unittest.main()
