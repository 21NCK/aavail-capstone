"""
app.py — AAVAIL Revenue Forecasting API
Endpoints: POST /train  |  GET /predict  |  GET /logs

Run:
    python api/app.py
    # or via gunicorn:
    gunicorn -w 2 -b 0.0.0.0:5000 api.app:app
"""

import os
import sys
import json
import logging
import pickle
from datetime import datetime, timedelta

import pandas as pd
import numpy as np
from flask import Flask, request, jsonify

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.ingest import run_pipeline, TOP_COUNTRIES

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, "..", "models")
LOG_DIR     = os.path.join(BASE_DIR, "..", "logs")
DATA_PATH   = os.path.join(BASE_DIR, "..", "data", "Online_Retail.xlsx")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR,   exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

SUPPORTED_COUNTRIES = TOP_COUNTRIES + ["all"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _model_path(country: str) -> str:
    safe = country.replace(" ", "_").lower()
    return os.path.join(MODEL_DIR, f"prophet_{safe}.pkl")


def _log_path(country: str) -> str:
    safe = country.replace(" ", "_").lower()
    return os.path.join(LOG_DIR, f"predictions_{safe}.jsonl")


def _write_log(country: str, payload: dict):
    with open(_log_path(country), "a") as f:
        f.write(json.dumps(payload) + "\n")


def _load_model(country: str):
    path = _model_path(country)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_model(country: str, model):
    with open(_model_path(country), "wb") as f:
        pickle.dump(model, f)


# ---------------------------------------------------------------------------
# Training logic
# ---------------------------------------------------------------------------

def train_prophet(country: str):
    """Train a Prophet model for `country` and persist it."""
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("prophet is not installed. Run: pip install prophet")

    logger.info(f"Training Prophet model for: {country}")
    ts = run_pipeline(DATA_PATH, country=country)

    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
    )
    m.fit(ts[["ds", "y"]])
    _save_model(country, m)
    logger.info(f"Model saved → {_model_path(country)}")
    return m, ts


# ---------------------------------------------------------------------------
# Prediction logic
# ---------------------------------------------------------------------------

def predict_revenue(country: str, from_date: str = None) -> dict:
    """Return 30-day revenue forecast for `country` starting from `from_date`."""
    model = _load_model(country)
    if model is None:
        raise FileNotFoundError(
            f"No trained model found for '{country}'. Call POST /train first."
        )

    if from_date:
        start = pd.Timestamp(from_date)
    else:
        start = pd.Timestamp(datetime.utcnow().date())

    future = pd.DataFrame({"ds": pd.date_range(start, periods=30, freq="D")})
    forecast = model.predict(future)

    # Sum yhat over the 30 days; clip negatives to 0
    revenue_30d = float(max(forecast["yhat"].clip(lower=0).sum(), 0))

    result = {
        "country": country,
        "predicted_revenue": round(revenue_30d, 2),
        "currency": "GBP",
        "forecast_start": str(future["ds"].iloc[0].date()),
        "forecast_end":   str(future["ds"].iloc[-1].date()),
        "timestamp": datetime.utcnow().isoformat(),
    }
    _write_log(country, result)
    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return jsonify({
        "service": "AAVAIL Revenue Forecasting API",
        "version": "1.0.0",
        "endpoints": ["/train (POST)", "/predict (GET)", "/logs (GET)"],
        "countries": SUPPORTED_COUNTRIES,
    })


@app.route("/train", methods=["POST"])
def train():
    body    = request.get_json(silent=True) or {}
    country = body.get("country", "all").strip()

    if country not in SUPPORTED_COUNTRIES:
        return jsonify({"error": f"Unsupported country '{country}'", "supported": SUPPORTED_COUNTRIES}), 400

    # Optionally train all countries at once
    targets = SUPPORTED_COUNTRIES[:-1] if country == "all" else [country]
    results = []
    for c in targets:
        try:
            _, ts = train_prophet(c)
            results.append({"country": c, "status": "ok", "rows_trained": len(ts)})
        except Exception as e:
            logger.error(f"Training failed for {c}: {e}")
            results.append({"country": c, "status": "error", "message": str(e)})

    return jsonify({
        "status": "complete",
        "trained": datetime.utcnow().isoformat(),
        "results": results,
    })


@app.route("/predict", methods=["GET"])
def predict():
    country   = request.args.get("country", "all").strip()
    from_date = request.args.get("date", None)

    if country not in SUPPORTED_COUNTRIES:
        return jsonify({"error": f"Unsupported country '{country}'", "supported": SUPPORTED_COUNTRIES}), 400

    try:
        result = predict_revenue(country, from_date=from_date)
        return jsonify(result)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"error": str(e)}), 500


@app.route("/logs", methods=["GET"])
def logs():
    country = request.args.get("country", "all").strip()
    n       = int(request.args.get("n", 20))

    if country not in SUPPORTED_COUNTRIES:
        return jsonify({"error": f"Unsupported country '{country}'"}), 400

    path = _log_path(country)
    if not os.path.exists(path):
        return jsonify({"country": country, "logs": [], "count": 0})

    with open(path) as f:
        lines = f.readlines()

    entries = []
    for line in lines[-n:]:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            pass

    return jsonify({"country": country, "logs": entries, "count": len(entries)})


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
