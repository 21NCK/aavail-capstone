"""
post_production.py — AAVAIL Post-Production Performance Analysis

Compares model predictions logged during operation against actual
realized revenue. Generates a performance report with RMSE, MAE,
MAPE, and a baseline comparison.

Usage:
    python scripts/post_production.py --country Germany
    python scripts/post_production.py --country all --output reports/post_prod.csv
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.ingest import run_pipeline, TOP_COUNTRIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
LOG_DIR  = os.path.join(BASE_DIR, "logs")
DATA_PATH = os.path.join(BASE_DIR, "data", "Online_Retail.xlsx")


# ---------------------------------------------------------------------------
# Load predictions log
# ---------------------------------------------------------------------------

def load_prediction_log(country: str) -> pd.DataFrame:
    safe = country.replace(" ", "_").lower()
    path = os.path.join(LOG_DIR, f"predictions_{safe}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No prediction log found at {path}")

    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    df = pd.DataFrame(rows)
    df["forecast_start"] = pd.to_datetime(df["forecast_start"])
    df["forecast_end"]   = pd.to_datetime(df["forecast_end"])
    logger.info(f"Loaded {len(df)} prediction log entries for '{country}'")
    return df


# ---------------------------------------------------------------------------
# Load actual revenue for the same windows
# ---------------------------------------------------------------------------

def load_actual_revenue(country: str) -> pd.DataFrame:
    """Build actual 30-day revenue from the source data."""
    ts = run_pipeline(DATA_PATH, country=country)
    ts["ds"] = pd.to_datetime(ts["ds"])
    ts = ts.set_index("ds").sort_index()
    return ts


def actual_for_window(ts: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    mask = (ts.index >= start) & (ts.index <= end)
    return float(ts.loc[mask, "y"].sum())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))

def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def naive_baseline(ts: pd.DataFrame, start: pd.Timestamp) -> float:
    """Naive baseline: use the previous 30-day window as the prediction."""
    prev_start = start - pd.Timedelta(days=30)
    prev_end   = start - pd.Timedelta(days=1)
    return actual_for_window(ts, prev_start, prev_end)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run_analysis(country: str, output_path: str = None):
    preds = load_prediction_log(country)
    ts    = load_actual_revenue(country)

    records = []
    for _, row in preds.iterrows():
        actual   = actual_for_window(ts, row["forecast_start"], row["forecast_end"])
        baseline = naive_baseline(ts, row["forecast_start"])
        records.append({
            "forecast_start":     row["forecast_start"],
            "forecast_end":       row["forecast_end"],
            "predicted_revenue":  row["predicted_revenue"],
            "actual_revenue":     actual,
            "baseline_revenue":   baseline,
            "error":              row["predicted_revenue"] - actual,
            "baseline_error":     baseline - actual,
        })

    df = pd.DataFrame(records)

    if df.empty:
        logger.warning("No overlapping prediction/actual windows found.")
        return

    y_true    = df["actual_revenue"].tolist()
    y_pred    = df["predicted_revenue"].tolist()
    y_base    = df["baseline_revenue"].tolist()

    metrics = {
        "Model RMSE":     rmse(y_true, y_pred),
        "Baseline RMSE":  rmse(y_true, y_base),
        "Model MAE":      mae(y_true, y_pred),
        "Baseline MAE":   mae(y_true, y_base),
        "Model MAPE (%)": mape(y_true, y_pred),
        "Baseline MAPE (%)": mape(y_true, y_base),
        "N windows":      len(df),
    }

    print(f"\n{'='*50}")
    print(f"  Post-Production Analysis — {country}")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:<25} {v:.2f}" if isinstance(v, float) else f"  {k:<25} {v}")
    print(f"{'='*50}\n")

    # -----------------------------------------------------------------------
    # Visualization: model vs actual vs baseline
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f"Post-Production Analysis — {country}", fontsize=14, fontweight="bold")

    ax = axes[0]
    ax.plot(df["forecast_start"], df["actual_revenue"],  "o-", label="Actual", color="#185FA5")
    ax.plot(df["forecast_start"], df["predicted_revenue"], "s--", label="Prophet forecast", color="#0F6E56")
    ax.plot(df["forecast_start"], df["baseline_revenue"],  "^:", label="Naive baseline", color="#993C1D", alpha=0.7)
    ax.set_title("30-day Revenue: Actual vs Forecast vs Baseline")
    ax.set_ylabel("Revenue (£)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.bar(df["forecast_start"] - pd.Timedelta(days=0.4), df["error"],          width=0.4, label="Prophet error", color="#185FA5", alpha=0.7)
    ax2.bar(df["forecast_start"] + pd.Timedelta(days=0.4), df["baseline_error"], width=0.4, label="Baseline error", color="#993C1D", alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("Prediction Error (predicted − actual)")
    ax2.set_ylabel("Error (£)")
    ax2.legend()
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    safe = country.replace(" ", "_").lower()
    fig_path = os.path.join(BASE_DIR, "reports", f"post_production_{safe}.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    logger.info(f"Plot saved → {fig_path}")
    plt.close()

    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Results saved → {output_path}")

    return df, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Post-production performance analysis")
    parser.add_argument("--country", default="all", help="Country to analyse (or 'all')")
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    run_analysis(args.country, output_path=args.output)
