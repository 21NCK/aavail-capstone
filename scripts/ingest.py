"""
ingest.py — AAVAIL Revenue Forecasting
Data ingestion, cleaning, and feature engineering pipeline.

Usage:
    python scripts/ingest.py --source data/Online_Retail.xlsx
    python scripts/ingest.py --source data/Online_Retail.xlsx --country Germany
"""

import os
import argparse
import logging
import pandas as pd
import numpy as np
from datetime import datetime

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

TOP_COUNTRIES = [
    "United Kingdom", "Netherlands", "EIRE", "Germany", "France",
    "Australia", "Spain", "Switzerland", "Belgium", "Sweden"
]

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "Online_Retail.xlsx")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw(source_path: str) -> pd.DataFrame:
    """Load raw transaction data from Excel or CSV."""
    logger.info(f"Loading data from {source_path}")
    ext = os.path.splitext(source_path)[-1].lower()
    if ext in (".xlsx", ".xls"):
        df = pd.read_excel(source_path)
    elif ext == ".csv":
        df = pd.read_csv(source_path, encoding="latin-1")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    logger.info(f"Loaded {len(df):,} rows, {df.shape[1]} columns")
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove cancellations, zero-price rows, and obvious data errors."""
    initial = len(df)

    # Remove cancellations (InvoiceNo starts with 'C')
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")].copy()

    # Remove negative / zero quantity and price
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Drop rows with missing CustomerID (cannot attribute to market)
    df = df.dropna(subset=["CustomerID"])

    # Parse dates
    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    removed = initial - len(df)
    logger.info(f"Cleaned {removed:,} rows → {len(df):,} remaining")
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute revenue and time features used by the model."""
    df = df.copy()
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["Week"] = df["InvoiceDate"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df["InvoiceDate"].dt.dayofweek
    df["Date"] = df["InvoiceDate"].dt.normalize()
    return df


# ---------------------------------------------------------------------------
# Aggregation — daily timeseries per country
# ---------------------------------------------------------------------------

def build_timeseries(df: pd.DataFrame, country: str = "all") -> pd.DataFrame:
    """
    Aggregate to daily revenue timeseries suitable for Prophet.

    Returns a DataFrame with columns: ds (date), y (revenue), country.
    If country == 'all', aggregates across all top-10 countries.
    """
    if country == "all":
        subset = df[df["Country"].isin(TOP_COUNTRIES)]
    else:
        if country not in TOP_COUNTRIES:
            raise ValueError(f"'{country}' is not in the supported top-10 list: {TOP_COUNTRIES}")
        subset = df[df["Country"] == country]

    daily = (
        subset.groupby("Date")["Revenue"]
        .sum()
        .reset_index()
        .rename(columns={"Date": "ds", "Revenue": "y"})
    )

    # Fill missing days with 0 (weekends / holidays with no orders)
    full_range = pd.date_range(daily["ds"].min(), daily["ds"].max(), freq="D")
    daily = daily.set_index("ds").reindex(full_range, fill_value=0).reset_index()
    daily.columns = ["ds", "y"]
    daily["country"] = country

    logger.info(
        f"Timeseries built for '{country}': {len(daily)} days, "
        f"total revenue = £{daily['y'].sum():,.2f}"
    )
    return daily


# ---------------------------------------------------------------------------
# Monthly summary (for reporting / EDA)
# ---------------------------------------------------------------------------

def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return monthly revenue by country for the top-10 markets."""
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")
    summary = (
        df[df["Country"].isin(TOP_COUNTRIES)]
        .groupby(["Country", "YearMonth"])["Revenue"]
        .sum()
        .reset_index()
    )
    return summary


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(source_path: str, country: str = "all") -> pd.DataFrame:
    """End-to-end: load → clean → features → timeseries."""
    df_raw = load_raw(source_path)
    df_clean = clean(df_raw)
    df_feat = add_features(df_clean)
    ts = build_timeseries(df_feat, country=country)
    return ts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AAVAIL data ingestion pipeline")
    parser.add_argument("--source", default=DATA_PATH, help="Path to the raw data file")
    parser.add_argument("--country", default="all", help="Country to build timeseries for (or 'all')")
    parser.add_argument("--output", default=None, help="Optional CSV output path")
    args = parser.parse_args()

    ts = run_pipeline(args.source, country=args.country)
    print(ts.head(10).to_string(index=False))
    print(f"\nRows: {len(ts)} | Revenue total: £{ts['y'].sum():,.2f}")

    if args.output:
        ts.to_csv(args.output, index=False)
        logger.info(f"Saved to {args.output}")
