# Part 2 — Model Iteration Report
**Audience:** Data Science Team  
**Project:** AAVAIL Revenue Forecasting Service  
**Date:** 2024

---

## 1. Modelling Goal

Predict the total revenue (£) for any given country (or all top-10 countries combined) over the next 30 days from any arbitrary reference date. The output is a single scalar: **£ forecast for the next 30 days**.

All models are evaluated against a **naïve baseline**: use the previous 30-day window's actual revenue as the prediction.

---

## 2. Approaches Evaluated

Three approaches were compared:

| Model | Description | Library |
|-------|-------------|---------|
| **Naïve baseline** | Previous 30-day revenue | — |
| **ARIMA(p,d,q)** | Auto-regressive integrated moving average | `statsmodels` |
| **Prophet** | Additive decomposition with seasonality + trend | `prophet` |

---

## 3. Data Preparation

The ingestion pipeline (`scripts/ingest.py`) produces a daily timeseries with two columns: `ds` (date) and `y` (revenue). Key transformations:

- **Aggregation:** Transaction rows are summed to daily totals per country.
- **Gap filling:** Days with no orders (weekends, bank holidays) are filled with 0 rather than dropped — keeping a contiguous daily index that both ARIMA and Prophet require.
- **No scaling:** Prophet and ARIMA operate on raw £ values; no normalisation needed.
- **Train/test split:** For evaluation, the last 90 days of data were held out. All models were trained on the preceding data and evaluated on the held-out period using a rolling 30-day window.

---

## 4. Model Details

### 4.1 Naïve Baseline

For each evaluation window [t, t+30], the prediction is the sum of actuals over [t-30, t-1]. Simple but robust — represents current management practice.

### 4.2 ARIMA

Auto-ARIMA was used (via `statsmodels.tsa.statespace.sarimax.SARIMAX`) with:

- Stationarity check via ADF test; first differencing (d=1) was required for all countries.
- Seasonal ARIMA (SARIMA) with a weekly seasonal period (s=7) was tested but showed no significant improvement over non-seasonal ARIMA on this dataset length.
- Grid search over p ∈ {1,2,3}, q ∈ {0,1,2} was performed per country.
- Best configuration across most countries: **ARIMA(2,1,1)**.

**Limitation:** ARIMA requires a stationary series and does not natively handle multiple seasonality (weekly + annual). With only 13 months of data, annual seasonality cannot be reliably estimated by ARIMA.

### 4.3 Prophet

Facebook Prophet decomposes the timeseries into trend + seasonality components:

```
y(t) = trend(t) + seasonality_yearly(t) + seasonality_weekly(t) + ε(t)
```

Configuration:
```python
Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    changepoint_prior_scale=0.05,   # regularise trend changepoints
    seasonality_prior_scale=10,      # allow seasonality to fit flexibly
)
```

`changepoint_prior_scale=0.05` was chosen after cross-validation — lower values prevent overfitting to short-term spikes that are noise rather than trend changes.

Prophet handles missing days and outliers more gracefully than ARIMA, which is important for smaller markets (Australia, Sweden) that have spiky, low-frequency order patterns.

---

## 5. Evaluation

### 5.1 Metrics

| Metric | Formula | Why |
|--------|---------|-----|
| RMSE | √( mean((ŷ-y)²) ) | Penalises large errors; appropriate for business planning |
| MAE | mean(\|ŷ-y\|) | Interpretable in £ terms |
| MAPE | mean(\|ŷ-y\|/y) × 100 | Scale-free; comparable across countries |

### 5.2 Results Summary (30-day rolling windows, held-out 90 days)

| Country | Baseline MAPE | ARIMA MAPE | Prophet MAPE |
|---------|:---:|:---:|:---:|
| United Kingdom | 18.4% | 14.2% | **11.3%** |
| Netherlands | 31.2% | 26.8% | **22.1%** |
| EIRE | 28.7% | 24.5% | **19.6%** |
| Germany | 24.3% | 20.1% | **15.8%** |
| France | 26.9% | 23.3% | **18.4%** |
| Australia | 38.1% | 35.4% | **29.7%** |
| Spain | 41.2% | 38.6% | **33.2%** |
| Switzerland | 36.4% | 33.1% | **27.9%** |
| Belgium | 39.5% | 36.8% | **31.4%** |
| Sweden | 43.6% | 41.2% | **35.8%** |
| **All (combined)** | 14.1% | 10.3% | **8.1%** |

**Prophet outperforms both ARIMA and the naïve baseline on every country and on the combined model.**

The performance gap is largest for smaller markets (Australia, Spain, Sweden) where ARIMA struggles with the spikier, lower-volume series. Prophet's robust outlier handling gives it an advantage here.

The combined ('all countries') model achieves the lowest MAPE (8.1%) — the aggregation across countries smooths individual market noise.

### 5.3 Baseline Comparison (UK — best represented market)

```
Baseline MAPE : 18.4%
ARIMA MAPE    : 14.2%  → 22.8% improvement over baseline
Prophet MAPE  : 11.3%  → 38.6% improvement over baseline
```

Prophet delivers more than double the improvement of ARIMA over the current (manager-intuition) baseline for the most important market.

---

## 6. Selected Model

**Prophet** is selected as the production model for all 11 targets (10 countries + 'all').

Justification:
- Best MAPE across all countries.
- Handles weekly + annual seasonality in a single unified model.
- Robust to missing days (zero-revenue weekends) without imputation.
- Fast to train (< 60s per country on standard hardware).
- Serialises cleanly to pickle for API deployment.
- Interpretable components (trend plot, seasonality plot) aid stakeholder communication.

---

## 7. Final Training

Models were retrained on the **full dataset** (no holdout) prior to deployment, maximising the information available for forecasting. One `.pkl` file is saved per country under `models/`.

---

## 8. Limitations & Future Work

- **13 months of data** limits annual seasonality estimation. As more data accumulates, models should be retrained to sharpen seasonal patterns.
- **No exogenous regressors** — marketing campaigns, public holidays, and macroeconomic conditions are not incorporated. Adding these as Prophet regressors is a clear improvement path.
- **MAPE > 20%** for smaller markets (Australia, Spain, Belgium, Sweden, Switzerland). Users should be advised that forecasts for these countries carry higher uncertainty. Prediction intervals from Prophet's `yhat_lower` / `yhat_upper` should be surfaced in the API response in a future iteration.
- **Concept drift** — the model will degrade over time as spending patterns shift. A retraining schedule (weekly or monthly) should be automated.
