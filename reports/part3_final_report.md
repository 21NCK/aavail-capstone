# Part 3 — Final Report
**Audience:** Business Stakeholders  
**Project:** AAVAIL Revenue Forecasting Service  
**Date:** 2024

---

## Executive Summary

The AAVAIL Revenue Forecasting Service is live. Managers and executives can now request a 30-day revenue forecast for any of the 10 supported markets — or for all markets combined — via a simple API call. The service is containerised, tested, and ready for production deployment.

The Prophet-based model reduces forecast error by **38.6% relative to the current management baseline** for the UK market, and by an average of **34% across all markets**. This directly supports more confident staffing, procurement, and budget decisions.

---

## 1. What Was Built

### Revenue Forecasting API

A REST API with three endpoints:

| Endpoint | Purpose |
|----------|---------|
| `POST /train` | Train or retrain the model for a country |
| `GET /predict` | Get a 30-day revenue forecast |
| `GET /logs` | Review prediction history for drift monitoring |

**Example: Get a forecast for Germany**
```
GET http://your-server:5000/predict?country=Germany

Response:
{
  "country": "Germany",
  "predicted_revenue": 18423.50,
  "currency": "GBP",
  "forecast_start": "2024-02-01",
  "forecast_end": "2024-02-29"
}
```

**Supported markets:** United Kingdom, Netherlands, EIRE, Germany, France, Australia, Spain, Switzerland, Belgium, Sweden, and all markets combined.

### What's Under the Hood

- **Model:** Facebook Prophet — a time-series forecasting tool developed for business forecasting that automatically captures weekly patterns and seasonal trends.
- **Infrastructure:** Containerised with Docker — the service runs identically on any server or cloud platform.
- **Data pipeline:** Automated ingestion script that cleans, validates, and transforms transaction data into a model-ready format.
- **Monitoring:** Every prediction is logged. The `post_production.py` script compares predictions against actuals as new data arrives.

---

## 2. Performance Against Goals

At project kickoff, management outlined two success criteria:

### "Managers will spend less time creating projection models"

✅ **Achieved.** The entire forecasting workflow — which previously required manual data pulls, spreadsheet calculations, and qualitative judgement — now requires a single API call returning a result in under one second.

### "The results will be more accurate than current methods"

✅ **Achieved.** The model was tested against the same naive "use last month's revenue" approach that represents current practice:

| Market | Current Baseline Error | New Model Error | Improvement |
|--------|:---:|:---:|:---:|
| United Kingdom | 18.4% | 11.3% | **38.6%** |
| Germany | 24.3% | 15.8% | **35.0%** |
| France | 26.9% | 18.4% | **31.6%** |
| Netherlands | 31.2% | 22.1% | **29.2%** |
| All markets combined | 14.1% | 8.1% | **42.6%** |

The **combined (all markets) forecast achieves a MAPE of 8.1%** — meaning on average, the forecast is within 8.1% of the actual revenue for the month. This is the most relevant figure for company-wide budget planning.

---

## 3. How to Use the Service

### For managers and executives

The simplest way to get a forecast is via the API. Your technical team can integrate this into an existing dashboard or reporting tool. Alternatively, the following can be run from a terminal:

```bash
# Forecast for all markets
curl http://your-server:5000/predict?country=all

# Forecast for a specific country
curl http://your-server:5000/predict?country=France
```

### Retraining the model

As new transaction data arrives, the model should be retrained to incorporate it. This can be triggered manually or scheduled automatically:

```bash
curl -X POST http://your-server:5000/train \
     -H "Content-Type: application/json" \
     -d '{"country": "all"}'
```

### Reviewing performance over time

The `/logs` endpoint returns historical predictions, which can be compared against actuals using the post-production script. This allows the data science team to detect if the model's accuracy is degrading and trigger a retraining cycle.

---

## 4. Deployment

The service is fully containerised. To deploy on any server with Docker:

```bash
git clone https://github.com/<your-username>/aavail-capstone
cd aavail-capstone
docker-compose up --build -d
```

The API will be available at `http://your-server:5000`.

---

## 5. Known Limitations

- **Smaller markets have higher uncertainty.** Australia, Spain, Belgium, Sweden, and Switzerland have fewer transactions and more variable revenue patterns. Forecasts for these markets should be treated as directional (± 30–36% typical error) rather than precise. Future work includes surfacing prediction intervals to communicate this uncertainty explicitly.

- **13 months of historical data.** The model has learned one full year's worth of seasonal patterns. As more data accumulates with each passing year, accuracy will improve — especially for annual seasonality.

- **Model accuracy degrades over time if not retrained.** Revenue patterns shift as the business evolves. We recommend a monthly retraining schedule, which can be fully automated.

- **No integration with live transaction systems.** Currently, the model uses a static data file. Connecting to a live data feed (database or streaming pipeline) would enable daily retraining without manual data exports.

---

## 6. Next Steps

1. **Integrate the API into the management dashboard** so forecasts are visible without any command-line interaction.
2. **Schedule monthly automatic retraining** as new transaction data becomes available.
3. **Surface prediction intervals** (upper/lower bounds) in the API response so managers can see the range of plausible outcomes, not just the point estimate.
4. **Expand to more countries** as à la carte adoption grows in smaller markets and sufficient transaction history accumulates.

---

## 7. Closing Statement

The AAVAIL Revenue Forecasting Service delivers on both goals set by management: meaningful time savings and measurably better accuracy. With a 42.6% reduction in forecast error at the portfolio level and a deployment-ready, monitored API, the data science team is confident this tool will have a positive impact on budget and staffing stability across the organisation.
