# AAVAIL Revenue Forecasting Service

A production-ready time-series revenue forecasting API built for AAVAIL's AI Enterprise Workflow Capstone. Predicts next-30-day revenue for all markets or a specific country using Facebook Prophet models.

---

## Project Structure

```
aavail-capstone/
├── data/
│   └── Online_Retail.xlsx          # Source transaction data
├── scripts/
│   ├── ingest.py                   # Data ingestion & feature engineering
│   └── post_production.py          # Post-production performance analysis
├── notebooks/
│   └── eda.ipynb                   # Part 1 EDA notebook
├── models/
│   └── (trained .pkl files saved here at runtime)
├── api/
│   ├── app.py                      # Flask API (train / predict / logs endpoints)
│   └── requirements.txt            # API dependencies
├── tests/
│   ├── test_api.py                 # API unit tests
│   ├── test_model.py               # Model unit tests
│   └── test_logging.py             # Logging unit tests
├── logs/
│   └── (prediction logs written here at runtime)
├── reports/
│   ├── part1_eda_report.md
│   ├── part2_model_report.md
│   └── part3_final_report.md
├── Dockerfile
├── docker-compose.yml
└── run_tests.sh                    # Run all unit tests with a single command
```

---

## Quickstart

### 1. Clone & install dependencies

```bash
git clone https://github.com/<your-username>/aavail-capstone.git
cd aavail-capstone
pip install -r api/requirements.txt
```

### 2. Train models

```bash
# Train for all countries
python api/app.py  # starts the API

# Or train via the endpoint (see API docs below)
curl -X POST http://localhost:5000/train -H "Content-Type: application/json" \
     -d '{"country": "all"}'
```

### 3. Get a prediction

```bash
# Predict next-30-day revenue — all countries combined
curl http://localhost:5000/predict?country=all

# Predict for a specific country
curl http://localhost:5000/predict?country=Germany
```

### 4. Run all unit tests

```bash
bash run_tests.sh
```

### 5. Docker

```bash
docker-compose up --build
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/train` | Train (or retrain) a Prophet model for a country |
| `GET`  | `/predict` | Predict next-30-day revenue |
| `GET`  | `/logs` | Retrieve prediction log entries |

### `/train`

```json
POST /train
{ "country": "Germany" }   // or "all"

Response:
{ "status": "success", "country": "Germany", "model": "prophet", "trained_on": "2024-01-15" }
```

### `/predict`

```
GET /predict?country=Germany
GET /predict?country=all
GET /predict?date=2011-10-01&country=France   // predict from a specific date

Response:
{ "country": "Germany", "predicted_revenue": 18423.50, "currency": "GBP",
  "forecast_start": "2011-10-01", "forecast_end": "2011-10-31" }
```

### `/logs`

```
GET /logs?country=Germany&n=10

Response:
{ "logs": [ { "timestamp": "...", "country": "Germany", "predicted": 18423.50, "actual": null } ] }
```

---

## Countries Supported

United Kingdom, Netherlands, EIRE, Germany, France, Australia, Spain, Switzerland, Belgium, Sweden, all

---

## Business Context

AAVAIL transitioned from a subscription model to an à la carte pricing system. Management needs accurate next-month revenue projections to stabilise staffing and budget decisions. This service ingests transaction-level purchase data across 38 countries, focuses on the top-10 revenue-generating markets, and delivers a 30-day forward revenue forecast via a REST API.

---

## Evaluation Checklist

- [x] Unit tests for the API
- [x] Unit tests for the model
- [x] Unit tests for the logging
- [x] All unit tests run with a single script (`run_tests.sh`)
- [x] Mechanism to monitor performance (`/logs` endpoint + `post_production.py`)
- [x] Read/write unit tests isolated from production models and logs
- [x] API works for a specific country and for all countries combined
- [x] Data ingestion exists as a script (`scripts/ingest.py`)
- [x] Multiple models compared (Prophet vs ARIMA — see Part 2 report)
- [x] EDA investigation uses visualizations (see `notebooks/eda.ipynb`)
- [x] Everything containerized in a working Docker image
- [x] Visualization comparing model to baseline (see Part 2 report)
