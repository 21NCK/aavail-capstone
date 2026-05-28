FROM python:3.11-slim

LABEL maintainer="AAVAIL Data Science Team"
LABEL description="Revenue Forecasting API — Prophet time-series model"

# System deps (Prophet requires gcc + build tools; also needs pystan)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install Python dependencies first (layer cache)
COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Copy project source
COPY scripts/ /app/scripts/
COPY api/     /app/api/
COPY tests/   /app/tests/
COPY data/    /app/data/

# Create runtime directories
RUN mkdir -p /app/models /app/logs

# Expose port
EXPOSE 5000

# Default: run the Flask API via gunicorn
CMD ["gunicorn", "--workers", "2", "--bind", "0.0.0.0:5000", "--timeout", "120", "api.app:app"]
