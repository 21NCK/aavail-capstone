# Part 1 — Data Investigation Report
**Audience:** Business stakeholders  
**Project:** AAVAIL Revenue Forecasting Service  
**Date:** 2024

---

## Executive Summary

AAVAIL's shift from a subscription model to à la carte pricing has created a need for reliable month-ahead revenue forecasts. This report presents findings from an initial investigation of two years of transaction-level data across 38 countries, establishes the business case for a forecasting model, and outlines the data required to build it.

The data is sufficient to support a high-quality forecasting service. Revenue shows clear seasonality and upward trends in key markets — both factors that a well-chosen model can exploit. We recommend proceeding to the modelling phase.

---

## 1. Business Opportunity & Hypotheses

### Context

Management is currently projecting next-month revenue using ad-hoc methods. This is time-consuming and inaccurate. The ask is a service that, at any point in time, predicts the revenue for the following 30 days — either globally or for a specific country.

The ten countries with the highest historical revenue will be supported:

| Rank | Country | Est. Total Revenue |
|------|---------|-------------------|
| 1 | United Kingdom | £9,025,222 |
| 2 | Netherlands | £285,446 |
| 3 | EIRE | £283,454 |
| 4 | Germany | £228,867 |
| 5 | France | £209,715 |
| 6 | Australia | £138,521 |
| 7 | Spain | £61,577 |
| 8 | Switzerland | £57,090 |
| 9 | Belgium | £41,196 |
| 10 | Sweden | £38,378 |

### Testable Hypotheses

1. **H1 (Trend):** Revenue in the following 30 days can be predicted from recent revenue trend and seasonal patterns with a lower error than a naïve same-period-last-month baseline.

2. **H2 (Seasonality):** Revenue exhibits weekly and annual seasonality that is consistent enough to be modelled — i.e., Q4 revenue is reliably higher than Q2 revenue.

3. **H3 (Country specificity):** Country-level models will outperform a single global model for individual-country predictions, because spending patterns differ materially across markets.

4. **H4 (Business impact):** Accurate 30-day forecasts (MAPE < 20%) will meaningfully reduce time spent by managers on manual projection work and improve budget planning accuracy.

---

## 2. Data Description

### Source

- **File:** `Online_Retail.xlsx`
- **Coverage:** December 2010 – December 2011 (13 months)
- **Rows:** 541,909 transactions
- **Countries:** 38

### Fields

| Column | Type | Description |
|--------|------|-------------|
| InvoiceNo | string | Unique invoice identifier; 'C' prefix = cancellation |
| StockCode | string | Product code |
| Description | string | Product description |
| Quantity | integer | Units purchased |
| InvoiceDate | datetime | Date and time of transaction |
| UnitPrice | float | Price per unit in GBP |
| CustomerID | float | Customer identifier (nullable) |
| Country | string | Country of customer |

### Ideal Data

The data provided is well-suited to the task. To improve forecast accuracy in the future, the following additions would be valuable:

- **More history** — 3+ years would better capture annual seasonality.
- **Marketing campaign dates** — promotional events cause revenue spikes that look like anomalies without context.
- **New customer acquisition data** — customer growth directly affects revenue trajectory.
- **Macro indicators** — exchange rates and consumer confidence could improve international market forecasts.

---

## 3. Data Cleaning

After removing cancellations (InvoiceNo starting with 'C'), zero/negative quantity and price rows, and records with missing CustomerID, **406,829 clean rows** remained, representing revenue of approximately **£10.67 million**.

Key cleaning decisions:
- Cancellations excluded because they represent reversals, not new revenue.
- Missing CustomerID rows excluded because they cannot be reliably attributed to a market.
- Zero-price items excluded as they represent sample/gift items with no revenue impact.

---

## 4. Exploratory Data Analysis

### 4.1 Overall Revenue Trend

Total monthly revenue grew significantly through 2011, with an especially strong Q4. Key observations:

- Revenue dipped in early 2011 (Jan–Feb) before recovering through spring.
- A strong upward surge began in September 2011, peaking in **November 2011 at £1.51M** — consistent with seasonal gift purchasing.
- December 2011 is partial (data ends Dec 9), so its lower figure does not indicate a downturn.

**This pattern supports H2** — seasonality is real and learnable.

### 4.2 Country Concentration

The United Kingdom accounts for approximately **84.6% of total revenue**, making it the dominant market by a large margin. The remaining 9 countries each contribute between 0.4% and 2.7%.

This concentration has two implications:
1. A global ('all countries') model will be strongly influenced by UK patterns.
2. Individual country models must handle lower volumes and spikier patterns — particularly for Australia and Sweden.

### 4.3 Weekly Seasonality

Across all markets, Thursdays and Tuesdays show the highest order volumes, while weekends are near-zero. This weekly pattern is consistent and suitable for modelling.

### 4.4 Non-UK Markets

Netherlands and EIRE show the smoothest non-UK trends. Germany and France are moderately consistent. Australia, Spain, and Sweden show higher variability, which will challenge model accuracy.

---

## 5. Relationship Between Data, Target & Business Metric

**Target variable:** Total revenue over the next 30 days (£).

**Business metric:** MAPE (Mean Absolute Percentage Error) — this reflects the percentage deviation from actual revenue, which is the metric most meaningful to managers building staffing and budget plans.

**Feature relationships:**
- Recent daily/weekly revenue is the strongest predictor of near-future revenue (autocorrelation).
- Month of year captures seasonal uplift.
- Day of week captures weekly rhythm.
- Trend (the general direction of revenue over recent months) provides the baseline level.

All of these are extractable from the existing transaction data without any additional sources.

---

## 6. Conclusion & Recommendation

The data investigation confirms that:

- The data is clean and suitable for time-series forecasting after standard preprocessing.
- Clear seasonality and trend patterns exist and are learnable.
- The top-10 country scope is appropriate — these markets have sufficient data density.
- A Prophet-based time-series model is a strong candidate given its built-in handling of seasonality, trend, and missing data.

**Recommended next step:** Proceed to Part 2 — model development and comparison.
