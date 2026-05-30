# Ocean Data Analytics Dashboard

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit"/>
  <img src="https://img.shields.io/badge/Plotly-5.18+-3F4F75?style=for-the-badge&logo=plotly"/>
  <img src="https://img.shields.io/badge/SARIMA-statsmodels-009688?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Status-Production Ready-2dc653?style=for-the-badge"/>
</div>

---

A **professional-grade ocean monitoring and analytics dashboard** built for:

- 🎓 NIOT (National Institute of Ocean Technology) internship applications
- 🌊 INCOIS (Indian National Centre for Ocean Information Services) research portfolios  
- 📊 Data Analytics & Python Developer portfolios
- 🎓 Final year project showcases

---

## Features

| Module | Description |
|--------|-------------|
| **Synthetic Data Generator** | 5 years of realistic daily readings for 10 buoys across 3 Indian Ocean regions with seeded anomalies |
| **SQLite Backend** | Structured database with sensor readings and buoy status tables |
| **Ocean Health Index** | Composite score (0–100) with A–F grading using weighted SST/Salinity/Wave normality |
| **Dual Anomaly Detection** | Z-Score (|z| > 2σ per region) + Isolation Forest (multivariate) |
| **SARIMA Forecasting** | `SARIMAX(1,1,1)(1,1,1,12)` with Holt-Winters fallback, MAE & RMSE metrics |
| **Geospatial Heatmaps** | Density maps via OpenStreetMap (no API key required) |
| **Sensor Network Monitor** | Real-time buoy status with live simulation via auto-refresh |
| **PDF/CSV Reports** | Professional reportlab PDF + filtered CSV exports |

---

## Dashboard Pages

```
🌊 Home            — Global filters, quick KPIs, navigation guide
📊 Overview        — Ocean Health Index gauge, regional cards, anomaly donut
📈 Trend Analysis  — Monthly heatmaps, seasonal box plots, correlation matrix
🌍 Regional        — Grouped bars, time series, region×month heatmap
🚨 Anomalies       — Timeline, Z-score distribution, IF scatter, download table
🗺️ Geospatial      — SST/Salinity/Anomaly density maps + buoy network map
🔮 Forecasting     — SARIMA 12-month forecast with confidence intervals
🛰️ Sensor Network  — Live buoy cards (🟢🟡🔴), battery/signal bars, history
📄 Reports         — PDF report generator, CSV export, data quality summary
```

---

## Quickstart

### 1. Clone / open the project
```bash
cd "Ocean Data Analytics Dashboard"
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate synthetic ocean data
```bash
python data/generate_data.py
```
This creates `data/raw/ocean_data.csv` and `data/ocean_analytics.db` (≈ 18,250 rows × 10 buoys).

### 4. Launch the dashboard
```bash
streamlit run dashboard/app.py
```
Open → **http://localhost:8501**

---

## Project Structure

```
Ocean Data Analytics Dashboard/
│
├── data/
│   ├── generate_data.py        ← Synthetic dataset generator
│   ├── raw/ocean_data.csv      ← Generated CSV (created on first run)
│   └── ocean_analytics.db      ← SQLite database (created on first run)
│
├── src/
│   ├── database.py             ← SQLite interface + real-time simulation
│   ├── data_loader.py          ← Auto-generation trigger + load entry point
│   ├── preprocess.py           ← Cleaning, feature engineering, aggregations
│   ├── anomaly_detection.py    ← Z-Score + Isolation Forest
│   ├── ocean_health.py         ← Composite Ocean Health Index
│   ├── forecasting.py          ← SARIMA / Holt-Winters forecasting
│   ├── visualization.py        ← Shared Plotly figure factory (Ocean Dark theme)
│   └── report_generator.py     ← PDF (reportlab) + CSV export
│
├── dashboard/
│   ├── app.py                  ← Main Streamlit entry point + global CSS
│   └── pages/
│       ├── 1_📊_Overview.py
│       ├── 2_📈_Trend_Analysis.py
│       ├── 3_🌍_Regional_Comparison.py
│       ├── 4_🚨_Anomaly_Monitoring.py
│       ├── 5_🗺️_Geospatial_Heatmap.py
│       ├── 6_🔮_Forecasting.py
│       ├── 7_🛰️_Sensor_Network.py
│       └── 8_📄_Reports.py
│
├── outputs/
│   ├── charts/                 ← Auto-created
│   └── reports/                ← PDF reports saved here
│
├── requirements.txt
└── README.md
```

---

## Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| `date` | datetime | Observation date |
| `buoy_id` | string | Buoy identifier (BOB-01…IO-03) |
| `region` | string | Bay of Bengal / Arabian Sea / Indian Ocean |
| `latitude` | float | Latitude (decimal degrees) |
| `longitude` | float | Longitude (decimal degrees) |
| `sst` | float | Sea Surface Temperature (°C) |
| `salinity` | float | Salinity (PSU) |
| `wave_height` | float | Significant Wave Height (m) |
| `current_speed` | float | Ocean Current Speed (m/s) |
| `is_anomaly` | int | 0 = normal, 1 = seeded anomaly |
| `anomaly_type` | string | spike / drift / storm / sensor_failure / None |

---

## Anomaly Detection

### Z-Score (Statistical)
```
z = (x - μ) / σ    per region baseline
Flag if |z| > 2.0
```

### Isolation Forest (ML)
- Features: `[sst, salinity, wave_height, current_speed]`
- `n_estimators=200`, `contamination=0.05`
- Detects multivariate outliers invisible to univariate z-score

---

## Ocean Health Index

```python
health_index = (
    SST_normality   × 0.35 +
    Salinity_norm   × 0.30 +
    Wave_normality  × 0.20 +
    Current_norm    × 0.15
)
```

| Score | Grade | Status |
|-------|-------|--------|
| ≥ 90  | A | Excellent |
| ≥ 75  | B | Good |
| ≥ 60  | C | Fair |
| ≥ 40  | D | Poor |
| < 40  | F | Critical |

---

## Forecasting (SARIMA)

**Model:** `SARIMAX(1,1,1)(1,1,1,12)` on monthly-aggregated SST  
**Fallback:** Holt-Winters Exponential Smoothing  
**Horizons:** 3, 6, 12, 18, 24 months  
**Confidence:** 90% prediction interval

---

## Resume Description

> *Developed an Ocean Data Analytics Dashboard using Python, Pandas, Plotly and Streamlit to analyse sea surface temperature and salinity datasets from Indian Ocean regions (Bay of Bengal, Arabian Sea, Indian Ocean). Implemented a SQLite database backend, dual statistical anomaly detection (Z-Score analysis and Isolation Forest with 5% contamination threshold), SARIMA(1,1,1)(1,1,1,12) seasonal forecasting with MAE/RMSE evaluation, interactive geospatial density maps, composite Ocean Health Index scoring, real-time sensor network monitoring simulation, and automated PDF/CSV report generation. Built an 8-page Streamlit dashboard with Ocean Dark theme, applicable to oceanographic sensor monitoring and marine environmental analysis.*

---

## Data Sources (for real data integration)

| Source | URL |
|--------|-----|
| INCOIS Portal | https://incois.gov.in |
| Copernicus Marine | https://marine.copernicus.eu |
| NOAA Ocean Data | https://www.noaa.gov |
| ERDDAP (open API) | https://coastwatch.pfeg.noaa.gov/erddap |

To use real data: replace `data/raw/ocean_data.csv` with your downloaded CSV matching the schema above.

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation |
| `numpy` | Numerical computing |
| `plotly` | Interactive visualisations |
| `streamlit` | Dashboard framework |
| `scikit-learn` | Isolation Forest |
| `statsmodels` | SARIMA forecasting |
| `reportlab` | PDF generation |
| `streamlit-autorefresh` | Live sensor simulation |
| `scipy` | Statistical utilities |

---

<div align="center">
  Built for NIOT · INCOIS · Oceanographic Research Portfolios<br>
  <b>Python · Pandas · Streamlit · SARIMA · Plotly · SQLite</b>
</div>
