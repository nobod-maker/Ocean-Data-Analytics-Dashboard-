"""
Ocean Data Analytics Dashboard — Main Entry Point
Run: streamlit run dashboard/app.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.preprocess  import preprocess

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title     = "Ocean Analytics Dashboard",
    page_icon      = "🌊",
    layout         = "wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS — Ocean Dark Theme ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  /* Root palette */
  :root {
    --bg-deep:    #050e1a;
    --bg-card:    #0d2137;
    --bg-glass:   rgba(13,33,55,0.72);
    --accent-1:   #00b4d8;
    --accent-2:   #0077b6;
    --accent-3:   #90e0ef;
    --text-main:  #e0f4ff;
    --text-muted: #6ba3be;
    --border:     rgba(0,180,216,0.18);
    --success:    #2dc653;
    --warning:    #f77f00;
    --danger:     #ff4d6d;
  }

  /* Background */
  .stApp { background: linear-gradient(135deg, #050e1a 0%, #0a1f35 60%, #061225 100%); }
  section[data-testid="stSidebar"] { background: rgba(5,14,26,0.96) !important; border-right: 1px solid var(--border); }

  /* Typography */
  html, body, [class*="css"], .stMarkdown, .stText {
    font-family: 'Inter', sans-serif !important;
    color: var(--text-main) !important;
  }

  /* Headings */
  h1 { font-size:2rem !important; font-weight:700 !important; color:var(--accent-1) !important;
       letter-spacing:-0.5px; }
  h2 { font-size:1.35rem !important; font-weight:600 !important; color:var(--accent-3) !important; }
  h3 { font-size:1.1rem !important; font-weight:500 !important; color:var(--text-main) !important; }

  /* Sidebar labels */
  .css-1d391kg, [data-testid="stSidebarNav"] { color: var(--text-main) !important; }
  label { color: var(--text-muted) !important; font-size:0.83rem !important; font-weight:500 !important; }

  /* Metric cards */
  [data-testid="stMetric"] {
    background    : var(--bg-card);
    border        : 1px solid var(--border);
    border-radius : 14px;
    padding       : 18px 20px;
    transition    : transform 0.2s, box-shadow 0.2s;
  }
  [data-testid="stMetric"]:hover {
    transform  : translateY(-3px);
    box-shadow : 0 8px 32px rgba(0,180,216,0.18);
  }
  [data-testid="stMetricLabel"]  { color:var(--text-muted) !important; font-size:0.78rem !important; text-transform:uppercase; letter-spacing:1px; }
  [data-testid="stMetricValue"]  { color:var(--accent-1) !important; font-size:1.9rem !important; font-weight:700 !important; }
  [data-testid="stMetricDelta"]  { color:var(--success) !important; }

  /* Selectbox / sliders */
  .stSelectbox > div > div,
  .stMultiSelect > div > div {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-main) !important;
  }

  /* Buttons */
  .stButton > button {
    background    : linear-gradient(135deg, var(--accent-2), var(--accent-1));
    color         : #fff !important;
    border        : none;
    border-radius : 8px;
    font-weight   : 600;
    padding       : 0.45rem 1.2rem;
    transition    : all 0.2s;
  }
  .stButton > button:hover {
    transform  : translateY(-2px);
    box-shadow : 0 6px 20px rgba(0,180,216,0.35);
  }

  /* Download buttons */
  .stDownloadButton > button {
    background    : linear-gradient(135deg, #023e8a, var(--accent-2));
    color         : #fff !important;
    border        : none;
    border-radius : 8px;
    font-weight   : 600;
  }

  /* Tables */
  .stDataFrame, [data-testid="stTable"] {
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    overflow: hidden;
  }

  /* Divider */
  hr { border-color: var(--border) !important; }

  /* Tabs */
  .stTabs [data-baseweb="tab"] { color:var(--text-muted) !important; }
  .stTabs [aria-selected="true"] { color:var(--accent-1) !important; border-bottom-color:var(--accent-1) !important; }

  /* Plotly chart containers */
  [data-testid="stPlotlyChart"] {
    background    : var(--bg-glass) !important;
    border        : 1px solid var(--border);
    border-radius : 14px;
    overflow      : hidden;
    backdrop-filter: blur(8px);
  }

  /* Scrollbar */
  ::-webkit-scrollbar       { width:6px; height:6px; }
  ::-webkit-scrollbar-track { background:var(--bg-deep); }
  ::-webkit-scrollbar-thumb { background:var(--accent-2); border-radius:3px; }

  /* Sidebar nav items */
  [data-testid="stSidebarNav"] a {
    border-radius: 8px !important;
    margin-bottom: 2px !important;
    transition: background 0.15s !important;
  }
  [data-testid="stSidebarNav"] a:hover { background: rgba(0,180,216,0.12) !important; }
  [data-testid="stSidebarNav"] a[aria-current="page"] {
    background: rgba(0,180,216,0.2) !important;
    border-left: 3px solid var(--accent-1) !important;
  }

  /* Info/warning/error boxes */
  .stAlert { border-radius:10px !important; }

  /* Success banner */
  .ocean-banner {
    background    : linear-gradient(90deg, rgba(0,119,182,0.35), rgba(0,180,216,0.15));
    border        : 1px solid var(--border);
    border-radius : 12px;
    padding       : 12px 20px;
    margin-bottom : 18px;
    display       : flex;
    align-items   : center;
    gap           : 10px;
  }

  /* Pulse animation for live indicator */
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
  .live-dot {
    display:inline-block; width:9px; height:9px;
    border-radius:50%; background:var(--success);
    animation: pulse 1.4s infinite;
    margin-right:6px;
  }
  .live-label { color:var(--success); font-weight:600; font-size:0.85rem; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:10px 0 20px 0;'>
      <div style='font-size:2.5rem;'>🌊</div>
      <div style='font-size:1.1rem; font-weight:700; color:#00b4d8; letter-spacing:0.5px;'>Ocean Analytics</div>
      <div style='font-size:0.72rem; color:#6ba3be; margin-top:2px;'>NIOT · INCOIS Portfolio</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Global filters
    st.markdown("### 🎛️ Global Filters")

    @st.cache_data(show_spinner=False)
    def _load():
        return preprocess(load_data())

    df_raw = _load()

    regions = ["All"] + sorted(df_raw["region"].unique().tolist())
    selected_region = st.selectbox("Region", regions, key="g_region")

    years = sorted(df_raw["year"].unique().tolist())
    selected_years = st.select_slider(
        "Year Range",
        options=years,
        value=(min(years), max(years)),
        key="g_years",
    )

    st.divider()
    st.markdown("""
    <div style='font-size:0.72rem; color:#6ba3be; text-align:center; line-height:1.6;'>
      Data: Synthetic Indian Ocean Dataset<br>
      Period: 2020–2024 | 10 Buoys<br>
      <span style='color:#00b4d8;'>Z-Score + Isolation Forest</span>
    </div>
    """, unsafe_allow_html=True)


# ── Apply global filter & cache in session_state ──────────────────────────────
mask = df_raw["year"].between(selected_years[0], selected_years[1])
if selected_region != "All":
    mask &= df_raw["region"] == selected_region

df_filtered = df_raw[mask].copy()

st.session_state["df_full"]     = df_raw
st.session_state["df_filtered"] = df_filtered
st.session_state["region_sel"]  = selected_region
st.session_state["year_range"]  = selected_years


# ── Home page ─────────────────────────────────────────────────────────────────
st.markdown("# 🌊 Ocean Data Analytics Dashboard")
st.markdown(
    "**A professional-grade monitoring system for Indian Ocean regions.** "
    "Navigate using the sidebar to explore trends, anomalies, forecasts, and more."
)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Records",   f"{len(df_filtered):,}")
with col2:
    st.metric("Avg SST",         f"{df_filtered['sst'].mean():.2f} °C")
with col3:
    st.metric("Active Buoys",    f"{df_filtered['buoy_id'].nunique()}")
with col4:
    st.metric("Data Period",     f"{selected_years[0]}–{selected_years[1]}")

st.markdown("""
---
### 📂 Dashboard Pages
| Page | Description |
|------|-------------|
| **📊 Overview** | KPIs, health score, quick stats |
| **📈 Trend Analysis** | Monthly/yearly/seasonal SST trends |
| **🌍 Regional Comparison** | Bay of Bengal · Arabian Sea · Indian Ocean |
| **🚨 Anomaly Monitoring** | Z-Score + Isolation Forest detection |
| **🗺️ Geospatial Heatmap** | Density maps of SST, salinity, anomalies |
| **🔮 Forecasting** | SARIMA seasonal 12-month SST forecast |
| **🛰️ Sensor Network** | Buoy status · live simulation |
| **📄 Reports** | PDF + CSV export |
""")
