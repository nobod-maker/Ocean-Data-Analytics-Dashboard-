"""
Page 6 — Forecasting
SARIMA seasonal 12-month SST forecast per region.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np

from src.forecasting  import sarima_forecast, forecast_metrics
from src.visualization import forecast_chart, REGION_COLORS

st.set_page_config(page_title="Forecasting | Ocean Analytics", page_icon="🔮", layout="wide")

df = st.session_state.get("df_filtered")
df_full = st.session_state.get("df_full")
if df is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

# Always forecast on full region data, not filtered subset
fc_df_source = df_full if df_full is not None else df

st.markdown("## 🔮 SARIMA Seasonal Forecasting")
st.markdown(
    "**SARIMAX(1,1,1)(1,1,1,12)** model fitted on monthly-aggregated SST per region. "
    "Falls back to Holt-Winters Exponential Smoothing if needed. 90% confidence interval shown."
)

# ── Controls ──────────────────────────────────────────────────────────────────
regions = sorted(fc_df_source["region"].unique().tolist())

col_r, col_h, _ = st.columns([1, 1, 2])
with col_r:
    region = st.selectbox("Select Region", regions, key="fc_region")
with col_h:
    horizon = st.selectbox(
        "Forecast Horizon",
        options=[3, 6, 12, 18, 24],
        index=2,
        format_func=lambda x: f"{x} months",
        key="fc_horizon",
    )

# ── Fit & Forecast ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Fitting SARIMA model — this may take ~20 seconds …")
def _forecast(region: str, horizon: int, df_json: str) -> pd.DataFrame:
    import io
    _df = pd.read_json(io.StringIO(df_json), orient="records")
    _df["date"] = pd.to_datetime(_df["date"])
    return sarima_forecast(_df, region=region, horizon_months=horizon)

with st.spinner(f"Fitting SARIMA for **{region}** ({horizon}-month horizon) …"):
    fc = _forecast(
        region, horizon,
        fc_df_source[fc_df_source["region"] == region].to_json(
            orient="records", date_format="iso"
        ),
    )

metrics = forecast_metrics(fc)

# ── Metrics row ───────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Region",             region)
m2.metric("Horizon",            f"{horizon} months")
m3.metric("MAE (in-sample)",    f"{metrics['mae']:.4f} °C" if metrics["mae"] else "—")
m4.metric("RMSE (in-sample)",   f"{metrics['rmse']:.4f} °C" if metrics["rmse"] else "—")

st.divider()

# ── Main forecast chart ───────────────────────────────────────────────────────
fig = forecast_chart(fc, region, height=480)
st.plotly_chart(fig, use_container_width=True)

# ── Forecast table ────────────────────────────────────────────────────────────
st.markdown("#### 📋 Forecast Values")
fc_out = fc[fc["is_forecast"]].copy()
fc_out["date"] = pd.to_datetime(fc_out["date"]).dt.strftime("%Y-%m")
fc_out = fc_out[["date","forecast","lower_ci","upper_ci"]].round(3)
fc_out.columns = ["Month","Forecast SST (°C)","Lower CI (90%)","Upper CI (90%)"]
st.dataframe(fc_out, use_container_width=True, hide_index=True)

csv_fc = fc_out.to_csv(index=False).encode()
st.download_button(
    "⬇️ Download Forecast CSV",
    data=csv_fc,
    file_name=f"sst_forecast_{region.replace(' ','_')}_{horizon}m.csv",
    mime="text/csv",
)

st.divider()

# ── All Regions Comparison ────────────────────────────────────────────────────
st.markdown("#### 🌏 All-Region 12-Month Forecast Comparison")

import plotly.graph_objects as go

@st.cache_data(show_spinner="Computing all-region forecasts …")
def _all_region_fc(df_json: str) -> dict:
    import io
    _df = pd.read_json(io.StringIO(df_json), orient="records")
    _df["date"] = pd.to_datetime(_df["date"])
    result = {}
    for r in sorted(_df["region"].unique()):
        result[r] = sarima_forecast(_df[_df["region"]==r], region=r, horizon_months=12)
    return result

all_fc = _all_region_fc(
    fc_df_source.to_json(orient="records", date_format="iso")
)

fig_all = go.Figure()
for r, fdf in all_fc.items():
    fore = fdf[fdf["is_forecast"]]
    hist = fdf[~fdf["is_forecast"]].dropna(subset=["actual_sst"])
    colour = REGION_COLORS.get(r, "#00b4d8")

    fig_all.add_trace(go.Scatter(
        x=hist["date"], y=hist["actual_sst"],
        mode="lines", name=f"{r} (actual)",
        line=dict(color=colour, width=1.8),
        opacity=0.65,
    ))
    fig_all.add_trace(go.Scatter(
        x=fore["date"], y=fore["forecast"],
        mode="lines+markers", name=f"{r} (forecast)",
        line=dict(color=colour, width=2.5, dash="dash"),
        marker=dict(size=5),
    ))

fig_all.update_layout(
    title="SARIMA Forecasts — All Regions",
    xaxis_title="Date", yaxis_title="SST (°C)",
    height=440,
    paper_bgcolor="rgba(10,22,40,0)",
    plot_bgcolor="rgba(13,33,55,0.6)",
    font=dict(color="#c9e8f5", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
    margin=dict(l=10,r=10,t=50,b=10),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
)
st.plotly_chart(fig_all, use_container_width=True)

# Comparison table
st.markdown("#### Model Performance Summary")
perf_rows = []
for r, fdf in all_fc.items():
    m = forecast_metrics(fdf)
    perf_rows.append({
        "Region": r,
        "MAE (°C)":  f"{m['mae']:.4f}" if m["mae"] else "—",
        "RMSE (°C)": f"{m['rmse']:.4f}" if m["rmse"] else "—",
    })
st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)
