"""
Page 7 — Sensor Network
Live buoy status dashboard with real-time simulation via streamlit-autorefresh.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.database    import load_buoy_status, simulate_new_readings
from src.visualization import REGION_COLORS

st.set_page_config(page_title="Sensor Network | Ocean Analytics", page_icon="🛰️", layout="wide")

df_full = st.session_state.get("df_full")
if df_full is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

st.markdown("## 🛰️ Sensor Network Monitor")
st.markdown(
    "Real-time buoy status dashboard. "
    "Enable **Live Mode** to simulate incoming sensor data every 5 seconds."
)

# ── Live mode toggle ──────────────────────────────────────────────────────────
col_live, col_interval, _ = st.columns([1, 1, 4])
with col_live:
    live_mode = st.toggle("🔴 Live Simulation", value=False, key="live_toggle")
with col_interval:
    refresh_sec = st.selectbox("Refresh", [5, 10, 30], index=0, key="live_interval",
                               format_func=lambda x: f"{x}s")

if live_mode:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=refresh_sec * 1000, key="live_refresh")
        st.markdown(
            '<span class="live-dot"></span><span class="live-label">LIVE — simulating sensor data</span>',
            unsafe_allow_html=True,
        )
    except ImportError:
        st.warning("Install `streamlit-autorefresh` for live mode: `pip install streamlit-autorefresh`")

# ── Load buoy status ──────────────────────────────────────────────────────────
try:
    buoys = load_buoy_status()
except Exception:
    buoys = pd.DataFrame()

if buoys.empty:
    st.error("Buoy status table not found. Run `python data/generate_data.py` first.")
    st.stop()

# Simulate new readings if live mode is on
if live_mode:
    new_readings = simulate_new_readings()
    if not new_readings.empty:
        if "live_buffer" not in st.session_state:
            st.session_state["live_buffer"] = []
        st.session_state["live_buffer"].append(new_readings)
        # Keep last 20 simulation rounds
        if len(st.session_state["live_buffer"]) > 20:
            st.session_state["live_buffer"] = st.session_state["live_buffer"][-20:]

st.divider()

# ── Fleet summary KPIs ────────────────────────────────────────────────────────
healthy = int((buoys["status"] == "healthy").sum())
warning = int((buoys["status"] == "warning").sum())
failure = int((buoys["status"] == "failure").sum())
total_b = len(buoys)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Buoys",     total_b)
k2.metric("🟢 Healthy",      healthy)
k3.metric("🟡 Warning",      warning)
k4.metric("🔴 Failure",      failure)

st.divider()

# ── Buoy Cards grid ───────────────────────────────────────────────────────────
st.markdown("#### 🌐 Individual Buoy Status")

STATUS_STYLES = {
    "healthy": ("#2dc653", "🟢", "Healthy"),
    "warning": ("#f77f00", "🟡", "Warning"),
    "failure": ("#ff4d6d", "🔴", "Failure"),
}

# Sort: failures first, then warnings, then healthy
status_order = {"failure": 0, "warning": 1, "healthy": 2}
buoys_sorted = buoys.copy()
buoys_sorted["_order"] = buoys_sorted["status"].map(status_order)
buoys_sorted = buoys_sorted.sort_values("_order").drop(columns="_order")

# Latest SST per buoy from main data
latest_sst = (
    df_full.sort_values("date")
    .groupby("buoy_id")["sst"]
    .last()
    .to_dict()
)

COLS_PER_ROW = 5
rows = [buoys_sorted.iloc[i:i+COLS_PER_ROW] for i in range(0, len(buoys_sorted), COLS_PER_ROW)]

for row_buoys in rows:
    cols = st.columns(COLS_PER_ROW)
    for j, (_, buoy) in enumerate(row_buoys.iterrows()):
        bid    = buoy["buoy_id"]
        status = buoy["status"]
        colour, icon, label = STATUS_STYLES.get(status, ("#6ba3be","⚪","Unknown"))
        battery = float(buoy["battery_level"])
        signal  = float(buoy["signal_strength"])
        last_sst = latest_sst.get(bid, 0)

        # Battery bar colour
        bat_col = "#2dc653" if battery > 60 else "#f77f00" if battery > 30 else "#ff4d6d"
        bat_pct = int(battery)

        # Simulate new SST if live
        if live_mode and st.session_state.get("live_buffer"):
            latest_buf = st.session_state["live_buffer"][-1]
            match = latest_buf[latest_buf["buoy_id"] == bid]
            if not match.empty:
                last_sst = float(match.iloc[0]["sst"])

        with cols[j]:
            st.markdown(f"""
            <div style='
              background: rgba(13,33,55,0.85);
              border: 1.5px solid {colour}55;
              border-top: 4px solid {colour};
              border-radius: 12px;
              padding: 14px 12px;
              margin-bottom: 8px;
              transition: transform 0.2s;
            '>
              <div style='display:flex; justify-content:space-between; align-items:center;'>
                <span style='font-weight:700; color:#c9e8f5; font-size:0.95rem;'>{bid}</span>
                <span style='font-size:1.1rem;'>{icon}</span>
              </div>
              <div style='font-size:0.72rem; color:#6ba3be; margin-top:2px;'>{buoy["region"]}</div>
              <div style='margin-top:10px; font-size:0.82rem; color:#c9e8f5; line-height:1.9;'>
                🌡️ SST: <b style='color:{colour};'>{last_sst:.2f} °C</b><br>
                📍 {float(buoy["latitude"]):.2f}°N, {float(buoy["longitude"]):.2f}°E<br>
                🚨 Anomalies: <b>{int(buoy["anomaly_count"])}</b>
              </div>
              <div style='margin-top:10px;'>
                <div style='font-size:0.7rem; color:#6ba3be; margin-bottom:3px;'>
                  🔋 Battery: {bat_pct}%
                </div>
                <div style='background:rgba(255,255,255,0.1); border-radius:4px; height:6px;'>
                  <div style='background:{bat_col}; width:{bat_pct}%; height:100%;
                              border-radius:4px; transition:width 0.5s;'></div>
                </div>
              </div>
              <div style='margin-top:8px;'>
                <div style='font-size:0.7rem; color:#6ba3be; margin-bottom:3px;'>
                  📡 Signal: {int(signal)}%
                </div>
                <div style='background:rgba(255,255,255,0.1); border-radius:4px; height:6px;'>
                  <div style='background:#00b4d8; width:{int(signal)}%; height:100%;
                              border-radius:4px;'></div>
                </div>
              </div>
              <div style='margin-top:10px; text-align:center;'>
                <span style='background:{colour}22; color:{colour};
                             border:1px solid {colour}55;
                             border-radius:20px; padding:2px 10px;
                             font-size:0.75rem; font-weight:600;'>{label}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

st.divider()

# ── Region fleet status ───────────────────────────────────────────────────────
st.markdown("#### 🌏 Fleet Status by Region")
region_status = (
    buoys.groupby(["region","status"])
    .size().reset_index(name="count")
)
fig_rs = px.bar(
    region_status, x="region", y="count", color="status",
    color_discrete_map={"healthy":"#2dc653","warning":"#f77f00","failure":"#ff4d6d"},
    title="Buoy Health Status by Region",
    barmode="stack",
    height=340,
)
fig_rs.update_layout(
    paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
    font=dict(color="#c9e8f5", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10,r=10,t=50,b=10),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
)
st.plotly_chart(fig_rs, use_container_width=True)

# ── Live readings buffer ──────────────────────────────────────────────────────
if live_mode and st.session_state.get("live_buffer"):
    st.markdown("#### 📡 Recent Simulated Readings")
    live_df = pd.concat(st.session_state["live_buffer"], ignore_index=True)
    live_df = live_df.sort_values("date", ascending=False).head(30)
    live_df["is_anomaly"] = live_df["is_anomaly"].map({0:"🟢 Normal",1:"🔴 Anomaly"})
    cols_show = ["date","buoy_id","region","sst","salinity","wave_height","current_speed","is_anomaly"]
    live_display = live_df[cols_show].copy()
    live_display.columns = ["Time","Buoy","Region","SST","Salinity","Wave","Current","Status"]
    st.dataframe(live_display, use_container_width=True, hide_index=True)

# ── Buoy history plot ─────────────────────────────────────────────────────────
st.divider()
st.markdown("#### 📈 Individual Buoy History")
selected_buoy = st.selectbox("Select Buoy", sorted(df_full["buoy_id"].unique()), key="buoy_hist")
buoy_hist = df_full[df_full["buoy_id"] == selected_buoy].sort_values("date")

bh_fig = px.line(
    buoy_hist, x="date", y=["sst","salinity"],
    title=f"SST & Salinity History — {selected_buoy}",
    labels={"value":"Value","variable":"Metric"},
    color_discrete_sequence=["#00b4d8","#f77f00"],
    height=360,
)
bh_fig.update_layout(
    paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
    font=dict(color="#c9e8f5", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10,r=10,t=50,b=10),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)", rangeslider_visible=True),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
)
st.plotly_chart(bh_fig, use_container_width=True)

# Mark anomalies on buoy history
anom_hist = buoy_hist[buoy_hist["is_anomaly"].astype(bool)]
if not anom_hist.empty:
    st.markdown(
        f"⚠️ **{len(anom_hist)} seeded anomalies** detected in {selected_buoy}'s history."
    )
    st.dataframe(
        anom_hist[["date","sst","salinity","wave_height","anomaly_type"]]
        .rename(columns={"date":"Date","sst":"SST","salinity":"Salinity",
                         "wave_height":"Wave","anomaly_type":"Type"})
        .head(20),
        use_container_width=True, hide_index=True,
    )
