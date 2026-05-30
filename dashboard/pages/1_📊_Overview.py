"""
Page 1 — Overview
KPI cards, Ocean Health Index, quick summaries.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ocean_health    import overall_health, compute_ocean_health
from src.anomaly_detection import anomaly_summary, run_full_detection
from src.preprocess      import regional_aggregation
from src.visualization   import bar_chart, REGION_COLORS

st.set_page_config(page_title="Overview | Ocean Analytics", page_icon="📊", layout="wide")

# ── Pull global data ──────────────────────────────────────────────────────────
df = st.session_state.get("df_filtered")
if df is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

# ── Run detectors (cached per df hash) ───────────────────────────────────────
@st.cache_data(show_spinner="Running anomaly detection …")
def _detect(df_json: str) -> pd.DataFrame:
    import io
    _df = pd.read_json(io.StringIO(df_json), orient="records")
    _df["date"] = pd.to_datetime(_df["date"])
    return run_full_detection(_df)

df_det = _detect(df.to_json(orient="records", date_format="iso"))

# ── Compute summaries ─────────────────────────────────────────────────────────
health  = overall_health(df)
a_info  = anomaly_summary(df_det)
reg_agg = regional_aggregation(df)

# ══════════════════════════════════════════════════════════════════════════════
st.markdown("## 📊 Overview")
st.markdown("High-level KPIs and ocean health status across all active buoys.")

# ── Row 1: Core KPIs ──────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📍 Total Records",    f"{len(df):,}")
c2.metric("🌡️ Avg SST",         f"{df['sst'].mean():.2f} °C",
          delta=f"{df['sst'].mean() - 28.0:+.2f} vs baseline")
c3.metric("💧 Avg Salinity",     f"{df['salinity'].mean():.2f} PSU")
c4.metric("🌊 Avg Wave Height",  f"{df['wave_height'].mean():.2f} m")
c5.metric("🚨 Anomalies",        f"{a_info['combined_anomalies']:,}",
          delta=f"{a_info['anomaly_rate_pct']:.1f}% rate",
          delta_color="inverse")

st.divider()

# ── Row 2: Ocean Health Index ─────────────────────────────────────────────────
left, right = st.columns([1, 2])

with left:
    hi      = health["index"]
    grade   = health["grade"]
    label   = health["label"]
    colour  = (
        "#2dc653" if hi >= 75 else
        "#f77f00" if hi >= 50 else
        "#ff4d6d"
    )

    gauge = go.Figure(go.Indicator(
        mode  = "gauge+number+delta",
        value = hi,
        delta = {"reference": 85, "valueformat": ".1f"},
        title = {"text": "Ocean Health Index", "font": {"color": "#c9e8f5", "size": 14}},
        gauge = {
            "axis":     {"range": [0, 100], "tickwidth": 1, "tickcolor": "#c9e8f5"},
            "bar":      {"color": colour},
            "bgcolor":  "rgba(13,33,55,0.8)",
            "bordercolor": "rgba(0,180,216,0.25)",
            "steps": [
                {"range": [0,  40], "color": "rgba(255,77,109,0.18)"},
                {"range": [40, 70], "color": "rgba(247,127,0,0.18)"},
                {"range": [70,100], "color": "rgba(45,198,83,0.15)"},
            ],
            "threshold": {
                "line":  {"color": colour, "width": 3},
                "thickness": 0.85,
                "value": hi,
            },
        },
        number = {"suffix": "/100", "font": {"color": colour, "size": 32}},
    ))
    gauge.update_layout(
        height=280,
        paper_bgcolor="rgba(10,22,40,0)",
        font=dict(color="#c9e8f5", family="Inter"),
        margin=dict(l=30, r=30, t=60, b=10),
    )
    st.plotly_chart(gauge, use_container_width=True)
    st.markdown(
        f"<div style='text-align:center; font-size:1.1rem; font-weight:700; "
        f"color:{colour};'>Grade {grade} — {label}</div>",
        unsafe_allow_html=True,
    )

with right:
    health_df = compute_ocean_health(df)
    cols_plot  = ["sst_score","salinity_score","wave_score","current_score"]
    melt = health_df.melt(
        id_vars="region", value_vars=cols_plot,
        var_name="Component", value_name="Score",
    )
    label_map = {
        "sst_score":     "SST Normality",
        "salinity_score":"Salinity Normality",
        "wave_score":    "Wave Normality",
        "current_score": "Current Normality",
    }
    melt["Component"] = melt["Component"].map(label_map)

    fig_health = px.bar(
        melt, x="region", y="Score", color="Component",
        barmode="group",
        title="Health Score by Region & Component",
        color_discrete_sequence=["#00b4d8","#0077b6","#90e0ef","#f77f00"],
        height=300,
    )
    fig_health.update_layout(
        paper_bgcolor="rgba(10,22,40,0)",
        plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        yaxis=dict(range=[0,105], gridcolor="rgba(255,255,255,0.07)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
    )
    st.plotly_chart(fig_health, use_container_width=True)

st.divider()

# ── Row 3: Regional KPIs + Anomaly Breakdown ──────────────────────────────────
col_a, col_b = st.columns([1.4, 1])

with col_a:
    st.markdown("#### 🌏 Regional Summary")
    for _, row in reg_agg.iterrows():
        colour = REGION_COLORS.get(row["region"], "#00b4d8")
        anom_r = int(row["anomaly_count"])
        total  = int(row["total_records"])
        rate   = anom_r / total * 100
        st.markdown(f"""
        <div style='background:rgba(13,33,55,0.7); border:1px solid {colour}33;
                    border-left:4px solid {colour}; border-radius:10px;
                    padding:12px 16px; margin-bottom:10px;'>
          <div style='font-weight:700; color:{colour}; font-size:1rem;'>{row['region']}</div>
          <div style='display:flex; gap:18px; margin-top:6px; font-size:0.85rem; color:#c9e8f5;'>
            <span>🌡️ <b>{row['avg_sst']:.2f} °C</b></span>
            <span>💧 <b>{row['avg_salinity']:.2f} PSU</b></span>
            <span>🌊 <b>{row['avg_wave_height']:.2f} m</b></span>
            <span>⚡ <b>{row['avg_current_speed']:.2f} m/s</b></span>
            <span>🚨 <b>{anom_r:,}</b> ({rate:.1f}%)</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

with col_b:
    st.markdown("#### 🚨 Anomaly Breakdown")
    by_type = a_info.get("by_type", {})
    if by_type:
        fig_donut = px.pie(
            names=list(by_type.keys()),
            values=list(by_type.values()),
            hole=0.55,
            color_discrete_sequence=["#ff4d6d","#f77f00","#00b4d8","#2dc653","#90e0ef"],
            title="Anomaly Types",
            height=280,
        )
        fig_donut.update_layout(
            paper_bgcolor="rgba(10,22,40,0)",
            font=dict(color="#c9e8f5", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
            margin=dict(l=0, r=0, t=50, b=0),
        )
        fig_donut.update_traces(
            textposition="inside",
            textinfo="percent+label",
            marker=dict(line=dict(color="#050e1a", width=2)),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

# ── Recent data table ─────────────────────────────────────────────────────────
st.markdown("#### 🗂️ Latest Sensor Readings")
latest = df.sort_values("date", ascending=False).head(20)[
    ["date","buoy_id","region","sst","salinity","wave_height","current_speed","is_anomaly"]
].copy()
latest["date"]        = latest["date"].dt.strftime("%Y-%m-%d")
latest["is_anomaly"]  = latest["is_anomaly"].map({True:"🔴 Yes", False:"🟢 No", 1:"🔴 Yes", 0:"🟢 No"})
latest.columns        = ["Date","Buoy","Region","SST (°C)","Salinity (PSU)","Wave (m)","Current (m/s)","Anomaly"]
st.dataframe(latest, use_container_width=True, hide_index=True)
