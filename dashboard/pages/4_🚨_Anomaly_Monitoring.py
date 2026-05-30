"""
Page 4 — Anomaly Monitoring
Z-Score + Isolation Forest detection, timeline, distribution plots.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.anomaly_detection import run_full_detection, anomaly_summary
from src.visualization     import REGION_COLORS

st.set_page_config(page_title="Anomaly Monitoring | Ocean Analytics", page_icon="🚨", layout="wide")

df = st.session_state.get("df_filtered")
if df is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

st.markdown("## 🚨 Anomaly Monitoring")
st.markdown(
    "Dual-layer anomaly detection: **Z-Score** (|z| > 2σ per region) "
    "and **Isolation Forest** (multivariate, 5% contamination)."
)

# ── Run detection ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Running dual anomaly detection …")
def _detect(json_str: str) -> pd.DataFrame:
    import io
    _df = pd.read_json(io.StringIO(json_str), orient="records")
    _df["date"] = pd.to_datetime(_df["date"])
    return run_full_detection(_df)

with st.spinner("Analysing …"):
    df_det = _detect(df.to_json(orient="records", date_format="iso"))

summary = anomaly_summary(df_det)

# ── KPI row ───────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Records",        f"{summary['total_records']:,}")
c2.metric("Z-Score Anomalies",    f"{summary['z_score_anomalies']:,}")
c3.metric("Isolation Forest",     f"{summary['if_anomalies']:,}")
c4.metric("Combined Unique",      f"{summary['combined_anomalies']:,}")
c5.metric("Anomaly Rate",         f"{summary['anomaly_rate_pct']:.2f}%",
          delta_color="inverse",
          delta=f"{summary['anomaly_rate_pct'] - 5:.1f}% vs 5% baseline")

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Timeline", "Z-Score Distribution", "Isolation Forest", "Anomaly Table"
])

# ─── Tab 1: Timeline ──────────────────────────────────────────────────────────
with tab1:
    region_sel = st.selectbox(
        "Region", ["All"] + sorted(df_det["region"].unique().tolist()), key="anom_region"
    )
    plot_df = df_det if region_sel == "All" else df_det[df_det["region"] == region_sel]
    plot_df = plot_df.sort_values("date")

    fig = go.Figure()
    for region, grp in plot_df.groupby("region"):
        normal = grp[~grp["detected_anomaly"]]
        fig.add_trace(go.Scatter(
            x=normal["date"], y=normal["sst"],
            mode="lines", name=f"{region} (Normal)",
            line=dict(color=REGION_COLORS.get(region,"#00b4d8"), width=1.4),
            opacity=0.65,
        ))

    anomalies = plot_df[plot_df["detected_anomaly"]]
    anom_color_map = {
        "SST Spike": "#ff4d6d", "SST Drop": "#48cae4",
        "Spike": "#ff4d6d", "Drift": "#f77f00",
        "Storm": "#a855f7", "Sensor Failure": "#94a3b8",
        "Multivariate Anomaly": "#fbbf24",
    }
    for atype, grp in anomalies.groupby("anomaly_class"):
        fig.add_trace(go.Scatter(
            x=grp["date"], y=grp["sst"],
            mode="markers",
            name=atype,
            marker=dict(
                color=anom_color_map.get(atype, "#ff4d6d"),
                size=7, symbol="circle-open", line=dict(width=2),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>Date: %{x|%Y-%m-%d}<br>SST: %{y:.2f}°C<br>"
                f"Type: {atype}<extra></extra>"
            ),
            text=grp["buoy_id"],
        ))

    fig.update_layout(
        title="SST Timeline — Detected Anomalies Highlighted",
        xaxis_title="Date", yaxis_title="SST (°C)",
        height=460,
        paper_bgcolor="rgba(10,22,40,0)",
        plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        margin=dict(l=10,r=10,t=50,b=10),
        xaxis=dict(gridcolor="rgba(255,255,255,0.07)", rangeslider_visible=True),
        yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Monthly anomaly count
    monthly_anom = (
        df_det.groupby(["year_month","region"])["detected_anomaly"]
        .sum().reset_index()
    )
    monthly_anom["date"] = pd.to_datetime(monthly_anom["year_month"])
    fig_bar = px.bar(
        monthly_anom, x="date", y="detected_anomaly", color="region",
        color_discrete_map=REGION_COLORS,
        title="Monthly Anomaly Count by Region",
        labels={"detected_anomaly":"Anomaly Count","date":"Month"},
        height=340,
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10,r=10,t=50,b=10),
        xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ─── Tab 2: Z-Score Distribution ──────────────────────────────────────────────
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            df_det, x="z_score", color="region",
            color_discrete_map=REGION_COLORS,
            nbins=80, opacity=0.75,
            title="Z-Score Distribution (SST)",
            labels={"z_score":"Z-Score"},
            height=380,
        )
        # Threshold lines
        for thresh, name in [(-2,"−2σ threshold"),(2,"+2σ threshold")]:
            fig_hist.add_vline(
                x=thresh, line_dash="dash",
                line_color="#ff4d6d", line_width=2,
                annotation_text=name, annotation_font_color="#ff4d6d",
            )
        fig_hist.update_layout(
            paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
            font=dict(color="#c9e8f5", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10,r=10,t=50,b=10),
            xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        # Z-score over time for selected region
        sample = df_det.sample(min(5000, len(df_det)), random_state=42).sort_values("date")
        fig_ztime = go.Figure()
        for region, grp in sample.groupby("region"):
            fig_ztime.add_trace(go.Scatter(
                x=grp["date"], y=grp["z_score"],
                mode="lines", name=region,
                line=dict(color=REGION_COLORS.get(region,"#00b4d8"), width=1.2),
                opacity=0.75,
            ))
        fig_ztime.add_hline(y=2,  line_dash="dot", line_color="#ff4d6d", line_width=1.5)
        fig_ztime.add_hline(y=-2, line_dash="dot", line_color="#ff4d6d", line_width=1.5)
        fig_ztime.add_hrect(y0=2, y1=8, fillcolor="rgba(255,77,109,0.07)", line_width=0)
        fig_ztime.add_hrect(y0=-8, y1=-2, fillcolor="rgba(255,77,109,0.07)", line_width=0)
        fig_ztime.update_layout(
            title="Z-Score Over Time", height=380,
            paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
            font=dict(color="#c9e8f5", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10,r=10,t=50,b=10),
            xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.07)", title="Z-Score"),
        )
        st.plotly_chart(fig_ztime, use_container_width=True)

    # Stats
    st.markdown("#### Z-Score Statistics by Region")
    z_stats = (
        df_det.groupby("region")["z_score"]
        .agg(["mean","std","min","max",
              lambda s: (s.abs() > 2).sum()])
        .reset_index()
    )
    z_stats.columns = ["Region","Mean Z","Std Z","Min Z","Max Z","Anomaly Count (|z|>2)"]
    z_stats = z_stats.round(3)
    st.dataframe(z_stats, use_container_width=True, hide_index=True)

# ─── Tab 3: Isolation Forest ──────────────────────────────────────────────────
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        sample_if = df_det.sample(min(6000, len(df_det)), random_state=7)
        fig_if = px.scatter(
            sample_if, x="sst", y="salinity",
            color="if_anomaly",
            color_discrete_map={True:"#ff4d6d", False:"#00b4d8"},
            symbol="region",
            title="Isolation Forest — SST vs Salinity",
            labels={"if_anomaly":"IF Anomaly"},
            hover_data=["buoy_id","wave_height","current_speed"],
            height=400, opacity=0.7,
        )
        fig_if.update_layout(
            paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
            font=dict(color="#c9e8f5", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10,r=10,t=50,b=10),
            xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
        )
        st.plotly_chart(fig_if, use_container_width=True)

    with c2:
        fig_score = px.histogram(
            df_det, x="if_score", color="region",
            color_discrete_map=REGION_COLORS,
            nbins=60, opacity=0.75,
            title="Isolation Forest Anomaly Score Distribution",
            labels={"if_score":"Anomaly Score (higher = more anomalous)"},
            height=400,
        )
        fig_score.update_layout(
            paper_bgcolor="rgba(10,22,40,0)", plot_bgcolor="rgba(13,33,55,0.6)",
            font=dict(color="#c9e8f5", family="Inter"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=10,r=10,t=50,b=10),
            xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
        )
        st.plotly_chart(fig_score, use_container_width=True)

    # Top anomalous readings
    st.markdown("#### Top Anomalous Readings (by IF Score)")
    top_if = (
        df_det[df_det["if_anomaly"]]
        .nlargest(20, "if_score")[
            ["date","buoy_id","region","sst","salinity","wave_height","if_score","anomaly_class"]
        ]
        .copy()
    )
    top_if["date"]     = top_if["date"].dt.strftime("%Y-%m-%d")
    top_if["if_score"] = top_if["if_score"].round(4)
    top_if.columns     = ["Date","Buoy","Region","SST","Salinity","Wave","IF Score","Class"]
    st.dataframe(top_if, use_container_width=True, hide_index=True)

# ─── Tab 4: Anomaly Table ─────────────────────────────────────────────────────
with tab4:
    anom_table = df_det[df_det["detected_anomaly"]].copy()

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        filter_type = st.multiselect(
            "Filter by Anomaly Class",
            options=sorted(anom_table["anomaly_class"].unique()),
            default=list(anom_table["anomaly_class"].unique()),
            key="anom_type_filter",
        )
    with col_f2:
        filter_method = st.multiselect(
            "Detection Method",
            options=["Z-Score","Isolation Forest","Both"],
            default=["Z-Score","Isolation Forest","Both"],
            key="anom_method_filter",
        )

    mask_type = anom_table["anomaly_class"].isin(filter_type)
    anom_table = anom_table[mask_type]

    display_cols = ["date","buoy_id","region","sst","salinity","wave_height",
                    "current_speed","z_score","if_score","anomaly_class"]
    out = anom_table[display_cols].copy()
    out["date"]     = out["date"].dt.strftime("%Y-%m-%d")
    out["z_score"]  = out["z_score"].round(3)
    out["if_score"] = out["if_score"].round(4)
    out.columns     = ["Date","Buoy","Region","SST","Salinity","Wave","Current",
                        "Z-Score","IF Score","Class"]

    st.markdown(f"**{len(out):,} anomalies** matching current filters")
    st.dataframe(out, use_container_width=True, hide_index=True, height=400)

    csv_bytes = out.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download Anomaly CSV",
        data=csv_bytes,
        file_name="ocean_anomalies.csv",
        mime="text/csv",
    )
