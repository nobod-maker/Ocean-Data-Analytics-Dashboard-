"""
Page 2 — Trend Analysis
Monthly/yearly/seasonal SST & salinity trends.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.preprocess    import monthly_aggregation, seasonal_aggregation
from src.visualization import line_chart, bar_chart, box_chart, scatter_chart, REGION_COLORS

st.set_page_config(page_title="Trend Analysis | Ocean Analytics", page_icon="📈", layout="wide")

df = st.session_state.get("df_filtered")
if df is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

st.markdown("## 📈 Trend Analysis")
st.markdown("Monthly, yearly and seasonal SST and salinity patterns across all regions.")

monthly = monthly_aggregation(df)
seasonal = seasonal_aggregation(df)

# ── Tab layout ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "Monthly SST", "Yearly Aggregation", "Seasonal Patterns", "Variable Correlations"
])

# ─── Tab 1: Monthly SST ───────────────────────────────────────────────────────
with tab1:
    col_opt, _ = st.columns([1, 3])
    with col_opt:
        variable = st.selectbox(
            "Variable", ["sst", "salinity", "wave_height", "current_speed"],
            format_func=lambda x: {
                "sst":"Sea Surface Temperature (°C)",
                "salinity":"Salinity (PSU)",
                "wave_height":"Wave Height (m)",
                "current_speed":"Current Speed (m/s)",
            }[x],
            key="trend_var",
        )

    fig = line_chart(
        monthly, x="date", y=variable, color="region",
        title=f"Monthly Average {variable.replace('_',' ').title()} by Region",
        height=430,
    )
    fig.update_xaxes(rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)

    # Monthly heatmap
    st.markdown("#### Monthly SST Heat Map (Month × Year)")
    pivot = df.groupby(["year","month"])["sst"].mean().unstack(level=0).round(2)
    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    pivot.index = [month_names[i-1] for i in pivot.index]

    fig_hm = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
        colorscale="Plasma", text=pivot.values.round(1),
        texttemplate="%{text}°C",
        colorbar=dict(title="SST °C", tickfont=dict(color="#c9e8f5")),
    ))
    fig_hm.update_layout(
        title="Monthly SST Heatmap (°C)",
        xaxis_title="Year", yaxis_title="Month",
        height=360,
        paper_bgcolor="rgba(10,22,40,0)",
        plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        margin=dict(l=10,r=10,t=50,b=10),
    )
    st.plotly_chart(fig_hm, use_container_width=True)

# ─── Tab 2: Yearly Aggregation ────────────────────────────────────────────────
with tab2:
    yearly = (
        df.groupby(["year","region"])
        .agg(avg_sst=("sst","mean"), avg_salinity=("salinity","mean"),
             avg_wave=("wave_height","mean"), record_count=("sst","count"))
        .reset_index()
    )
    fig_y = bar_chart(
        yearly, x="year", y="avg_sst", color="region",
        title="Yearly Average SST by Region",
        barmode="group", height=400,
    )
    st.plotly_chart(fig_y, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_ys = bar_chart(
            yearly, x="year", y="avg_salinity", color="region",
            title="Yearly Average Salinity", barmode="group", height=340,
        )
        st.plotly_chart(fig_ys, use_container_width=True)
    with c2:
        fig_yw = bar_chart(
            yearly, x="year", y="avg_wave", color="region",
            title="Yearly Average Wave Height", barmode="group", height=340,
        )
        st.plotly_chart(fig_yw, use_container_width=True)

    # YoY change table
    st.markdown("#### Year-over-Year SST Change")
    yoy = yearly.pivot(index="year", columns="region", values="avg_sst").round(2)
    yoy_delta = yoy.diff().round(3)
    yoy_delta.index = yoy_delta.index.astype(str)
    st.dataframe(
        yoy_delta.style
            .highlight_max(color="#1a3a1a")
            .highlight_min(color="#3a1a1a")
            .format("{:+.3f}°C"),
        use_container_width=True,
    )

# ─── Tab 3: Seasonal Patterns ─────────────────────────────────────────────────
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        fig_box = box_chart(
            df, x="season", y="sst", color="region",
            title="SST Distribution by Season",
            height=420,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with c2:
        fig_seas = bar_chart(
            seasonal.reset_index() if "season" not in seasonal.columns else seasonal,
            x="season", y="avg_sst", color="region",
            title="Seasonal Average SST by Region",
            height=420,
        )
        st.plotly_chart(fig_seas, use_container_width=True)

    # Monsoon vs Non-monsoon
    df["is_monsoon"] = df["season"] == "Monsoon"
    monsoon_agg = (
        df.groupby(["region","is_monsoon"])["sst"]
        .agg(["mean","std"])
        .reset_index()
    )
    monsoon_agg["period"] = monsoon_agg["is_monsoon"].map({True:"Monsoon", False:"Non-Monsoon"})

    fig_mon = px.bar(
        monsoon_agg, x="region", y="mean", color="period",
        error_y="std",
        barmode="group",
        title="Monsoon vs Non-Monsoon SST (±1 std)",
        color_discrete_sequence=["#00b4d8","#f77f00"],
        height=380,
    )
    fig_mon.update_layout(
        paper_bgcolor="rgba(10,22,40,0)",
        plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10,r=10,t=50,b=10),
    )
    st.plotly_chart(fig_mon, use_container_width=True)

# ─── Tab 4: Correlations ──────────────────────────────────────────────────────
with tab4:
    c1, c2 = st.columns(2)
    with c1:
        fig_sc = scatter_chart(
            df.sample(min(3000, len(df)), random_state=1),
            x="sst", y="salinity", color="region",
            title="SST vs Salinity",
            trendline="ols", height=400,
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with c2:
        fig_sc2 = scatter_chart(
            df.sample(min(3000, len(df)), random_state=2),
            x="sst", y="wave_height", color="region",
            title="SST vs Wave Height",
            trendline="ols", height=400,
        )
        st.plotly_chart(fig_sc2, use_container_width=True)

    numeric_cols = ["sst","salinity","wave_height","current_speed","month","year"]
    corr = df[numeric_cols].corr().round(2)
    import plotly.graph_objects as go
    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
        colorscale="RdBu", zmin=-1, zmax=1,
        text=corr.values, texttemplate="%{text}",
        colorbar=dict(tickfont=dict(color="#c9e8f5"), title="r"),
    ))
    fig_corr.update_layout(
        title="Variable Correlation Matrix",
        height=400,
        paper_bgcolor="rgba(10,22,40,0)",
        plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        margin=dict(l=10,r=10,t=50,b=10),
    )
    st.plotly_chart(fig_corr, use_container_width=True)
