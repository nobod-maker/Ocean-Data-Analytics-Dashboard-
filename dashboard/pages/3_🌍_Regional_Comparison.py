"""
Page 3 — Regional Comparison
Bay of Bengal · Arabian Sea · Indian Ocean side-by-side analysis.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.preprocess    import regional_aggregation
from src.visualization import bar_chart, box_chart, REGION_COLORS

st.set_page_config(page_title="Regional Comparison | Ocean Analytics", page_icon="🌍", layout="wide")

df = st.session_state.get("df_filtered")
if df is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

st.markdown("## 🌍 Regional Comparison")
st.markdown("Compare Bay of Bengal, Arabian Sea, and Indian Ocean across all key variables.")

REGIONS = sorted(df["region"].unique().tolist())
VARS    = {
    "SST (°C)":          "sst",
    "Salinity (PSU)":    "salinity",
    "Wave Height (m)":   "wave_height",
    "Current Speed (m/s)":"current_speed",
}

# ── Variable selector ─────────────────────────────────────────────────────────
col_sel, _ = st.columns([1.5, 4])
with col_sel:
    selected_var_label = st.selectbox("Primary Variable", list(VARS.keys()), key="reg_var")
selected_var = VARS[selected_var_label]

reg_agg = regional_aggregation(df)

# ── Row 1: Grouped Bar + Box Plot ─────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    # Melt all variables for grouped bar
    melt_vars = [("avg_sst","SST (°C)"),("avg_salinity","Salinity (PSU)"),
                 ("avg_wave_height","Wave (m)"),("avg_current_speed","Current (m/s)")]
    melted_rows = []
    for col, label in melt_vars:
        for _, row in reg_agg.iterrows():
            melted_rows.append({
                "Region":   row["region"],
                "Variable": label,
                "Value":    row[col],
            })
    mdf = pd.DataFrame(melted_rows)

    fig_bar = px.bar(
        mdf, x="Variable", y="Value", color="Region",
        barmode="group",
        color_discrete_map=REGION_COLORS,
        title="Multi-Variable Regional Comparison",
        height=400,
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(10,22,40,0)",
        plot_bgcolor="rgba(13,33,55,0.6)",
        font=dict(color="#c9e8f5", family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10,r=10,t=50,b=10),
        xaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with c2:
    fig_box = box_chart(
        df, x="region", y=selected_var, color="region",
        title=f"{selected_var_label} Distribution by Region",
        height=400,
    )
    st.plotly_chart(fig_box, use_container_width=True)

# ── Row 2: Time Series Comparison ─────────────────────────────────────────────
monthly = (
    df.groupby(["year_month","region","year","month"])[selected_var]
    .mean()
    .reset_index()
    .rename(columns={selected_var: "value"})
)
monthly["date"] = pd.to_datetime(monthly["year_month"])

fig_ts = px.line(
    monthly, x="date", y="value", color="region",
    color_discrete_map=REGION_COLORS,
    title=f"Monthly {selected_var_label} — All Regions",
    labels={"value": selected_var_label, "date": "Date"},
    height=400,
)
fig_ts.update_traces(line_width=2.2)
fig_ts.update_layout(
    paper_bgcolor="rgba(10,22,40,0)",
    plot_bgcolor="rgba(13,33,55,0.6)",
    font=dict(color="#c9e8f5", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10,r=10,t=50,b=10),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)", rangeslider_visible=True),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)"),
)
st.plotly_chart(fig_ts, use_container_width=True)

# ── Row 3: Region stat cards ──────────────────────────────────────────────────
st.markdown("#### 📋 Region Statistics Summary")
cols = st.columns(len(reg_agg))
for i, (_, row) in enumerate(reg_agg.iterrows()):
    colour = REGION_COLORS.get(row["region"], "#00b4d8")
    anom_rate = row["anomaly_count"] / row["total_records"] * 100
    cols[i].markdown(f"""
    <div style='background:rgba(13,33,55,0.85); border:1px solid {colour}55;
                border-top:4px solid {colour}; border-radius:12px;
                padding:16px 14px; text-align:center;'>
      <div style='font-size:1rem; font-weight:700; color:{colour}; margin-bottom:10px;'>
        {row['region']}
      </div>
      <div style='font-size:0.82rem; color:#c9e8f5; line-height:2;'>
        🌡️ SST: <b>{row['avg_sst']:.2f} °C</b><br>
        💧 Salinity: <b>{row['avg_salinity']:.2f} PSU</b><br>
        🌊 Wave: <b>{row['avg_wave_height']:.2f} m</b><br>
        ⚡ Current: <b>{row['avg_current_speed']:.2f} m/s</b><br>
        📍 Records: <b>{int(row['total_records']):,}</b><br>
        🚨 Anomaly Rate: <b>{anom_rate:.1f}%</b>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ── Row 4: Variable heatmap across region × month ────────────────────────────
st.markdown("#### 🌡️ Region × Month SST Heatmap")
pivot = df.groupby(["region","month"])[selected_var].mean().round(2).unstack()
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
pivot.columns = [month_names[i-1] for i in pivot.columns]

fig_rh = go.Figure(go.Heatmap(
    z=pivot.values,
    x=pivot.columns.tolist(),
    y=pivot.index.tolist(),
    colorscale="Turbo",
    text=pivot.values.round(2),
    texttemplate="%{text}",
    colorbar=dict(title=selected_var_label, tickfont=dict(color="#c9e8f5")),
))
fig_rh.update_layout(
    title=f"{selected_var_label} — Region × Month",
    height=280,
    paper_bgcolor="rgba(10,22,40,0)",
    plot_bgcolor="rgba(13,33,55,0.6)",
    font=dict(color="#c9e8f5", family="Inter"),
    margin=dict(l=10,r=10,t=50,b=10),
)
st.plotly_chart(fig_rh, use_container_width=True)
