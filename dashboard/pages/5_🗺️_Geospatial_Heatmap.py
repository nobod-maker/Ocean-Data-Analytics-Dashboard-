"""
Page 5 — Geospatial Heatmap
Density maps of SST, Salinity and Anomalies using OpenStreetMap tiles.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.anomaly_detection import run_full_detection

st.set_page_config(page_title="Geospatial Heatmap | Ocean Analytics", page_icon="🗺️", layout="wide")

df = st.session_state.get("df_filtered")
if df is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

st.markdown("## 🗺️ Geospatial Heatmap")
st.markdown(
    "Density maps over the Indian Ocean region. "
    "Visualise hot/cold zones, salinity gradients, and anomaly clusters."
)

# ── Controls ──────────────────────────────────────────────────────────────────
c1, c2, c3 = st.columns([1.5, 1, 1])
with c1:
    layer = st.selectbox(
        "Map Layer", [
            "Sea Surface Temperature (°C)",
            "Salinity (PSU)",
            "Wave Height (m)",
            "Current Speed (m/s)",
            "Anomaly Density",
        ],
        key="geo_layer",
    )
with c2:
    radius = st.slider("Heat Radius", 5, 40, 18, key="geo_radius")
with c3:
    opacity_val = st.slider("Opacity", 0.3, 1.0, 0.7, 0.05, key="geo_opacity")

VAR_MAP = {
    "Sea Surface Temperature (°C)": "sst",
    "Salinity (PSU)":               "salinity",
    "Wave Height (m)":              "wave_height",
    "Current Speed (m/s)":          "current_speed",
}

# ── Prepare data ──────────────────────────────────────────────────────────────
# Sample for map performance
sample_n = min(8000, len(df))
df_map = df.sample(sample_n, random_state=42).copy()

def _make_density_map(data, lat, lon, z, title, radius, opacity, height, cscale):
    """Plotly ≥5.18 uses px.density_map; older uses px.density_mapbox."""
    kwargs = dict(
        lat=lat, lon=lon, z=z, title=title, radius=radius,
        center=dict(lat=10, lon=75), zoom=3.5,
        color_continuous_scale=cscale, opacity=opacity, height=height,
    )
    try:
        return px.density_map(data, **kwargs)
    except AttributeError:
        return px.density_mapbox(data, mapbox_style="open-street-map", **kwargs)


if layer == "Anomaly Density":
    @st.cache_data(show_spinner="Running anomaly detection for map …")
    def _det(j):
        import io
        _df = pd.read_json(io.StringIO(j), orient="records")
        _df["date"] = pd.to_datetime(_df["date"])
        return run_full_detection(_df)

    df_det = _det(df_map.to_json(orient="records", date_format="iso"))
    df_map_anom = df_det[df_det["detected_anomaly"]].copy()

    if df_map_anom.empty:
        st.info("No anomalies found in current filter — adjust the global region/year.")
        st.stop()

    fig = _make_density_map(
        df_map_anom, "latitude", "longitude", "if_score",
        "Anomaly Density Map", radius, opacity_val, 560, "Reds",
    )
else:
    col = VAR_MAP[layer]
    cscale = {
        "sst":           "Plasma",
        "salinity":      "Blues",
        "wave_height":   "Viridis",
        "current_speed": "Turbo",
    }[col]

    fig = _make_density_map(
        df_map, "latitude", "longitude", col,
        f"{layer} Density Map", radius, opacity_val, 560, cscale,
    )

fig.update_layout(
    mapbox_style="open-street-map",
    paper_bgcolor="rgba(10,22,40,0)",
    font=dict(color="#c9e8f5", family="Inter"),
    coloraxis_colorbar=dict(tickfont=dict(color="#c9e8f5"), title=dict(font=dict(color="#c9e8f5"))),
    margin=dict(l=0, r=0, t=50, b=0),
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── Buoy Location Scatter map ─────────────────────────────────────────────────
st.markdown("#### 🛰️ Buoy Network Locations")
buoy_locs = (
    df.groupby("buoy_id")
    .agg(
        lat=("latitude","mean"),
        lon=("longitude","mean"),
        region=("region","first"),
        avg_sst=("sst","mean"),
        total=("sst","count"),
    )
    .reset_index()
)

REGION_COLORS_GEO = {
    "Bay of Bengal": "#00b4d8",
    "Arabian Sea":   "#f77f00",
    "Indian Ocean":  "#2dc653",
}

scatter_kwargs = dict(
    lat="lat", lon="lon",
    color="region",
    color_discrete_map=REGION_COLORS_GEO,
    size="total",
    text="buoy_id",
    hover_data={"avg_sst":":.2f", "total":True, "region":True},
    title="Active Buoy Network",
    zoom=3.5,
    center=dict(lat=10, lon=75),
    height=460,
)
try:
    fig_buoy = px.scatter_map(buoy_locs, **scatter_kwargs)
except AttributeError:
    fig_buoy = px.scatter_mapbox(buoy_locs, mapbox_style="open-street-map", **scatter_kwargs)

fig_buoy.update_traces(textposition="top right", textfont=dict(color="white", size=11))
fig_buoy.update_layout(
    mapbox_style="open-street-map",
    paper_bgcolor="rgba(10,22,40,0)",
    font=dict(color="#c9e8f5", family="Inter"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=0, r=0, t=50, b=0),
)
st.plotly_chart(fig_buoy, use_container_width=True)

# ── Region bounding boxes summary ─────────────────────────────────────────────
st.markdown("#### 📍 Spatial Coverage Summary")
spatial = (
    df.groupby("region")
    .agg(
        lat_min=("latitude","min"), lat_max=("latitude","max"),
        lon_min=("longitude","min"), lon_max=("longitude","max"),
        buoys=("buoy_id","nunique"),
        records=("sst","count"),
    )
    .reset_index()
    .round(3)
)
spatial.columns = ["Region","Lat Min","Lat Max","Lon Min","Lon Max","Buoys","Records"]
st.dataframe(spatial, use_container_width=True, hide_index=True)
