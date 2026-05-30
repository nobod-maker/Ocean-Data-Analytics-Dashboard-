"""
Visualization — shared Plotly figure factory with consistent Ocean Dark theme.
"""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ── Ocean Dark Theme ────────────────────────────────────────────────────────
OCEAN_PALETTE = [
    "#00b4d8", "#0077b6", "#90e0ef", "#48cae4",
    "#023e8a", "#ade8f4", "#caf0f8", "#03045e",
]

REGION_COLORS = {
    "Bay of Bengal": "#00b4d8",
    "Arabian Sea":   "#f77f00",
    "Indian Ocean":  "#2dc653",
}

LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(10,22,40,0)",
    plot_bgcolor ="rgba(13,33,55,0.6)",
    font         =dict(color="#c9e8f5", family="Inter, sans-serif", size=13),
    xaxis        =dict(gridcolor="rgba(255,255,255,0.07)", zeroline=False),
    yaxis        =dict(gridcolor="rgba(255,255,255,0.07)", zeroline=False),
    legend       =dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
    margin       =dict(l=20, r=20, t=50, b=20),
    hoverlabel   =dict(bgcolor="#0a1628", font_color="#c9e8f5"),
)


def _apply_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(**LAYOUT_DEFAULTS)
    return fig


# ── Individual Figure Factories ──────────────────────────────────────────────

def line_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "",
    labels: dict | None = None,
    height: int = 420,
) -> go.Figure:
    color_map = REGION_COLORS if color == "region" else None
    fig = px.line(
        df, x=x, y=y, color=color,
        title=title,
        labels=labels or {},
        color_discrete_map=color_map,
        height=height,
    )
    fig.update_traces(line_width=2.2)
    return _apply_theme(fig)


def bar_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "",
    barmode: str = "group",
    height: int = 400,
) -> go.Figure:
    color_map = REGION_COLORS if color == "region" else None
    fig = px.bar(
        df, x=x, y=y, color=color,
        title=title, barmode=barmode,
        color_discrete_map=color_map,
        height=height,
    )
    fig.update_traces(marker_line_width=0)
    return _apply_theme(fig)


def scatter_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    size: str | None = None,
    title: str = "",
    trendline: str | None = None,
    height: int = 420,
) -> go.Figure:
    color_map = REGION_COLORS if color == "region" else None
    fig = px.scatter(
        df, x=x, y=y, color=color, size=size,
        title=title, trendline=trendline,
        color_discrete_map=color_map,
        height=height,
        opacity=0.72,
    )
    return _apply_theme(fig)


def box_chart(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None = None,
    title: str = "",
    height: int = 420,
) -> go.Figure:
    color_map = REGION_COLORS if color == "region" else None
    fig = px.box(
        df, x=x, y=y, color=color,
        title=title,
        color_discrete_map=color_map,
        height=height,
        notched=True,
    )
    return _apply_theme(fig)


def heatmap_correlation(df: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
    corr = df.corr(numeric_only=True).round(2)
    fig  = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="Blues",
        zmin=-1, zmax=1,
        text=corr.values,
        texttemplate="%{text}",
        showscale=True,
    ))
    fig.update_layout(title=title, height=420)
    return _apply_theme(fig)


def density_map(
    df: pd.DataFrame,
    lat: str,
    lon: str,
    z: str,
    title: str = "",
    radius: int = 20,
    height: int = 520,
) -> go.Figure:
    fig = px.density_map(
        df, lat=lat, lon=lon, z=z,
        title=title,
        radius=radius,
        center=dict(lat=10, lon=75),
        zoom=3.5,
        color_continuous_scale="Turbo",
        height=height,
    )
    fig.update_layout(
        mapbox_style="open-street-map",
        paper_bgcolor="rgba(10,22,40,0)",
        font=dict(color="#c9e8f5", family="Inter, sans-serif"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def anomaly_timeline(df: pd.DataFrame, height: int = 430) -> go.Figure:
    """Line chart of SST with anomaly points overlaid."""
    fig = go.Figure()

    for region, grp in df.groupby("region"):
        grp = grp.sort_values("date")
        fig.add_trace(go.Scatter(
            x=grp["date"], y=grp["sst"],
            mode="lines",
            name=region,
            line=dict(color=REGION_COLORS[region], width=1.5),
            opacity=0.7,
        ))

    anomalies = df[df["detected_anomaly"] == True]
    if not anomalies.empty:
        fig.add_trace(go.Scatter(
            x=anomalies["date"], y=anomalies["sst"],
            mode="markers",
            name="Anomaly",
            marker=dict(color="#ff4d6d", size=6, symbol="circle-open", line=dict(width=2)),
        ))

    fig.update_layout(
        title="SST Timeline with Detected Anomalies",
        xaxis_title="Date",
        yaxis_title="SST (°C)",
        height=height,
    )
    return _apply_theme(fig)


def forecast_chart(fc_df: pd.DataFrame, region: str, height: int = 460) -> go.Figure:
    """SARIMA forecast chart with actuals + CI band."""
    hist = fc_df[~fc_df["is_forecast"]].dropna(subset=["actual_sst"])
    fore = fc_df[fc_df["is_forecast"]]

    fig = go.Figure()

    # Confidence interval band
    fig.add_trace(go.Scatter(
        x=pd.concat([fore["date"], fore["date"].iloc[::-1]]),
        y=pd.concat([fore["upper_ci"], fore["lower_ci"].iloc[::-1]]),
        fill="toself",
        fillcolor="rgba(0,180,216,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="90% CI",
        hoverinfo="skip",
    ))
    # Forecast line
    fig.add_trace(go.Scatter(
        x=fore["date"], y=fore["forecast"],
        mode="lines",
        name="SARIMA Forecast",
        line=dict(color="#00b4d8", width=2.5, dash="dash"),
    ))
    # Historical actuals
    fig.add_trace(go.Scatter(
        x=hist["date"], y=hist["actual_sst"],
        mode="lines",
        name="Actual SST",
        line=dict(color="#90e0ef", width=2),
    ))
    # Fitted values
    fig.add_trace(go.Scatter(
        x=hist["date"], y=hist["forecast"],
        mode="lines",
        name="Fitted",
        line=dict(color="#f77f00", width=1.5, dash="dot"),
        opacity=0.7,
    ))

    fig.update_layout(
        title=f"SARIMA SST Forecast — {region}",
        xaxis_title="Date",
        yaxis_title="SST (°C)",
        height=height,
    )
    return _apply_theme(fig)
