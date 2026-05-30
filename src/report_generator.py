"""
Report Generator — PDF summary and CSV export.
"""
import os
import io
import datetime
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS_DIR = os.path.join(ROOT, "outputs", "reports")


def export_csv(df: pd.DataFrame, filename: str = "ocean_data_export.csv") -> bytes:
    """Return CSV bytes for Streamlit download button."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    return df.to_csv(index=False).encode("utf-8")


def generate_pdf_report(
    df: pd.DataFrame,
    health_info: dict,
    anomaly_info: dict,
    region_filter: str = "All",
) -> bytes:
    """
    Generate a PDF summary report and return as bytes.
    Uses reportlab for PDF construction.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table,
        TableStyle, HRFlowable,
    )

    os.makedirs(REPORTS_DIR, exist_ok=True)
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm,
    )

    styles    = getSampleStyleSheet()
    DARK_BLUE = colors.HexColor("#023e8a")
    CYAN      = colors.HexColor("#0077b6")
    LIGHT_BG  = colors.HexColor("#f0f8ff")

    # Custom styles
    title_style = ParagraphStyle(
        "OceanTitle",
        parent=styles["Title"],
        fontSize=22, textColor=DARK_BLUE, spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "OceanH2",
        parent=styles["Heading2"],
        fontSize=14, textColor=CYAN, spaceBefore=14, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "OceanBody",
        parent=styles["Normal"],
        fontSize=10, leading=16,
    )

    story = []

    # ── Title ─────────────────────────────────────────────────────────────────
    story.append(Paragraph("🌊 Ocean Data Analytics Dashboard", title_style))
    story.append(Paragraph(
        f"Summary Report &nbsp;·&nbsp; Generated: "
        f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
        body_style,
    ))
    if region_filter != "All":
        story.append(Paragraph(f"<b>Region Filter:</b> {region_filter}", body_style))
    story.append(HRFlowable(color=CYAN, thickness=1.5, spaceAfter=10))

    # ── Executive Summary ─────────────────────────────────────────────────────
    story.append(Paragraph("Executive Summary", heading_style))

    total      = len(df)
    avg_sst    = df["sst"].mean()
    avg_sal    = df["salinity"].mean()
    anomalies  = anomaly_info.get("combined_anomalies", 0)
    anom_rate  = anomaly_info.get("anomaly_rate_pct", 0)
    health_idx = health_info.get("index", "—")
    health_lbl = health_info.get("label", "—")

    summary_data = [
        ["Metric", "Value"],
        ["Total Records",          f"{total:,}"],
        ["Average SST",            f"{avg_sst:.2f} °C"],
        ["Average Salinity",       f"{avg_sal:.2f} PSU"],
        ["Anomalies Detected",     f"{anomalies:,} ({anom_rate:.1f}%)"],
        ["Ocean Health Index",     f"{health_idx}/100 — {health_lbl}"],
        ["Date Range",             f"{df['date'].min().date()} → {df['date'].max().date()}"],
        ["Regions Covered",        ", ".join(df["region"].unique())],
        ["Active Buoys",           str(df["buoy_id"].nunique())],
    ]

    tbl = Table(summary_data, colWidths=[7.5*cm, 8.5*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), DARK_BLUE),
        ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 10),
        ("BACKGROUND",  (0,1), (-1,-1), LIGHT_BG),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LIGHT_BG]),
        ("GRID",        (0,0), (-1,-1), 0.5, colors.lightgrey),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",  (0,0), (-1,-1), 5),
        ("BOTTOMPADDING",(0,0), (-1,-1), 5),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Regional Breakdown ────────────────────────────────────────────────────
    story.append(Paragraph("Regional Statistics", heading_style))

    reg_stats = (
        df.groupby("region")
        .agg(
            Records   = ("sst",       "count"),
            Avg_SST   = ("sst",       "mean"),
            Avg_Sal   = ("salinity",  "mean"),
            Avg_Wave  = ("wave_height","mean"),
            Anomalies = ("is_anomaly","sum"),
        )
        .reset_index()
    )

    reg_data = [["Region", "Records", "Avg SST (°C)", "Avg Salinity (PSU)",
                  "Avg Wave (m)", "Anomalies"]]
    for _, row in reg_stats.iterrows():
        reg_data.append([
            row["region"],
            f"{row['Records']:,}",
            f"{row['Avg_SST']:.2f}",
            f"{row['Avg_Sal']:.2f}",
            f"{row['Avg_Wave']:.2f}",
            f"{int(row['Anomalies']):,}",
        ])

    rtbl = Table(reg_data, colWidths=[4.5*cm, 2*cm, 2.5*cm, 3.5*cm, 2.5*cm, 2*cm])
    rtbl.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), CYAN),
        ("TEXTCOLOR",     (0,0), (-1,0), colors.white),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, LIGHT_BG]),
        ("GRID",          (0,0), (-1,-1), 0.5, colors.lightgrey),
        ("TOPPADDING",    (0,0), (-1,-1), 4),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4),
    ]))
    story.append(rtbl)
    story.append(Spacer(1, 0.4*cm))

    # ── Anomaly Summary ────────────────────────────────────────────────────────
    story.append(Paragraph("Anomaly Detection Summary", heading_style))
    story.append(Paragraph(
        f"Z-Score anomalies (|z| > 2σ): <b>{anomaly_info.get('z_score_anomalies',0):,}</b><br/>"
        f"Isolation Forest anomalies: <b>{anomaly_info.get('if_anomalies',0):,}</b><br/>"
        f"Combined unique anomalies: <b>{anomalies:,}</b> ({anom_rate:.1f}% of all readings)<br/>",
        body_style,
    ))

    by_type = anomaly_info.get("by_type", {})
    if by_type:
        type_data = [["Anomaly Type", "Count"]]
        for k, v in sorted(by_type.items(), key=lambda x: -x[1]):
            type_data.append([k, str(v)])
        atbl = Table(type_data, colWidths=[10*cm, 4*cm])
        atbl.setStyle(TableStyle([
            ("BACKGROUND",  (0,0), (-1,0), DARK_BLUE),
            ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
            ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTSIZE",    (0,0), (-1,-1), 10),
            ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, LIGHT_BG]),
            ("GRID",        (0,0), (-1,-1), 0.5, colors.lightgrey),
            ("TOPPADDING",  (0,0), (-1,-1), 4),
            ("BOTTOMPADDING",(0,0), (-1,-1), 4),
        ]))
        story.append(atbl)

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(color=colors.lightgrey, thickness=0.5))
    story.append(Paragraph(
        "Generated by Ocean Data Analytics Dashboard | "
        "NIOT / INCOIS Portfolio Project | Python · Pandas · Streamlit · statsmodels",
        ParagraphStyle("footer", parent=styles["Normal"], fontSize=8,
                       textColor=colors.grey, spaceBefore=6),
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()
