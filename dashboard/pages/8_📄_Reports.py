"""
Page 8 — Reports
PDF summary report + CSV export with region/date filters.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st
import pandas as pd

from src.anomaly_detection import run_full_detection, anomaly_summary
from src.ocean_health      import overall_health
from src.report_generator  import generate_pdf_report, export_csv

st.set_page_config(page_title="Reports | Ocean Analytics", page_icon="📄", layout="wide")

df_full     = st.session_state.get("df_full")
df_filtered = st.session_state.get("df_filtered")
region_sel  = st.session_state.get("region_sel", "All")
year_range  = st.session_state.get("year_range", (2020, 2024))

if df_filtered is None:
    st.warning("⚠️ Return to the Home page first to load data.")
    st.stop()

st.markdown("## 📄 Reports & Exports")
st.markdown(
    "Generate a **PDF summary report** or download a **filtered CSV** of the dataset. "
    "All exports respect the global region and year filters set in the sidebar."
)

# ── Report preview ────────────────────────────────────────────────────────────
st.markdown("### 📊 Report Preview")

@st.cache_data(show_spinner="Running detection for report …")
def _detect_for_report(json_str: str) -> pd.DataFrame:
    import io
    _df = pd.read_json(io.StringIO(json_str), orient="records")
    _df["date"] = pd.to_datetime(_df["date"])
    return run_full_detection(_df)

df_det    = _detect_for_report(df_filtered.to_json(orient="records", date_format="iso"))
a_info    = anomaly_summary(df_det)
h_info    = overall_health(df_filtered)

col1, col2, col3 = st.columns(3)
col1.markdown(f"""
<div style='background:rgba(13,33,55,0.85); border:1px solid rgba(0,180,216,0.25);
            border-top:4px solid #00b4d8; border-radius:12px; padding:18px 20px;'>
  <div style='font-size:0.75rem; color:#6ba3be; text-transform:uppercase; letter-spacing:1px;'>Report Scope</div>
  <div style='margin-top:8px; font-size:0.9rem; color:#c9e8f5; line-height:2;'>
    📍 Region: <b>{region_sel}</b><br>
    📅 Years: <b>{year_range[0]}–{year_range[1]}</b><br>
    📝 Records: <b>{len(df_filtered):,}</b><br>
    🛰️ Buoys: <b>{df_filtered['buoy_id'].nunique()}</b>
  </div>
</div>
""", unsafe_allow_html=True)

col2.markdown(f"""
<div style='background:rgba(13,33,55,0.85); border:1px solid rgba(0,180,216,0.25);
            border-top:4px solid #2dc653; border-radius:12px; padding:18px 20px;'>
  <div style='font-size:0.75rem; color:#6ba3be; text-transform:uppercase; letter-spacing:1px;'>Ocean Health</div>
  <div style='margin-top:8px; font-size:0.9rem; color:#c9e8f5; line-height:2;'>
    📈 Index: <b style='color:#2dc653;'>{h_info['index']}/100</b><br>
    🏅 Grade: <b>{h_info['grade']}</b><br>
    🌊 Status: <b>{h_info['label']}</b><br>
    🌡️ Avg SST: <b>{df_filtered['sst'].mean():.2f} °C</b>
  </div>
</div>
""", unsafe_allow_html=True)

col3.markdown(f"""
<div style='background:rgba(13,33,55,0.85); border:1px solid rgba(0,180,216,0.25);
            border-top:4px solid #ff4d6d; border-radius:12px; padding:18px 20px;'>
  <div style='font-size:0.75rem; color:#6ba3be; text-transform:uppercase; letter-spacing:1px;'>Anomaly Summary</div>
  <div style='margin-top:8px; font-size:0.9rem; color:#c9e8f5; line-height:2;'>
    🚨 Total: <b style='color:#ff4d6d;'>{a_info['combined_anomalies']:,}</b><br>
    📉 Rate: <b>{a_info['anomaly_rate_pct']:.2f}%</b><br>
    🔬 Z-Score: <b>{a_info['z_score_anomalies']:,}</b><br>
    🤖 Isolation F.: <b>{a_info['if_anomalies']:,}</b>
  </div>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Export section ────────────────────────────────────────────────────────────
st.markdown("### 📥 Export Options")

exp1, exp2 = st.columns(2)

# PDF Export
with exp1:
    st.markdown("""
    <div style='background:rgba(13,33,55,0.7); border:1px solid rgba(0,180,216,0.2);
                border-radius:12px; padding:20px;'>
      <div style='font-size:1rem; font-weight:600; color:#00b4d8; margin-bottom:8px;'>
        📄 PDF Summary Report
      </div>
      <div style='font-size:0.83rem; color:#6ba3be; line-height:1.7;'>
        Includes:<br>
        • Executive summary table<br>
        • Regional statistics breakdown<br>
        • Anomaly detection summary<br>
        • Ocean Health Index<br>
        • Generated with reportlab
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(" ")

    if st.button("🔄 Generate PDF Report", key="gen_pdf"):
        with st.spinner("Building PDF …"):
            try:
                pdf_bytes = generate_pdf_report(
                    df_filtered, h_info, a_info, region_filter=region_sel
                )
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"ocean_analytics_report_{region_sel.replace(' ','_')}.pdf",
                    mime="application/pdf",
                    key="dl_pdf",
                )
                st.success("✅ PDF ready!")
            except Exception as e:
                st.error(f"PDF generation failed: {e}")
                st.info("Ensure `reportlab` is installed: `pip install reportlab`")

# CSV Export
with exp2:
    st.markdown("""
    <div style='background:rgba(13,33,55,0.7); border:1px solid rgba(0,180,216,0.2);
                border-radius:12px; padding:20px;'>
      <div style='font-size:1rem; font-weight:600; color:#00b4d8; margin-bottom:8px;'>
        📊 CSV Data Export
      </div>
      <div style='font-size:0.83rem; color:#6ba3be; line-height:1.7;'>
        Includes:<br>
        • Full filtered dataset<br>
        • All buoys &amp; regions<br>
        • Anomaly flags &amp; types<br>
        • Date, SST, Salinity, Wave,<br>
        &nbsp;&nbsp;Current Speed columns
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(" ")

    export_cols = st.multiselect(
        "Columns to include",
        options=["date","buoy_id","region","latitude","longitude",
                 "sst","salinity","wave_height","current_speed","is_anomaly","anomaly_type"],
        default=["date","buoy_id","region","sst","salinity","wave_height",
                 "current_speed","is_anomaly","anomaly_type"],
        key="csv_cols",
    )
    if export_cols:
        csv_bytes = export_csv(df_filtered[export_cols])
        st.download_button(
            label="⬇️ Download CSV",
            data=csv_bytes,
            file_name=f"ocean_data_{region_sel.replace(' ','_')}_{year_range[0]}_{year_range[1]}.csv",
            mime="text/csv",
            key="dl_csv",
        )

st.divider()

# ── Anomaly CSV ────────────────────────────────────────────────────────────────
st.markdown("### 🚨 Anomaly-Only Export")
anom_only = df_det[df_det["detected_anomaly"]].copy()
anom_only["date"] = anom_only["date"].dt.strftime("%Y-%m-%d")
disp_cols = ["date","buoy_id","region","sst","salinity","wave_height",
             "current_speed","z_score","if_score","anomaly_class"]
anom_disp = anom_only[[c for c in disp_cols if c in anom_only.columns]].copy()

c_left, c_right = st.columns([3, 1])
with c_left:
    st.markdown(
        f"**{len(anom_disp):,} anomalous records** in current filter "
        f"({a_info['anomaly_rate_pct']:.2f}% of total)."
    )
    st.dataframe(anom_disp.head(50), use_container_width=True, hide_index=True, height=320)
with c_right:
    st.markdown(" ")
    st.markdown(" ")
    anom_csv = anom_disp.to_csv(index=False).encode()
    st.download_button(
        "⬇️ Download Anomalies CSV",
        data=anom_csv,
        file_name=f"anomalies_{region_sel.replace(' ','_')}.csv",
        mime="text/csv",
        key="dl_anom_csv",
    )
    st.markdown(" ")

    # By-type breakdown
    by_type = a_info.get("by_type", {})
    if by_type:
        st.markdown("**By Type:**")
        for k, v in sorted(by_type.items(), key=lambda x: -x[1]):
            pct = v / a_info["combined_anomalies"] * 100
            st.markdown(f"- `{k}`: **{v}** ({pct:.1f}%)")

st.divider()

# ── Data quality report ────────────────────────────────────────────────────────
st.markdown("### 🔍 Data Quality Summary")
quality_rows = []
for col in ["sst","salinity","wave_height","current_speed"]:
    quality_rows.append({
        "Variable":   col.replace("_"," ").title(),
        "Count":      f"{df_filtered[col].count():,}",
        "Missing":    f"{df_filtered[col].isna().sum():,}",
        "Min":        f"{df_filtered[col].min():.3f}",
        "Max":        f"{df_filtered[col].max():.3f}",
        "Mean":       f"{df_filtered[col].mean():.3f}",
        "Std Dev":    f"{df_filtered[col].std():.3f}",
        "Skewness":   f"{df_filtered[col].skew():.3f}",
    })
st.dataframe(pd.DataFrame(quality_rows), use_container_width=True, hide_index=True)
