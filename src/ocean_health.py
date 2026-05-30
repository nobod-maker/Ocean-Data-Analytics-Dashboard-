"""
Ocean Health Index — composite score (0–100) per region.

Formula
-------
  score = SST_normality × 0.35
        + Salinity_normality × 0.30
        + Wave_normality × 0.20
        + Current_normality × 0.15

Each normality component = 100 × (1 − clipped_anomaly_rate)
where anomaly_rate is fraction of readings outside 2σ band.
"""
import pandas as pd
import numpy as np


# Reference ranges (healthy ocean bands)
REFERENCE = {
    "sst":           (24.0, 32.0),
    "salinity":      (30.0, 38.0),
    "wave_height":   (0.1,  4.0),
    "current_speed": (0.05, 1.5),
}

WEIGHTS = {
    "sst":           0.35,
    "salinity":      0.30,
    "wave_height":   0.20,
    "current_speed": 0.15,
}


def _variable_normality(series: pd.Series, low: float, high: float) -> float:
    """Fraction of values within healthy band [low, high]."""
    in_range = ((series >= low) & (series <= high)).mean()
    return float(np.clip(in_range * 100, 0, 100))


def compute_ocean_health(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Ocean Health Index per region.
    Returns DataFrame with columns:
      region, sst_score, salinity_score, wave_score, current_score,
      health_index, grade, status_label
    """
    rows = []
    for region, grp in df.groupby("region"):
        sst_sc  = _variable_normality(grp["sst"],           *REFERENCE["sst"])
        sal_sc  = _variable_normality(grp["salinity"],      *REFERENCE["salinity"])
        wav_sc  = _variable_normality(grp["wave_height"],   *REFERENCE["wave_height"])
        cur_sc  = _variable_normality(grp["current_speed"], *REFERENCE["current_speed"])

        index = (
            sst_sc  * WEIGHTS["sst"]
            + sal_sc  * WEIGHTS["salinity"]
            + wav_sc  * WEIGHTS["wave_height"]
            + cur_sc  * WEIGHTS["current_speed"]
        )

        index = round(float(index), 1)

        if index >= 90:
            grade, label = "A", "Excellent"
        elif index >= 75:
            grade, label = "B", "Good"
        elif index >= 60:
            grade, label = "C", "Fair"
        elif index >= 40:
            grade, label = "D", "Poor"
        else:
            grade, label = "F", "Critical"

        rows.append({
            "region":        region,
            "sst_score":     round(sst_sc, 1),
            "salinity_score":round(sal_sc, 1),
            "wave_score":    round(wav_sc, 1),
            "current_score": round(cur_sc, 1),
            "health_index":  index,
            "grade":         grade,
            "status_label":  label,
        })

    return pd.DataFrame(rows)


def overall_health(df: pd.DataFrame) -> dict:
    """
    Overall fleet health: weighted average across all regions.
    Returns dict with index, grade, label and per-region breakdown.
    """
    health_df = compute_ocean_health(df)
    overall   = round(health_df["health_index"].mean(), 1)

    if overall >= 90:
        grade, label = "A", "Excellent"
    elif overall >= 75:
        grade, label = "B", "Good"
    elif overall >= 60:
        grade, label = "C", "Fair"
    elif overall >= 40:
        grade, label = "D", "Poor"
    else:
        grade, label = "F", "Critical"

    return {
        "index":      overall,
        "grade":      grade,
        "label":      label,
        "per_region": health_df.set_index("region")["health_index"].to_dict(),
    }
