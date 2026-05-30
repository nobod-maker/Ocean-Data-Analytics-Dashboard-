"""
Anomaly Detection — dual approach: Z-Score + Isolation Forest.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


FEATURES = ["sst", "salinity", "wave_height", "current_speed"]
Z_THRESHOLD = 2.0


def zscore_detection(df: pd.DataFrame, variable: str = "sst") -> pd.DataFrame:
    """
    Flag rows where |z-score| > Z_THRESHOLD (default 2σ).
    Computed per region so each region has its own baseline.
    Returns df with added columns: z_score, z_anomaly.
    """
    df = df.copy()
    df["z_score"]  = np.nan
    df["z_anomaly"] = False

    for region, group in df.groupby("region"):
        mu  = group[variable].mean()
        sig = group[variable].std()
        if sig == 0:
            continue
        z = (group[variable] - mu) / sig
        df.loc[group.index, "z_score"]   = z.round(3)
        df.loc[group.index, "z_anomaly"] = z.abs() > Z_THRESHOLD

    return df


def isolation_forest_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multivariate anomaly detection using Isolation Forest on
    [sst, salinity, wave_height, current_speed].
    Returns df with added column: if_anomaly (bool).
    """
    df = df.copy()
    df["if_anomaly"] = False

    scaler = StandardScaler()
    X      = df[FEATURES].copy().fillna(df[FEATURES].mean())
    X_sc   = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators  = 200,
        contamination = 0.05,
        random_state  = 42,
        n_jobs        = -1,
    )
    preds = iso.fit_predict(X_sc)
    df["if_anomaly"] = (preds == -1)
    df["if_score"]   = -iso.score_samples(X_sc).round(4)   # higher = more anomalous

    return df


def classify_anomaly(row) -> str:
    """
    Map a flagged row to a human-readable anomaly category.
    Priority: known seeded type > z-score spike > IF multivariate.
    """
    if pd.notna(row.get("anomaly_type")) and row["anomaly_type"] not in (None, ""):
        return str(row["anomaly_type"]).replace("_", " ").title()
    if row.get("z_anomaly"):
        return "SST Spike" if row.get("z_score", 0) > 0 else "SST Drop"
    if row.get("if_anomaly"):
        return "Multivariate Anomaly"
    return "Normal"


def run_full_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run both detectors, merge results, classify each flagged row.
    Returns enriched DataFrame.
    """
    df = zscore_detection(df, variable="sst")
    df = isolation_forest_detection(df)

    df["detected_anomaly"] = df["z_anomaly"] | df["if_anomaly"]
    df["anomaly_class"]    = df.apply(classify_anomaly, axis=1)

    return df


def anomaly_summary(df: pd.DataFrame) -> dict:
    """Return high-level anomaly statistics for KPI cards."""
    total         = len(df)
    z_count       = int(df["z_anomaly"].sum())
    if_count      = int(df["if_anomaly"].sum())
    combined      = int(df["detected_anomaly"].sum())
    by_type       = df[df["detected_anomaly"]]["anomaly_class"].value_counts().to_dict()
    by_region     = df[df["detected_anomaly"]]["region"].value_counts().to_dict()

    return {
        "total_records":     total,
        "z_score_anomalies": z_count,
        "if_anomalies":      if_count,
        "combined_anomalies":combined,
        "anomaly_rate_pct":  round(combined / total * 100, 2),
        "by_type":           by_type,
        "by_region":         by_region,
    }
