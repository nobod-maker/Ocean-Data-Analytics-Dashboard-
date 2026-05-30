"""
Ocean Data Synthetic Generator
================================
Generates realistic ocean sensor data for:
  - Bay of Bengal  (Buoys: BOB-01 to BOB-04)
  - Arabian Sea    (Buoys: AS-01  to AS-03)
  - Indian Ocean   (Buoys: IO-01  to IO-03)

Period  : 2020-01-01 to 2024-12-31 (5 years, daily readings per buoy)
Outputs : data/raw/ocean_data.csv
          data/ocean_analytics.db  (SQLite)
"""

import numpy as np
import pandas as pd
import sqlite3
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

np.random.seed(42)

# ---------------------------------------------------------------------------
# Buoy Configuration
# ---------------------------------------------------------------------------
BUOYS = {
    "BOB-01": {"region": "Bay of Bengal", "lat": 13.08, "lon": 80.27},
    "BOB-02": {"region": "Bay of Bengal", "lat": 15.50, "lon": 82.00},
    "BOB-03": {"region": "Bay of Bengal", "lat": 10.00, "lon": 79.50},
    "BOB-04": {"region": "Bay of Bengal", "lat": 18.00, "lon": 85.00},
    "AS-01":  {"region": "Arabian Sea",   "lat": 14.50, "lon": 72.80},
    "AS-02":  {"region": "Arabian Sea",   "lat": 17.00, "lon": 70.00},
    "AS-03":  {"region": "Arabian Sea",   "lat": 20.00, "lon": 65.00},
    "IO-01":  {"region": "Indian Ocean",  "lat":  5.00, "lon": 73.00},
    "IO-02":  {"region": "Indian Ocean",  "lat":  0.00, "lon": 76.00},
    "IO-03":  {"region": "Indian Ocean",  "lat": -5.00, "lon": 74.00},
}

# Regional base parameters
REGION_PARAMS = {
    "Bay of Bengal": {
        "sst_base": 28.5, "sst_amp": 2.5, "sst_phase": 0,
        "sal_base": 32.5, "sal_std": 0.8,
        "wave_base": 1.8, "wave_amp": 0.9,
        "cur_base": 0.50, "cur_std": 0.20,
    },
    "Arabian Sea": {
        "sst_base": 27.5, "sst_amp": 2.0, "sst_phase": 1,
        "sal_base": 36.0, "sal_std": 0.5,
        "wave_base": 1.5, "wave_amp": 0.7,
        "cur_base": 0.60, "cur_std": 0.25,
    },
    "Indian Ocean": {
        "sst_base": 27.0, "sst_amp": 1.5, "sst_phase": 2,
        "sal_base": 34.5, "sal_std": 0.6,
        "wave_base": 1.2, "wave_amp": 0.5,
        "cur_base": 0.40, "cur_std": 0.15,
    },
}


def _seasonal_sst(doy: np.ndarray, params: dict) -> np.ndarray:
    """Return SST with realistic seasonal oscillation."""
    phase_offset = params["sst_phase"] * (2 * np.pi / 3)
    return (
        params["sst_base"]
        + params["sst_amp"] * np.sin(2 * np.pi * doy / 365 + phase_offset)
        + np.random.normal(0, 0.3, size=len(doy))
    )


def _seasonal_wave(doy: np.ndarray, params: dict) -> np.ndarray:
    wave = (
        params["wave_base"]
        + params["wave_amp"] * np.abs(np.sin(2 * np.pi * doy / 365 + 1.0))
        + np.random.normal(0, 0.15, size=len(doy))
    )
    return np.clip(wave, 0.1, 8.0)


def _inject_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Seed realistic anomalies: spikes, sensor drift, storm bursts."""
    df["is_anomaly"] = False
    df["anomaly_type"] = None

    n = len(df)
    rng = np.random.default_rng(7)

    # 1. Random temperature spikes (~3 % of data)
    spike_idx = rng.choice(n, size=int(0.03 * n), replace=False)
    spike_dir = rng.choice([-1, 1], size=len(spike_idx))
    df.loc[spike_idx, "sst"] += spike_dir * rng.uniform(2.5, 5.0, size=len(spike_idx))
    df.loc[spike_idx, "is_anomaly"] = True
    df.loc[spike_idx, "anomaly_type"] = "spike"

    # 2. Sensor drift — 5 sustained windows of 7-14 days
    for _ in range(5):
        start = rng.integers(0, n - 14)
        length = rng.integers(7, 15)
        end = min(start + length, n)
        drift = rng.uniform(1.5, 3.0)
        df.loc[start:end, "sst"] += drift
        df.loc[start:end, "salinity"] += rng.uniform(0.5, 1.5)
        df.loc[start:end, "is_anomaly"] = True
        df.loc[start:end, "anomaly_type"] = "drift"

    # 3. Storm events — wave height spikes (~1 % of data)
    storm_idx = rng.choice(n, size=int(0.01 * n), replace=False)
    df.loc[storm_idx, "wave_height"] += rng.uniform(2.0, 4.0, size=len(storm_idx))
    df.loc[storm_idx, "is_anomaly"] = True
    # Don't overwrite drift with storm
    no_anomaly_mask = df.loc[storm_idx, "anomaly_type"].isna()
    df.loc[storm_idx[no_anomaly_mask.values], "anomaly_type"] = "storm"

    # 4. Sensor failure — set a few readings to NaN then flag
    fail_idx = rng.choice(n, size=int(0.005 * n), replace=False)
    df.loc[fail_idx, "sst"] = np.nan
    df.loc[fail_idx, "salinity"] = np.nan
    df.loc[fail_idx, "is_anomaly"] = True
    df.loc[fail_idx, "anomaly_type"] = "sensor_failure"

    return df


def generate() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    records = []

    for buoy_id, buoy_info in BUOYS.items():
        region = buoy_info["region"]
        params = REGION_PARAMS[region]
        n = len(dates)
        doy = dates.day_of_year.to_numpy().astype(float)

        # Add per-buoy tiny lat/lon jitter so heatmap looks richer
        lat_jitter = np.random.normal(0, 0.05, n)
        lon_jitter = np.random.normal(0, 0.05, n)

        sst        = _seasonal_sst(doy, params)
        salinity   = np.random.normal(params["sal_base"], params["sal_std"], n)
        wave_height= _seasonal_wave(doy, params)
        cur_speed  = np.clip(
            np.random.normal(params["cur_base"], params["cur_std"], n), 0.01, 3.0
        )

        for i, date in enumerate(dates):
            records.append({
                "date":          date.strftime("%Y-%m-%d"),
                "buoy_id":       buoy_id,
                "region":        region,
                "latitude":      round(buoy_info["lat"] + lat_jitter[i], 4),
                "longitude":     round(buoy_info["lon"] + lon_jitter[i], 4),
                "sst":           round(float(sst[i]), 3),
                "salinity":      round(float(salinity[i]), 3),
                "wave_height":   round(float(wave_height[i]), 3),
                "current_speed": round(float(cur_speed[i]), 3),
                "is_anomaly":    False,
                "anomaly_type":  None,
            })

    df = pd.DataFrame(records)
    df = _inject_anomalies(df)

    # Fill sensor-failure NaNs with region mean for downstream processing
    for col in ["sst", "salinity"]:
        region_means = df.groupby("region")[col].transform("mean")
        df[col] = df[col].fillna(region_means)

    df["sst"]          = df["sst"].round(3)
    df["salinity"]     = df["salinity"].round(3)
    df["wave_height"]  = df["wave_height"].clip(0.1, 9.0).round(3)
    df["current_speed"]= df["current_speed"].clip(0.01, 3.0).round(3)
    df["is_anomaly"]   = df["is_anomaly"].astype(int)

    return df


def save_to_csv(df: pd.DataFrame):
    raw_dir = os.path.join(ROOT, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, "ocean_data.csv")
    df.to_csv(path, index=False)
    print(f"[OK] CSV saved -> {path}  ({len(df):,} rows)")


def save_to_sqlite(df: pd.DataFrame):
    db_path = os.path.join(ROOT, "data", "ocean_analytics.db")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)

    # Main readings table
    df.to_sql("sensor_readings", conn, if_exists="replace", index=False)

    # Buoy status table
    buoy_rows = []
    for buoy_id, group in df.groupby("buoy_id"):
        total     = len(group)
        anomalies = int(group["is_anomaly"].sum())
        rate      = anomalies / total
        status    = "failure" if rate > 0.08 else ("warning" if rate > 0.04 else "healthy")
        buoy_rows.append({
            "buoy_id":        buoy_id,
            "region":         group["region"].iloc[0],
            "latitude":       float(group["latitude"].mean()),
            "longitude":      float(group["longitude"].mean()),
            "status":         status,
            "last_reading":   group["date"].max(),
            "battery_level":  round(float(np.random.uniform(55, 99)), 1),
            "signal_strength":round(float(np.random.uniform(60, 100)), 1),
            "total_readings": total,
            "anomaly_count":  anomalies,
        })
    pd.DataFrame(buoy_rows).to_sql("buoy_status", conn, if_exists="replace", index=False)

    conn.commit()
    conn.close()
    print(f"[OK] SQLite saved -> {db_path}")


if __name__ == "__main__":
    print("Generating synthetic ocean dataset ...")
    df = generate()
    save_to_csv(df)
    save_to_sqlite(df)
    print(f"\nDataset summary:")
    print(f"  Rows      : {len(df):,}")
    print(f"  Buoys     : {df['buoy_id'].nunique()}")
    print(f"  Regions   : {df['region'].nunique()}")
    print(f"  Date range: {df['date'].min()} -> {df['date'].max()}")
    print(f"  Anomalies : {df['is_anomaly'].sum():,} ({df['is_anomaly'].mean()*100:.1f}%)")
    print("\nDone.")
