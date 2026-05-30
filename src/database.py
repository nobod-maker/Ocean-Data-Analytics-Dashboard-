"""
Database layer — SQLite interface for Ocean Analytics Dashboard.
"""
import os
import sqlite3
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "ocean_analytics.db")


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def db_exists() -> bool:
    if not os.path.exists(DB_PATH):
        return False
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='sensor_readings'")
    result = cur.fetchone()
    conn.close()
    return result is not None


def load_all_readings() -> pd.DataFrame:
    conn = get_connection()
    df   = pd.read_sql("SELECT * FROM sensor_readings ORDER BY date, buoy_id", conn)
    conn.close()
    df["date"]       = pd.to_datetime(df["date"])
    df["is_anomaly"] = df["is_anomaly"].astype(bool)
    return df


def load_buoy_status() -> pd.DataFrame:
    conn = get_connection()
    df   = pd.read_sql("SELECT * FROM buoy_status", conn)
    conn.close()
    return df


def simulate_new_readings(n: int = 10) -> pd.DataFrame:
    """
    Simulate `n` new sensor readings arriving right now.
    Used for the real-time monitoring page.
    """
    conn = get_connection()
    buoys_df = pd.read_sql("SELECT * FROM buoy_status", conn)
    readings = pd.read_sql(
        "SELECT * FROM sensor_readings ORDER BY date DESC LIMIT 100", conn
    )
    conn.close()

    if buoys_df.empty or readings.empty:
        return pd.DataFrame()

    rng  = np.random.default_rng()
    rows = []
    now  = pd.Timestamp.now().floor("min")

    for _, buoy in buoys_df.iterrows():
        last = readings[readings["buoy_id"] == buoy["buoy_id"]]
        if last.empty:
            continue
        last_row = last.iloc[0]

        sst_noise = rng.normal(0, 0.15)
        sal_noise = rng.normal(0, 0.05)
        wav_noise = rng.normal(0, 0.08)
        cur_noise = rng.normal(0, 0.03)

        # Rarely inject a fresh spike
        is_anomaly   = rng.random() < 0.04
        anomaly_type = "spike" if is_anomaly else None
        spike        = rng.uniform(2.5, 4.5) * rng.choice([-1, 1]) if is_anomaly else 0

        rows.append({
            "date":          now.strftime("%Y-%m-%d %H:%M"),
            "buoy_id":       buoy["buoy_id"],
            "region":        buoy["region"],
            "latitude":      round(float(buoy["latitude"]) + rng.normal(0, 0.01), 4),
            "longitude":     round(float(buoy["longitude"]) + rng.normal(0, 0.01), 4),
            "sst":           round(float(last_row["sst"]) + sst_noise + spike, 3),
            "salinity":      round(float(last_row["salinity"]) + sal_noise, 3),
            "wave_height":   round(max(0.1, float(last_row["wave_height"]) + wav_noise), 3),
            "current_speed": round(max(0.01, float(last_row["current_speed"]) + cur_noise), 3),
            "is_anomaly":    int(is_anomaly),
            "anomaly_type":  anomaly_type,
        })

    return pd.DataFrame(rows)
