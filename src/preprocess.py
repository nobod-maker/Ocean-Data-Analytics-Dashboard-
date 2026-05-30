"""
Preprocessing — cleaning, feature engineering, aggregations.
"""
import pandas as pd
import numpy as np


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
      1. Parse dates, add time-based features
      2. Drop exact duplicates
      3. Clip outlier values to physical bounds
      4. Add Season, MonthName columns
      5. Normalise variable names
    """
    df = df.copy()

    # ── Date parsing ──────────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["year"]       = df["date"].dt.year
    df["month"]      = df["date"].dt.month
    df["day_of_year"]= df["date"].dt.day_of_year
    df["month_name"] = df["date"].dt.strftime("%b")
    df["year_month"] = df["date"].dt.to_period("M").astype(str)

    # ── Season classification (Northern Hemisphere / Bay of Bengal context) ──
    def _season(month: int) -> str:
        if month in (12, 1, 2):
            return "Winter"
        elif month in (3, 4, 5):
            return "Pre-Monsoon"
        elif month in (6, 7, 8, 9):
            return "Monsoon"
        else:
            return "Post-Monsoon"

    df["season"] = df["month"].apply(_season)

    # ── Physical bounds clipping ──────────────────────────────────────────────
    df["sst"]           = df["sst"].clip(10.0, 38.0)
    df["salinity"]      = df["salinity"].clip(28.0, 42.0)
    df["wave_height"]   = df["wave_height"].clip(0.0, 15.0)
    df["current_speed"] = df["current_speed"].clip(0.0, 5.0)

    # ── Drop exact duplicates ─────────────────────────────────────────────────
    df.drop_duplicates(subset=["date", "buoy_id"], keep="first", inplace=True)

    return df


def monthly_aggregation(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean of all numeric variables, per region."""
    agg = (
        df.groupby(["year_month", "region", "year", "month"])
        .agg(
            sst           = ("sst",           "mean"),
            salinity      = ("salinity",      "mean"),
            wave_height   = ("wave_height",   "mean"),
            current_speed = ("current_speed", "mean"),
            anomaly_count = ("is_anomaly",    "sum"),
            record_count  = ("sst",           "count"),
        )
        .reset_index()
    )
    agg["date"] = pd.to_datetime(agg["year_month"])
    return agg.sort_values("date")


def regional_aggregation(df: pd.DataFrame) -> pd.DataFrame:
    """Overall mean per region for KPI comparisons."""
    return (
        df.groupby("region")
        .agg(
            avg_sst           = ("sst",           "mean"),
            avg_salinity      = ("salinity",      "mean"),
            avg_wave_height   = ("wave_height",   "mean"),
            avg_current_speed = ("current_speed", "mean"),
            total_records     = ("sst",           "count"),
            anomaly_count     = ("is_anomaly",    "sum"),
        )
        .reset_index()
    )


def seasonal_aggregation(df: pd.DataFrame) -> pd.DataFrame:
    """Mean SST per season per region."""
    season_order = ["Pre-Monsoon", "Monsoon", "Post-Monsoon", "Winter"]
    agg = (
        df.groupby(["season", "region"])["sst"]
        .mean()
        .reset_index()
        .rename(columns={"sst": "avg_sst"})
    )
    agg["season"] = pd.Categorical(agg["season"], categories=season_order, ordered=True)
    return agg.sort_values("season")
