"""
Data Loader — checks DB, triggers generation if missing, returns clean DataFrame.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
from src.database import db_exists, load_all_readings


def ensure_data() -> None:
    """Generate synthetic data + populate DB if not already present."""
    if not db_exists():
        print("[data_loader] Database not found — generating synthetic data …")
        from data.generate_data import generate, save_to_csv, save_to_sqlite
        df = generate()
        save_to_csv(df)
        save_to_sqlite(df)
        print("[data_loader] Data generation complete.")


def load_data() -> pd.DataFrame:
    """
    Load the full sensor readings DataFrame from SQLite.
    Triggers data generation on first run.
    """
    ensure_data()
    df = load_all_readings()
    return df
