import os
from typing import Optional
import pandas as pd
import numpy as np


def create_sample_data(days: int = 400, seed: int = 42) -> pd.DataFrame:
    """Create a simple synthetic dataset for demo or testing.

    The format mirrors the expected CSV: columns for City, Date, AQI and
    a few pollutant columns. This helps the project run when a real CSV
    is not available.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2018-01-01")
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    cities = ["Delhi", "Mumbai"]
    for city in cities:
        base = 150 if city == "Delhi" else 80
        for d in dates:
            aqi = float(max(10, int(base + rng.normal(0, 25))))
            rows.append({
                "City": city,
                "Date": d.strftime("%Y-%m-%d"),
                "AQI": aqi,
                "PM2.5": float(max(1, rng.normal(100, 20))),
                "PM10": float(max(1, rng.normal(150, 40))),
                "NO2": float(max(0, rng.normal(40, 10))),
                "SO2": float(max(0, rng.normal(10, 3))),
                "CO": float(max(0.1, rng.normal(1.0, 0.2))),
                "O3": float(max(1, rng.normal(30, 8)))
            })
    return pd.DataFrame(rows)


def load_data(csv_path: Optional[str] = None) -> pd.DataFrame:
    """Load dataset from CSV. If CSV missing, return synthetic sample data.

    This function is intentionally simple: it reads the CSV (if present),
    parses dates, and returns a DataFrame sorted by City and Date.
    """
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = create_sample_data()

    if "Date" not in df.columns:
        raise ValueError("Input data must have a 'Date' column")

    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Simple preprocessing steps:
    - normalize Date
    - drop exact duplicates (City+Date)
    - forward/backward fill pollutant numeric columns per city
    - drop rows without AQI (target)
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.drop_duplicates(subset=["City", "Date"]).sort_values(["City", "Date"]).reset_index(drop=True)

    # Identify numeric pollutant columns (exclude City/Date/AQI)
    pollutant_cols = [c for c in df.columns if c not in ("City", "Date", "AQI", "AQI_Bucket") and pd.api.types.is_numeric_dtype(df[c])]

    # Fill missing pollutant values per city using simple forward/backward fill
    for city, group in df.groupby("City"):
        idx = group.index
        df.loc[idx, pollutant_cols] = group[pollutant_cols].ffill().bfill()

    # Remove rows where AQI (the target) is missing
    df = df.dropna(subset=["AQI"]).reset_index(drop=True)
    return df
