import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Optional, List


def build_features(df: pd.DataFrame, lags: int = 15, fit_encoder: bool = False) -> Tuple[pd.DataFrame, LabelEncoder, List[str]]:
    """Build a compact set of features for modeling.

    Features created:
    - AQI_lag_1 ... AQI_lag_{lags}: previous days' AQI values
    - AQI_roll_mean_7, AQI_roll_std_7: rolling stats
    - Month, DayOfYear, Year: simple time features
    - City_enc: numeric encoding of City
    - pollutant columns are kept as-is (PM2.5, PM10, NO2, ...)

    Returns: (features_df, encoder, feature_columns)
    """
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()

    # Create lag features (for each city separately)
    for lag in range(1, lags + 1):
        df[f"AQI_lag_{lag}"] = df.groupby("City")["AQI"].shift(lag)

    # Rolling stats over past 7 days
    df["AQI_roll_mean_7"] = df.groupby("City")["AQI"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["AQI_roll_std_7"] = df.groupby("City")["AQI"].transform(lambda s: s.rolling(7, min_periods=1).std().fillna(0))

    # Time features
    df["Month"] = df["Date"].dt.month
    df["DayOfYear"] = df["Date"].dt.dayofyear
    df["Year"] = df["Date"].dt.year

    # Encode cities
    encoder = LabelEncoder() if fit_encoder else LabelEncoder()
    encoder.fit(df["City"])
    df["City_enc"] = encoder.transform(df["City"])

    # Identify pollutant columns (numeric columns besides AQI)
    pollutant_cols = [c for c in df.columns if c not in ("City", "Date", "AQI", "AQI_Bucket") and pd.api.types.is_numeric_dtype(df[c]) and not c.startswith("AQI_") and c not in ("AQI_roll_mean_7", "AQI_roll_std_7")]

    # Feature column order (important to keep consistent between train and predict)
    lag_cols = [f"AQI_lag_{i}" for i in range(1, lags + 1)]
    feature_columns = lag_cols + ["AQI_roll_mean_7", "AQI_roll_std_7", "Month", "DayOfYear", "Year", "City_enc"] + pollutant_cols

    # Return all feature columns plus AQI (target) and identifiers
    out_df = df[feature_columns + ["AQI", "City", "Date" ]].copy()
    return out_df, encoder, feature_columns
