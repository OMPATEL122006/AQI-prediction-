
"""Simple training script for the AQI model.
Usage:
    python scripts/train.py --data data/india_aqi_daily_2015_2020.csv --out models/aqi_model.joblib
"""
import argparse
import os
import joblib
import pandas as pd
import sys
import numpy as np

# Ensure project root is on sys.path so `from src...` imports work when the
# script is executed from the `scripts/` directory or by Streamlit.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data import load_data, preprocess
from src.features import build_features
from src.model import train_model, save_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/india_aqi_daily_2015_2020.csv")
    p.add_argument("--out", default="models/aqi_model.joblib")
    args = p.parse_args()

    df = load_data(args.data)
    df = preprocess(df)
    # Build features. The function returns a DataFrame, an encoder and the feature column order.
    Xy, encoder, feature_columns = build_features(df, lags=15, fit_encoder=True)
    # Require lag columns to be present (drop the early rows without full lag history)
    lag_cols = [f"AQI_lag_{i}" for i in range(1, 16)]
    Xy = Xy.dropna(subset=lag_cols)

    y = Xy["AQI"].copy()
    X = Xy.drop(columns=["AQI", "City", "Date"])

    # quick time-based split: train on earlier 80%, test on last 20% by date
    Xy["Date"] = Xy["Date"]
    cut = Xy["Date"].quantile(0.8)
    X_train = X[Xy["Date"] <= cut]
    y_train = y[Xy["Date"] <= cut]
    X_test = X[Xy["Date"] > cut]
    y_test = y[Xy["Date"] > cut]

    model = train_model(X_train, y_train)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_model(model, args.out)
    # save feature columns order so inference can build consistent feature vectors
    joblib.dump(feature_columns, os.path.join(os.path.dirname(args.out), "feature_columns.joblib"))
    # save encoder
    joblib.dump(encoder, os.path.join(os.path.dirname(args.out), "city_encoder.joblib"))

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    # some sklearn versions do not support the `squared` argument; compute RMSE manually
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"Trained model saved to {args.out}")
    print(f"Test MAE: {mae:.3f}, RMSE: {rmse:.3f}, R2: {r2:.3f}")


if __name__ == "__main__":
    main()
