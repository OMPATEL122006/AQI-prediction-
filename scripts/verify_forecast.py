"""Verify forecasts using the saved project model (no training).
This script loads the model, encoder, and feature_columns saved by `scripts/train.py` and
runs a 7-day forecast for the city with the most data in the CSV (or sample data if CSV is absent).

Usage:
    python scripts/verify_forecast.py
"""
import os
import joblib
import sys
import os
# ensure project root on path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from src.data import load_data, preprocess
from src.model import recursive_forecast

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "aqi_model.joblib")
ENC_PATH = os.path.join(MODEL_DIR, "city_encoder.joblib")
FEATURE_COLS_PATH = os.path.join(MODEL_DIR, "feature_columns.joblib")
DATA_PATH = "data/india_aqi_daily_2015_2020.csv"

if not os.path.exists(MODEL_PATH) or not os.path.exists(ENC_PATH):
    raise SystemExit("Saved model or encoder not found. Please run scripts/train.py first using the project CSV.")

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENC_PATH)
feature_columns = None
if os.path.exists(FEATURE_COLS_PATH):
    feature_columns = joblib.load(FEATURE_COLS_PATH)

# load real data if available (load_data will fall back to sample if missing)
df = load_data(DATA_PATH)
df = preprocess(df)

# choose city with most records
city_counts = df["City"].value_counts()
if city_counts.empty:
    raise SystemExit("No city data available in the dataset.")
city = city_counts.idxmax()
print(f"Selected city for verification: {city}")

preds = recursive_forecast(df, city, model, encoder, days=7, lags=15, feature_columns=feature_columns)
print("7-day predictions:")
print(preds.to_string(index=False))
