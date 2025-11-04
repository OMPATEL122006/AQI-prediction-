import os
import streamlit as st
import pandas as pd
import joblib
import subprocess
import altair as alt
from src.data import load_data, preprocess
from src.features import build_features
from src.model import recursive_forecast

MODEL_PATH = "models/aqi_model.joblib"
ENC_PATH = "models/city_encoder.joblib"
DATA_PATH = "data/india_aqi_daily_2015_2020.csv"

st.title("AQI — 7 Day Forecast")

# Load data
df = load_data(DATA_PATH)
df = preprocess(df)

cities = sorted(df['City'].unique().tolist())
city = st.selectbox("Select city", cities)

# Load model (train if missing)
if not os.path.exists(MODEL_PATH) or not os.path.exists(ENC_PATH):
    st.warning("Model or encoder not found — training a demo model. This may take a moment.")
    try:
        subprocess.run(["python", "scripts/train.py", "--data", DATA_PATH, "--out", MODEL_PATH], check=True)
    except Exception as e:
        st.error(f"Auto-training failed: {e}")

try:
    model = joblib.load(MODEL_PATH)
    city_encoder = joblib.load(ENC_PATH)
    # load feature columns if present so forecasts use the same ordering as training
    FEATURE_COLS_PATH = os.path.join(os.path.dirname(MODEL_PATH), "feature_columns.joblib")
    feature_columns = None
    if os.path.exists(FEATURE_COLS_PATH):
        try:
            feature_columns = joblib.load(FEATURE_COLS_PATH)
        except Exception:
            feature_columns = None
except Exception as e:
    st.error(f"Failed to load model or encoder: {e}")
    st.stop()

# removed sidebar model label to keep the UI cleaner (no model info on left panel)

# Show recent actuals
city_df = df[df['City'] == city].sort_values('Date')
last_15 = city_df.tail(15)[['Date', 'AQI']].copy()

# Forecast
# Use a small pollutant noise by default to avoid identical flat forecasts when pollutant inputs are constant.
preds = recursive_forecast(df, city, model, city_encoder, days=7, lags=15, feature_columns=feature_columns, pollutant_noise=0.02, rng_seed=42)

# Combine for plotting (build parts separately to avoid accidental hidden characters)
last_15_plot = last_15.rename(columns={"AQI": "value"}).assign(type="actual")
preds_plot = preds.rename(columns={"Predicted_AQI": "value"}).assign(type="predicted")
plot_df = pd.concat([last_15_plot, preds_plot], ignore_index=True)

chart = alt.Chart(plot_df).mark_line(point=True).encode(
    x='Date:T',
    y='value:Q',
    color='type:N'
).properties(width=700, height=400)

st.altair_chart(chart, use_container_width=True)

st.subheader("Predictions")
st.dataframe(preds)
