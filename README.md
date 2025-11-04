# Air Quality Index (AQI) Prediction — 2015–2020

This project predicts the next 7 days of AQI for a selected Indian city using historical daily pollutant/AQI data from 2015–2020.

Overview

- Input: `data/india_aqi_daily_2015_2020.csv` (daily records per city)
- Output: 7-day AQI forecast per city shown in a Streamlit dashboard, plus CSV export

Quick start

1. Create a Python environment and install requirements:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Put your CSV in `data/india_aqi_daily_2015_2020.csv`. If missing, the project will generate a small sample dataset for demo.

3. Train the model (optional — a demo model will be trained automatically if not present):

```powershell
python scripts\train.py --data data\india_aqi_daily_2015_2020.csv --out models\aqi_model.joblib
```

4. Run the Streamlit app:

```powershell
streamlit run app.py
```

Project layout

- `src/` — core modules: data loading, feature engineering, model training, utils
- `scripts/train.py` — training CLI
- `app.py` — Streamlit app
- `requirements.txt` — Python dependencies
- `tests/` — small unit test(s)

Notes

- The pipeline creates lag features (last 15 days), a same-day last-year feature, rolling mean/std, and time features.
- Model: XGBoost regressor by default (falls back to scikit-learn if xgboost isn't available).
- The project includes a small test that runs using synthesized sample data if the real CSV is not present.

Refer to the source files for detailed implementation and code-level documentation.
