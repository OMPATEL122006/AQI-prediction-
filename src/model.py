import os
from typing import Tuple, Optional, List
import joblib
import numpy as np
import pandas as pd


from sklearn.ensemble import HistGradientBoostingRegressor


def get_default_model(random_state: int = 42):
    """Return a simple tree-based regressor (scikit-learn) for AQI prediction.

    We pick HistGradientBoostingRegressor because it is simple to use and
    doesn't require extra installation steps. Newcomers can change this
    to another estimator if desired.
    """
    return HistGradientBoostingRegressor(max_iter=200, random_state=random_state)


def train_model(X: pd.DataFrame, y: pd.Series):
    model = get_default_model()
    model.fit(X, y)
    return model


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)


def make_feature_row_from_history(history: pd.DataFrame, target_date: pd.Timestamp, city: str, lags: int = 15) -> pd.DataFrame:
    """Create a single-row feature DataFrame for the target_date using `history`.

    This function is short and easy to follow: it reads the last `lags`
    AQI values for the city, computes a 7-day rolling mean/std and time
    features, and copies the most recent pollutant measurements.
    """
    history = history.copy()
    history = history.sort_values("Date")

    # find the last row for this city (used for pollutant values)
    city_hist = history[history["City"] == city]
    if city_hist.empty:
        # No history for city: return a row of NaNs (caller should handle this)
        return pd.DataFrame([{}])

    last_row = city_hist.iloc[-1]

    row = {}
    # lags: most recent AQI values
    for i in range(1, lags + 1):
        if len(city_hist) >= i:
            row[f"AQI_lag_{i}"] = float(city_hist.iloc[-i]["AQI"])
        else:
            row[f"AQI_lag_{i}"] = np.nan

    # rolling stats over the last 7 AQI values
    last7 = city_hist.tail(7)["AQI"]
    row["AQI_roll_mean_7"] = float(last7.mean()) if len(last7) > 0 else np.nan
    row["AQI_roll_std_7"] = float(last7.std()) if len(last7) > 1 else 0.0

    # time features for the prediction date
    row["Month"] = int(target_date.month)
    row["DayOfYear"] = int(target_date.dayofyear)
    row["Year"] = int(target_date.year)

    # copy recent pollutant values (these columns are taken as-is)
    pollutant_cols = [c for c in history.columns if c not in ("City", "Date", "AQI", "AQI_Bucket") and pd.api.types.is_numeric_dtype(history[c]) and not c.startswith("AQI_")]
    for c in pollutant_cols:
        row[c] = float(last_row[c]) if pd.notna(last_row[c]) else np.nan

    return pd.DataFrame([row])


def recursive_forecast(full_history: pd.DataFrame, city: str, model, city_encoder, days: int = 7, lags: int = 15, feature_columns: List[str] = None, pollutant_noise: float = 0.0, rng_seed: int = None) -> pd.DataFrame:
    """Generate `days` forecasts for `city` using `model` and `full_history` DataFrame.
    full_history must include Date, City, AQI and pollutant cols.
    Returns a DataFrame with Date, Predicted_AQI.
    """
    hist = full_history.copy()
    hist["Date"] = pd.to_datetime(hist["Date"]).dt.normalize()
    last_date = hist[hist["City"] == city]["Date"].max()

    preds = []
    rng = np.random.default_rng(rng_seed)
    for d in range(1, days + 1):
        target_date = last_date + pd.Timedelta(days=d)
        feat_row = make_feature_row_from_history(hist, target_date, city, lags=lags)
        # set City_enc
        feat_row["City_enc"] = city_encoder.transform([city])[0]
        # order columns to match training — model expects numeric array; ensure all columns present
        # drop AQI if present
        if "AQI" in feat_row.columns:
            feat_row = feat_row.drop(columns=["AQI"])
        # Determine the model's expected feature names (if available).
        model_expected = None
        try:
            booster = getattr(model, "get_booster", None)
            if booster is not None:
                b = model.get_booster()
                fn = getattr(b, "feature_names", None)
                if fn:
                    model_expected = list(fn)
        except Exception:
            model_expected = None

        if model_expected is None:
            fn = getattr(model, "feature_names_in_", None)
            if fn is not None:
                model_expected = list(fn)

        # Decide final target columns order:
        # - If the model exposes expected names, use them (this avoids xgboost errors).
        # - Otherwise, fall back to feature_columns provided by the caller.
        if model_expected is not None:
            target_cols = model_expected
        elif feature_columns is not None:
            target_cols = feature_columns
        else:
            target_cols = None

        if target_cols is not None:
            # Reindex to the target columns; missing cols become NaN and are filled with 0
            X = feat_row.reindex(columns=target_cols).fillna(0)
        else:
            # Fallback: use numeric columns only
            X = feat_row.select_dtypes(include=["number"]).fillna(0)
        pred = model.predict(X)[0]
        preds.append({"Date": target_date, "Predicted_AQI": float(pred)})

        # append predicted row into history so next step can use lags
        new_row = {"City": city, "Date": target_date, "AQI": pred}
        # copy pollutant columns from last known row, optionally evolving them
        pollutant_cols = [c for c in hist.columns if c not in ("City", "Date", "AQI", "AQI_Bucket") and hist[c].dtype != "O"]
        last_pollutants = hist[(hist["City"] == city)].iloc[-1]
        for c in pollutant_cols:
            val = last_pollutants[c]
            if pollutant_noise and np.isfinite(val):
                # apply small relative Gaussian noise to simulate pollutant evolution
                val = float(val) * (1.0 + rng.normal(0, pollutant_noise))
            new_row[c] = val

        # append the new row so subsequent iterations have updated history
        new_df = pd.DataFrame([new_row])
        hist = pd.concat([hist, new_df], ignore_index=True)

    return pd.DataFrame(preds)
