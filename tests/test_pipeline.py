import os
import pandas as pd
from src.data import create_sample_data, preprocess
from src.features import build_features
from src.model import train_model


def test_end_to_end_pipeline():
    df = create_sample_data(days=120)
    df = preprocess(df)
    Xy, encoder, feature_columns = build_features(df, lags=5, fit_encoder=True)
    # require only lag features for the small synthetic test dataset; last-year may be missing
    lag_cols = [f"AQI_lag_{i}" for i in range(1, 6)]
    Xy = Xy.dropna(subset=lag_cols)
    y = Xy['AQI']
    X = Xy.drop(columns=['AQI', 'City', 'Date'])
    model = train_model(X, y)
    # basic smoke check
    preds = model.predict(X.iloc[:5])
    assert len(preds) == 5


if __name__ == '__main__':
    test_end_to_end_pipeline()
    print('OK')
