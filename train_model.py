"""
Train and evaluate the weather models.

Run:    python train_model.py
Output: model/temp_model.joblib, model/rain_model.joblib, results/metrics.json

Two models are trained:
  - a regressor that predicts tomorrow's maximum temperature
  - a classifier that predicts whether it will rain tomorrow

The data is split by time (the last year is the test set) because weather
forecasting must predict the future from the past.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

from features import FEATURES, make_features

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "weather_daily.csv")
MODEL_DIR = os.path.join(BASE, "model")
TEMP_MODEL = os.path.join(MODEL_DIR, "temp_model.joblib")
RAIN_MODEL = os.path.join(MODEL_DIR, "rain_model.joblib")
METRICS_PATH = os.path.join(BASE, "results", "metrics.json")


def build_dataset(df):
    X = make_features(df)
    X["target_tmax"] = df.sort_values("date").reset_index(drop=True)["tmax"].shift(-1).values
    X["target_rain"] = df.sort_values("date").reset_index(drop=True)["rain"].shift(-1).values
    X["rain_now"] = df.sort_values("date").reset_index(drop=True)["rain"].values
    X["tmax_now"] = df.sort_values("date").reset_index(drop=True)["tmax"].values
    return X.dropna(subset=FEATURES + ["target_tmax", "target_rain"]).reset_index(drop=True)


def main():
    if not os.path.exists(DATA):
        raise SystemExit("Dataset not found. Run: python generate_weather_data.py first.")

    df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"])
    data = build_dataset(df)

    split = data["date"].max() - pd.Timedelta(days=365)
    train = data[data["date"] <= split]
    test = data[data["date"] > split]
    print(f"Training rows: {len(train)}  |  Test rows (last 12 months): {len(test)}\n")

    # ---- Temperature regression ----
    reg = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
    reg.fit(train[FEATURES], train["target_tmax"])
    pred_t = reg.predict(test[FEATURES])
    temp_metrics = {
        "model_mae": round(mean_absolute_error(test["target_tmax"], pred_t), 3),
        "model_rmse": round(np.sqrt(mean_squared_error(test["target_tmax"], pred_t)), 3),
        "model_r2": round(r2_score(test["target_tmax"], pred_t), 3),
        # Baseline: "tomorrow will be the same as today"
        "baseline_mae": round(mean_absolute_error(test["target_tmax"], test["tmax_now"]), 3),
    }
    print("=== Max temperature (tomorrow) ===")
    print(f"Model MAE: {temp_metrics['model_mae']} C   RMSE: {temp_metrics['model_rmse']} C   "
          f"R2: {temp_metrics['model_r2']}")
    print(f"Baseline (today's temp) MAE: {temp_metrics['baseline_mae']} C\n")

    # ---- Rain classification ----
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1)
    clf.fit(train[FEATURES], train["target_rain"])
    proba = clf.predict_proba(test[FEATURES])[:, 1]
    pred_r = (proba >= 0.5).astype(int)
    rain_metrics = {
        "accuracy": round(accuracy_score(test["target_rain"], pred_r), 3),
        "f1": round(f1_score(test["target_rain"], pred_r), 3),
        "roc_auc": round(roc_auc_score(test["target_rain"], proba), 3),
        # Baseline: "tomorrow's rain = today's rain"
        "baseline_accuracy": round(accuracy_score(test["target_rain"], test["rain_now"]), 3),
    }
    print("=== Rain tomorrow ===")
    print(f"Accuracy: {rain_metrics['accuracy']}  F1: {rain_metrics['f1']}  "
          f"ROC AUC: {rain_metrics['roc_auc']}")
    print(f"Baseline (same as today) accuracy: {rain_metrics['baseline_accuracy']}\n")

    # ---- Retrain on all data and save ----
    reg.fit(data[FEATURES], data["target_tmax"])
    clf.fit(data[FEATURES], data["target_rain"])
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(reg, TEMP_MODEL)
    joblib.dump(clf, RAIN_MODEL)

    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump({"temperature": temp_metrics, "rain": rain_metrics}, f, indent=2)
    print(f"Models saved to {MODEL_DIR}")
    print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
