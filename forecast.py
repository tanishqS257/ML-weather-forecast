"""
Forecast tomorrow's weather from the latest observations.

Usage:
    python forecast.py                          # uses data/weather_daily.csv
    python forecast.py --data my_recent.csv     # uses your own data (same columns)

The input file must have the columns: date, tmax, tmin, humidity, pressure,
wind_speed, rainfall_mm, rain (rain = 1 if it rained that day, else 0).
At least 8 consecutive days of history are needed.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

from features import FEATURES, REQUIRED_COLUMNS, make_features

BASE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(BASE, "data", "weather_daily.csv")
TEMP_MODEL = os.path.join(BASE, "model", "temp_model.joblib")
RAIN_MODEL = os.path.join(BASE, "model", "rain_model.joblib")


def rain_message(prob):
    if prob >= 0.7:
        return "Rain is very likely"
    if prob >= 0.4:
        return "There is a chance of rain"
    return "Rain is unlikely"


def main():
    parser = argparse.ArgumentParser(description="Next-day weather forecast")
    parser.add_argument("--data", default=DEFAULT_DATA, help="CSV with recent daily weather")
    args = parser.parse_args()

    if not (os.path.exists(TEMP_MODEL) and os.path.exists(RAIN_MODEL)):
        sys.exit("Models not found. Run: python generate_weather_data.py && python train_model.py")

    df = pd.read_csv(args.data)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"Input file is missing columns: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    if len(df) < 8:
        sys.exit("Need at least 8 days of history to make a forecast.")

    last_row = make_features(df).iloc[[-1]]
    if last_row[FEATURES].isna().any(axis=None):
        sys.exit("Some values are missing in the latest rows. Please check the data.")
    X = last_row[FEATURES]

    temp_model = joblib.load(TEMP_MODEL)
    rain_model = joblib.load(RAIN_MODEL)

    tmax_pred = float(temp_model.predict(X)[0])
    # Spread of the individual trees gives a rough uncertainty estimate.
    tree_preds = np.array([t.predict(X.values)[0] for t in temp_model.estimators_])
    spread = float(tree_preds.std())
    rain_prob = float(rain_model.predict_proba(X)[0][1])

    last_date = df["date"].iloc[-1]
    target_date = last_date + pd.Timedelta(days=1)
    latest = df.iloc[-1]

    print("\n" + "=" * 52)
    print(f" Forecast for {target_date:%A, %d %B %Y}")
    print("=" * 52)
    print(f" Latest observation ({last_date:%d %b %Y}): "
          f"max {latest['tmax']} C, humidity {latest['humidity']}%, "
          f"pressure {latest['pressure']} hPa")
    print(f" Expected maximum temperature : {tmax_pred:.1f} C  (about +/- {spread:.1f} C)")
    print(f" Chance of rain               : {rain_prob * 100:.0f}%  -> {rain_message(rain_prob)}")
    print("=" * 52 + "\n")


if __name__ == "__main__":
    main()
