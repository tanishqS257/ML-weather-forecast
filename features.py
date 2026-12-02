"""
Feature engineering shared by training and forecasting.

Every feature for day t uses only observations up to and including day t,
so the model never sees future information.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "tmax", "tmin", "tmax_lag1", "tmax_lag2", "tmax_lag3", "tmax_lag7", "tmax_roll7",
    "humidity", "humidity_roll3", "pressure", "pressure_change_1d", "pressure_change_3d",
    "wind_speed", "rain_today", "rainfall_mm", "doy_sin", "doy_cos",
]

REQUIRED_COLUMNS = ["date", "tmax", "tmin", "humidity", "pressure", "wind_speed", "rainfall_mm", "rain"]


def make_features(df):
    """Build the feature table. Expects the columns in REQUIRED_COLUMNS."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date").reset_index(drop=True)

    f = pd.DataFrame({"date": d["date"]})
    f["tmax"] = d["tmax"]
    f["tmin"] = d["tmin"]
    f["tmax_lag1"] = d["tmax"].shift(1)
    f["tmax_lag2"] = d["tmax"].shift(2)
    f["tmax_lag3"] = d["tmax"].shift(3)
    f["tmax_lag7"] = d["tmax"].shift(7)
    f["tmax_roll7"] = d["tmax"].rolling(7).mean()
    f["humidity"] = d["humidity"]
    f["humidity_roll3"] = d["humidity"].rolling(3).mean()
    f["pressure"] = d["pressure"]
    f["pressure_change_1d"] = d["pressure"].diff(1)
    f["pressure_change_3d"] = d["pressure"].diff(3)
    f["wind_speed"] = d["wind_speed"]
    f["rain_today"] = d["rain"]
    f["rainfall_mm"] = d["rainfall_mm"]

    doy = d["date"].dt.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f
