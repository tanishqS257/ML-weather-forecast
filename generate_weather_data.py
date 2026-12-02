"""
Generate 5 years of synthetic daily weather observations.

Run:    python generate_weather_data.py
Output: data/weather_daily.csv

Columns: date, tmax, tmin, humidity, pressure, wind_speed, rainfall_mm, rain
The patterns (seasonal temperature, a monsoon-like wet season, pressure and
humidity driving rain) are realistic, but the values are simulated.
"""
import os

import numpy as np
import pandas as pd

SEED = 42
YEARS = 5
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "weather_daily.csv")


def ar_noise(rng, n, phi, sigma):
    """Autoregressive noise: today's value depends on yesterday's (weather persists)."""
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = phi * e[t - 1] + rng.normal(0, sigma)
    return e


def main():
    rng = np.random.default_rng(SEED)
    n_days = YEARS * 365
    end = pd.Timestamp("2026-12-01")                       # latest observation date
    dates = pd.date_range(end=end, periods=n_days, freq="D")
    n = len(dates)
    doy = dates.dayofyear.values

    season = np.sin(2 * np.pi * (doy - 80) / 365)          # warmest around late June
    monsoon = np.exp(-((doy - 200) / 45.0) ** 2)            # wet season peak in July

    tmax = 27 + 7 * season - 3 * monsoon + ar_noise(rng, n, 0.75, 1.5)
    dtr = 9 - 2 * monsoon + rng.normal(0, 0.8, n)           # day-night temperature range
    tmin = tmax - dtr

    humidity = np.clip(45 + 35 * monsoon + ar_noise(rng, n, 0.8, 4), 15, 100)
    pressure = 1012 - 4 * monsoon + ar_noise(rng, n, 0.9, 1.2)
    wind = np.abs(8 + 2 * monsoon + ar_noise(rng, n, 0.5, 1.5))

    # Rain is more likely with high humidity, low pressure and during the wet season.
    logit = -2.2 + 0.06 * (humidity - 60) - 0.15 * (pressure - 1010) + 1.5 * monsoon
    p_rain = 1 / (1 + np.exp(-logit))
    rain = (rng.random(n) < p_rain).astype(int)
    rainfall = np.where(rain == 1, rng.exponential(4 + 10 * monsoon), 0.0)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "tmax": tmax.round(1),
        "tmin": tmin.round(1),
        "humidity": humidity.round(0).astype(int),
        "pressure": pressure.round(1),
        "wind_speed": wind.round(1),
        "rainfall_mm": rainfall.round(1),
        "rain": rain,
    })
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {n} days to {OUT}")
    print(f"Average max temp: {df.tmax.mean():.1f} C  |  Rainy days: {df.rain.mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
