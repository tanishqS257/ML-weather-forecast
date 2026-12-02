import os
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import FEATURES, REQUIRED_COLUMNS, make_features

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "data", "weather_daily.csv")
TEMP_MODEL_PATH = os.path.join(BASE, "model", "temp_model.joblib")
RAIN_MODEL_PATH = os.path.join(BASE, "model", "rain_model.joblib")
METRICS_PATH = os.path.join(BASE, "results", "metrics.json")


st.set_page_config(
    page_title="Weather Forecast Dashboard",
    page_icon="🌦️",
    layout="wide",
)

st.title("🌦️ ML Weather Forecast Dashboard")
st.caption("Next-day forecast using your trained Random Forest models")

with st.sidebar:
    st.header("Dashboard settings")
    st.write("Forecast source")
    data_file = st.text_input(
        "CSV file path",
        value=DATA_PATH,
        help="CSV must contain the same columns as data/weather_daily.csv",
    )
    st.info(
        "This project currently uses a generated/simulated weather dataset. "
        "It is a machine-learning demonstration, not an official live forecast."
    )

if not os.path.exists(data_file):
    st.error(f"Dataset not found: {data_file}")
    st.stop()

if not (os.path.exists(TEMP_MODEL_PATH) and os.path.exists(RAIN_MODEL_PATH)):
    st.error("Trained models not found. First run: python train_model.py")
    st.stop()

try:
    df = pd.read_csv(data_file)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        st.error("CSV is missing required columns: " + ", ".join(missing))
        st.stop()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    if len(df) < 8:
        st.error("At least 8 days of weather history are required.")
        st.stop()

    latest_features = make_features(df).iloc[[-1]]
    if latest_features[FEATURES].isna().any(axis=None):
        st.error("Latest weather rows contain missing feature values. Check your CSV.")
        st.stop()

    X = latest_features[FEATURES]
    temp_model = joblib.load(TEMP_MODEL_PATH)
    rain_model = joblib.load(RAIN_MODEL_PATH)

    predicted_temp = float(temp_model.predict(X)[0])
    tree_predictions = np.array(
        [tree.predict(X.values)[0] for tree in temp_model.estimators_]
    )
    temp_spread = float(tree_predictions.std())
    rain_probability = float(rain_model.predict_proba(X)[0][1])

    latest = df.iloc[-1]
    latest_date = pd.Timestamp(latest["date"])
    forecast_date = latest_date + pd.Timedelta(days=1)

    st.subheader(f"Forecast for {forecast_date.strftime('%A, %d %B %Y')}")
    st.caption(
        f"Based on the latest dataset observation: "
        f"{latest_date.strftime('%d %B %Y')}"
    )

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Expected maximum temperature",
        f"{predicted_temp:.1f} °C",
        help="Random Forest regression prediction",
    )
    col2.metric(
        "Chance of rain",
        f"{rain_probability * 100:.0f}%",
        help="Random Forest classification probability",
    )
    col3.metric(
        "Temperature model spread",
        f"± {temp_spread:.1f} °C",
        help="Standard deviation across individual trees; not a formal confidence interval",
    )

    if rain_probability >= 0.7:
        rain_message = "Rain is very likely"
    elif rain_probability >= 0.4:
        rain_message = "There is a chance of rain"
    else:
        rain_message = "Rain is unlikely"

    if rain_probability >= 0.7:
        st.warning("🌧️ " + rain_message)
    elif rain_probability >= 0.4:
        st.info("🌦️ " + rain_message)
    else:
        st.success("☀️ " + rain_message)

    st.divider()
    st.subheader("Latest observed weather")
    a, b, c, d = st.columns(4)
    a.metric("Today's maximum", f"{float(latest['tmax']):.1f} °C")
    b.metric("Minimum temperature", f"{float(latest['tmin']):.1f} °C")
    c.metric("Humidity", f"{float(latest['humidity']):.0f}%")
    d.metric("Pressure", f"{float(latest['pressure']):.1f} hPa")

    e, f = st.columns(2)
    e.metric("Wind speed", f"{float(latest['wind_speed']):.1f}")
    f.metric("Rainfall", f"{float(latest['rainfall_mm']):.1f} mm")

    st.divider()
    st.subheader("Recent weather history")
    history = df.tail(30).set_index("date")
    st.line_chart(history[["tmax", "tmin"]], y_label="Temperature (°C)")
    st.line_chart(history[["humidity"]], y_label="Humidity (%)")

    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)

        st.divider()
        with st.expander("View model evaluation metrics"):
            st.write("Evaluation results saved by train_model.py")
            if "temperature" in metrics:
                st.markdown("**Temperature model**")
                st.json(metrics["temperature"])
            if "rain" in metrics:
                st.markdown("**Rain model**")
                st.json(metrics["rain"])

    st.caption(
        "Educational ML project. The included dataset is simulated, so "
        "predictions should not be used for real-world safety or travel decisions."
    )

except Exception as error:
    st.exception(error)
