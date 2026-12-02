# ML Weather Forecast

A machine learning project that forecasts **tomorrow's maximum temperature**
and **the chance of rain tomorrow** from recent daily weather observations.

## Project structure

```
weather_forecast/
├── data/weather_daily.csv        # 5 years of daily weather (generated)
├── generate_weather_data.py      # creates the dataset
├── features.py                   # feature engineering (shared)
├── train_model.py                # trains, evaluates and saves the models
├── forecast.py                   # forecasts tomorrow's weather
├── model/                        # trained models (created by train_model.py)
├── results/metrics.json          # evaluation results
├── requirements.txt
└── README.md
```

## 1. Setup

Requires Python 3.9 or newer.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run the pipeline

```bash
python generate_weather_data.py   # optional: the dataset is already included
python train_model.py             # train and evaluate
python forecast.py                # forecast tomorrow
```

Example output (from the included dataset):

```
====================================================
 Forecast for Wednesday, 02 December 2026
====================================================
 Latest observation (01 Dec 2026): max 22.3 C, humidity 49%, pressure 1012.9 hPa
 Expected maximum temperature : 21.5 C  (about +/- 1.2 C)
 Chance of rain               : 2%  -> Rain is unlikely
====================================================
```

Evaluation results on the held-out last 12 months (from `train_model.py`):

| Task | Model | Baseline |
|---|---|---|
| Max temperature MAE | 1.27 C (R2 = 0.89) | 1.31 C ("same as today") |
| Rain accuracy | 0.86 | 0.83 ("same as today") |
| Rain ROC AUC | 0.83 | n/a |
| Rain F1 | 0.22 | n/a |

## 3. Forecast with your own data

Create a CSV with the same columns as `data/weather_daily.csv`
(`date, tmax, tmin, humidity, pressure, wind_speed, rainfall_mm, rain`),
with at least 8 consecutive days, and run:

```bash
python forecast.py --data my_recent.csv
```

## How it works

1. **Data:** daily observations of temperature, humidity, pressure, wind
   and rainfall.
2. **Features:** the model uses today's values plus lagged values (1, 2, 3 and
   7 days ago), 7-day and 3-day averages, and pressure changes over 1 and 3
   days. Day-of-year is encoded with sine and cosine so that December is
   close to January.
3. **Models:** a Random Forest regressor predicts tomorrow's maximum
   temperature. A Random Forest classifier predicts whether it will rain.
4. **Time-based evaluation:** the last 12 months are held out as a test set.
   The models are never trained on data from after the period they predict,
   which avoids cheating.
5. **Baselines:** each model is compared with the simplest possible guess,
   "tomorrow is the same as today". A useful model should beat it.

Rain is harder to predict than temperature, so its F1 score is modest. ROC AUC
is the most useful rain metric here, since it shows how well the probabilities
rank rainy days above dry ones.

## Metrics explained

- **MAE (mean absolute error):** average temperature error in degrees.
- **RMSE:** like MAE but penalises large misses more.
- **R2:** how much of the temperature variation the model explains (1.0 is perfect).
- **Accuracy:** share of days with the rain prediction correct.
- **F1:** balance between catching rainy days and avoiding false alarms.
- **ROC AUC:** how well the rain probabilities separate rainy from dry days (0.5 is random, 1.0 is perfect).

## About the dataset

`generate_weather_data.py` simulates five years of daily weather. It includes
a yearly temperature cycle, a wet season with high humidity and low pressure,
and day-to-day persistence in weather. Rain is generated from humidity,
pressure and season, so the patterns are learnable, but the data is not real
observations.

For a real forecast, replace the data with records from a public source,
such as Open-Meteo (free historical API) or a national weather service, and
export them in the required column format. Then run `train_model.py` again.
Real weather is noisier, so expect lower scores.

## Limitations

- The bundled data is simulated, so scores are optimistic compared with real weather.
- The model forecasts only one day ahead. Longer forecasts need a recursive
  or multi-output approach.
- It uses only local measurements. Satellite, radar and numerical model
  forecasts would improve accuracy.
