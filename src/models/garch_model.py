
# ============================================================================
# 06_GARCH_Model.py
# MSc Machine Learning Coursework
#
# COMPLETE REWRITTEN VERSION
# (Different implementation from the previous script)
#
# Features
# --------
# * Automatic column detection
# * Train/Test split
# * Expanding-window GARCH forecasting
# * Saves:
#     - GARCH_Predictions.csv
#     - GARCH_Evaluation_Metrics.csv
#     - GARCH_30StepForecast.csv
#     - GARCH_Model.pkl
#     - GARCH_ConditionalVolatility.png
#     - GARCH_VolatilityComparison.png
# ============================================================================

import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from arch import arch_model
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ---------------------------- LOAD DATA -------------------------------------
df = pd.read_csv("../../data/processed/merged_energy_features.csv")

date_col = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()][0]
target = [c for c in df.columns if "energy" in c.lower()]
target = target[0] if target else df.select_dtypes("number").columns[0]

df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col).reset_index(drop=True)

series = df[target].astype(float)
series = series.replace(0, np.nan).dropna()

returns = 100*np.log(series/series.shift(1))
returns = returns.dropna()

dates = df.loc[returns.index, date_col]

# ------------------------- TRAIN / TEST -------------------------------------

split = int(len(returns)*0.8)
train = returns.iloc[:split]
test = returns.iloc[split:]

history = train.copy()

predicted = []
actual = []
forecast_dates = []

print("Running rolling GARCH forecasts...")

for i in range(len(test)):
    model = arch_model(
        history,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        rescale=False
    )

    fit = model.fit(disp="off")

    f = fit.forecast(horizon=1)

    sigma = np.sqrt(f.variance.iloc[-1,0])

    predicted.append(float(sigma))
    actual.append(abs(test.iloc[i]))
    forecast_dates.append(dates.iloc[split+i])

    history = pd.concat([history,pd.Series(test.iloc[i])])

pred = pd.DataFrame({
    "Date":forecast_dates,
    "Actual_Return":test.values,
    "Actual_Volatility":actual,
    "Predicted_Volatility":predicted
})

pred.to_csv("../../results/garch/GARCH_Predictions.csv",index=False)

# -------------------------- METRICS -----------------------------------------

mae = mean_absolute_error(
    pred["Actual_Volatility"],
    pred["Predicted_Volatility"]
)

rmse = np.sqrt(mean_squared_error(
    pred["Actual_Volatility"],
    pred["Predicted_Volatility"]
))

metrics = pd.DataFrame({
    "Metric":["MAE","RMSE"],
    "Value":[mae,rmse]
})

metrics.to_csv("../../results/garch/GARCH_Evaluation_Metrics.csv",index=False)

# ------------------------- FINAL MODEL --------------------------------------

final_model = arch_model(
    returns,
    mean="Zero",
    vol="GARCH",
    p=1,
    q=1,
    rescale=False
)

final_fit = final_model.fit(disp="off")

joblib.dump(final_fit,"../../model/GARCH_Model.pkl")

cond_vol = final_fit.conditional_volatility

# ------------------------ 30 STEP FORECAST ----------------------------------

future = final_fit.forecast(horizon=30)

forecast = pd.DataFrame({
    "Step":range(1,31),
    "ForecastVariance":future.variance.iloc[-1].values,
    "ForecastVolatility":np.sqrt(future.variance.iloc[-1].values)
})

forecast.to_csv("../../results/garch/GARCH_30StepForecast.csv",index=False)

# ---------------------------- FIGURES ---------------------------------------

plt.figure(figsize=(12,5))
plt.plot(dates,returns.values,label="Returns")
plt.plot(dates,cond_vol.values,label="Conditional Volatility")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("../../results/garch/GARCH_ConditionalVolatility.png",dpi=300)
plt.close()

plt.figure(figsize=(12,5))
plt.plot(pred["Date"],pred["Actual_Volatility"],label="Actual")
plt.plot(pred["Date"],pred["Predicted_Volatility"],label="Predicted")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("../../results/garch/GARCH_VolatilityComparison.png",dpi=300)
plt.close()

print("\nGenerated Files")
print("----------------")
print("GARCH_Predictions.csv")
print("GARCH_Evaluation_Metrics.csv")
print("GARCH_30StepForecast.csv")
print("GARCH_Model.pkl")
print("GARCH_ConditionalVolatility.png")
print("GARCH_VolatilityComparison.png")
