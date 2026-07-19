import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import het_arch
from arch import arch_model

# -----------------------------------------------------
# Load Dataset
# -----------------------------------------------------
FILE_NAME = "../../data/processed/merged_energy_features.csv"   # Change if required

df = pd.read_csv(FILE_NAME)

# Detect date column
date_col = None
for c in df.columns:
    if "date" in c.lower() or "time" in c.lower():
        date_col = c
        break

if date_col is None:
    raise ValueError("No date column detected.")

df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col)

# Detect target column (contains 'energy')
target_col = None
for c in df.columns:
    if "energy" in c.lower():
        target_col = c
        break

if target_col is None:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    target_col = numeric[0]

print(f"Date column   : {date_col}")
print(f"Target column : {target_col}")

# -----------------------------------------------------
# Convert level series into returns
# GARCH models variance of returns, not raw levels.
# -----------------------------------------------------
returns = 100 * np.log(df[target_col]).diff().dropna()
returns.name = "Returns"

# -----------------------------------------------------
# Preliminary Analysis
# -----------------------------------------------------
print("\nDescriptive Statistics")
print(returns.describe())

jb = jarque_bera(returns)
print("\nJarque-Bera")
print(jb)

arch_test = het_arch(returns)
print("\nARCH LM Test")
print(f"LM Statistic : {arch_test[0]:.4f}")
print(f"P-value      : {arch_test[1]:.6f}")

# -----------------------------------------------------
# Fit GARCH(1,1)
# -----------------------------------------------------
model = arch_model(
    returns,
    mean="Constant",
    vol="GARCH",
    p=1,
    q=1,
    dist="normal"
)

results = model.fit(disp="off")

print("\n==========================")
print(results.summary())
print("==========================")

# -----------------------------------------------------
# Conditional Volatility
# -----------------------------------------------------
cond_vol = results.conditional_volatility

plt.figure(figsize=(12,5))
plt.plot(returns.index, returns, label="Returns")
plt.title("Energy Returns")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12,5))
plt.plot(cond_vol.index, cond_vol, color="red")
plt.title("Estimated Conditional Volatility (GARCH)")
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------------------------------
# Forecast Next 30 Periods
# -----------------------------------------------------
forecast = results.forecast(horizon=30)

variance = forecast.variance.iloc[-1]
volatility = np.sqrt(variance)

forecast_df = pd.DataFrame({
    "Forecast Variance": variance.values,
    "Forecast Volatility": volatility.values
})

print("\nForecast")
print(forecast_df)

plt.figure(figsize=(10,5))
plt.plot(range(1,31), volatility.values, marker="o")
plt.title("30-Step Ahead Volatility Forecast")
plt.xlabel("Forecast Horizon")
plt.ylabel("Volatility")
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------------------------------
# Compare Estimated Volatility vs Actual Realized Volatility
# -----------------------------------------------------
realized = returns.rolling(10).std()

comparison = pd.DataFrame({
    "Realized": realized,
    "Estimated": cond_vol
}).dropna()

plt.figure(figsize=(12,5))
plt.plot(comparison["Realized"], label="Realized Volatility")
plt.plot(comparison["Estimated"], label="GARCH Volatility")
plt.legend()
plt.title("Realized vs Estimated Volatility")
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nInterpretation")
alpha = results.params["alpha[1]"]
beta = results.params["beta[1]"]

print(f"alpha = {alpha:.4f}")
print(f"beta  = {beta:.4f}")
print(f"Persistence (alpha+beta) = {alpha+beta:.4f}")

if alpha + beta > 0.90:
    print("High volatility persistence detected.")
else:
    print("Moderate volatility persistence detected.")

print("\nFinished.")
