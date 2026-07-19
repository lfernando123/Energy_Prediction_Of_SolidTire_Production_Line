import warnings
warnings.filterwarnings("ignore")

import logging
import os
import joblib
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.gofplots import qqplot
from statsmodels.tsa.arima.model import ARIMA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ----------------------------------------------------------
# Utility Functions
# ----------------------------------------------------------

def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_csv(path)

    date_col = None
    for c in df.columns:
        if "date" in c.lower() or "time" in c.lower():
            date_col = c
            break

    if date_col is None:
        raise ValueError("No Date column detected.")

    energy_col = None
    for c in df.columns:
        if "energy" in c.lower():
            energy_col = c
            break

    if energy_col is None:
        raise ValueError("No Energy target column detected.")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    df.set_index(date_col, inplace=True)
    df = df.asfreq(pd.infer_freq(df.index))

    return df, energy_col


def adf_test(series):
    result = adfuller(series.dropna())
    logging.info("ADF p-value = %.6f", result[1])
    return result[1]


def auto_difference(series):
    d = 0
    current = series.copy()

    while d < 2:
        p = adf_test(current)
        if p < 0.05:
            break
        current = current.diff().dropna()
        d += 1
        logging.info("Differencing applied -> d=%d", d)

    return d


def train_test_split(series):
    split = int(len(series) * 0.8)
    return series.iloc[:split], series.iloc[split:]


def grid_search(train, d):
    best_aic = np.inf
    best_order = None
    best_model = None

    for p, q in itertools.product(range(6), range(6)):
        order = (p, d, q)

        try:
            model = ARIMA(train, order=order)
            fit = model.fit()

            if fit.aic < best_aic:
                best_aic = fit.aic
                best_order = order
                best_model = fit

            logging.info("%s AIC=%.2f", order, fit.aic)

        except Exception:
            continue

    logging.info("Best ARIMA: %s  AIC=%.2f", best_order, best_aic)

    return best_model, best_order


def metrics(y_true, pred):
    mae = mean_absolute_error(y_true, pred)
    rmse = np.sqrt(mean_squared_error(y_true, pred))
    mask = y_true != 0

    mape = (
        np.mean(
            np.abs(
                (y_true[mask]-pred[mask]) /
                y_true[mask]
            )
        ) * 100
    )
    r2 = r2_score(y_true, pred)

    return mae, rmse, mape, r2


# ----------------------------------------------------------
# Plotting
# ----------------------------------------------------------

def plot_split(train, test):
    plt.figure(figsize=(12,5))
    plt.plot(train,label="Train")
    plt.plot(test,label="Test")
    plt.legend()
    plt.title("Training/Test Split")
    plt.tight_layout()
    plt.savefig("Training_Test_Split.png",dpi=300)
    plt.close()


def plot_forecast(test,pred):
    plt.figure(figsize=(12,5))
    plt.plot(test,label="Actual")
    plt.plot(pred,label="Forecast")
    plt.legend()
    plt.title("Actual vs Forecast")
    plt.tight_layout()
    plt.savefig("Actual_vs_Forecast.png",dpi=300)
    plt.close()


def residual_plots(res):
    plt.figure(figsize=(12,4))
    plt.plot(res)
    plt.title("Residual Plot")
    plt.tight_layout()
    plt.savefig("Residuals.png",dpi=300)
    plt.close()

    plt.figure(figsize=(7,4))
    plt.hist(res,bins=30)
    plt.title("Residual Histogram")
    plt.tight_layout()
    plt.savefig("Residual_Histogram.png",dpi=300)
    plt.close()

    fig=plt.figure(figsize=(8,4))
    plot_acf(res.dropna(),ax=plt.gca(),lags=40)
    plt.tight_layout()
    plt.savefig("Residual_ACF.png",dpi=300)
    plt.close(fig)

    fig=plt.figure(figsize=(6,6))
    qqplot(res,line='45',fit=True,ax=plt.gca())
    plt.tight_layout()
    plt.savefig("QQ_Plot.png",dpi=300)
    plt.close(fig)


# ----------------------------------------------------------
# Main workflow
# ----------------------------------------------------------

def main():

    try:

        logging.info("Loading dataset...")
        df,target = load_dataset("../../data/processed/merged_energy_features.csv")

        series = (
            df[target]
            .astype(float)
            .sort_index()
            .interpolate()
            .ffill()
            .bfill()
        )

        train,test = train_test_split(series)

        plot_split(train,test)

        d = auto_difference(train)

        model,order = grid_search(train,d)

        logging.info("Forecasting...")
        forecast = model.forecast(steps=len(test))

        pred = pd.Series(
            np.asarray(forecast),
            index=test.index,
            name="Forecast"
        )

        mae,rmse,mape,r2 = metrics(test,pred)

        logging.info("MAE : %.4f",mae)
        logging.info("RMSE: %.4f",rmse)
        logging.info("MAPE: %.2f%%",mape)
        logging.info("R2  : %.4f",r2)

        out = pd.DataFrame({
            "Actual":test,
            "Forecast":pred
        })

        out.to_csv("ARIMA_Predictions.csv")

        joblib.dump(model,"best_arima_model.pkl")

        plot_forecast(test,pred)

        residuals = test-pred
        residual_plots(residuals)

        print("\n==============================")
        print("Best ARIMA:",order)
        print(f"MAE  : {mae:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"MAPE : {mape:.2f}%")
        print(f"R2   : {r2:.4f}")
        print("==============================")

    except Exception as e:
        logging.exception(e)


if __name__ == "__main__":
    main()