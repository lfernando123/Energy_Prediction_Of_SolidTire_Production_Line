import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy import stats
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    explained_variance_score,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)s | %(message)s")

PRED_FILES = {
    "ARIMA": "../../results/arima/ARIMA_Predictions.csv",
    "LSTM": "../../results/lstm/LSTM_Predictions.csv",
    "XGBoost": "../../results/xgboost/XGBoost_Predictions.csv",
    "GARCH": "../../results/garch/GARCH_Predictions.csv",
}


def detect_columns(df):
    cols = {c.lower(): c for c in df.columns}
    actual = next((v for k, v in cols.items() if "actual" in k or "true" in k), None)
    pred = next((v for k, v in cols.items() if "pred" in k), None)
    date = next((v for k, v in cols.items() if "date" in k or "time" in k), None)
    if actual is None:
        actual = df.columns[-2]
    if pred is None:
        pred = df.columns[-1]
    return date, actual, pred


def load_predictions():
    models = {}
    for name, fn in PRED_FILES.items():
        p = Path(fn)
        if not p.exists():
            logging.warning("%s not found.", fn)
            continue
        df = pd.read_csv(p)
        d, a, pr = detect_columns(df)
        if d:
            df[d] = pd.to_datetime(df[d])
            df = df.sort_values(d).reset_index(drop=True)
        models[name] = {"df": df, "date": d, "actual": a, "pred": pr}
    return models


def metrics(actual, pred):
    err = actual - pred
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "MAPE": np.mean(np.abs(err / np.where(actual == 0, 1e-8, actual))) * 100,
        "R2": r2_score(actual, pred),
        "Bias": np.mean(err),
        "ExplainedVariance": explained_variance_score(actual, pred),
    }


def dm_test(e1, e2):
    e1 = np.asarray(e1)
    e2 = np.asarray(e2)

    # Use only the common portion
    n = min(len(e1), len(e2))
    e1 = e1[-n:]
    e2 = e2[-n:]

    d = e1**2 - e2**2

    t, p = stats.ttest_1samp(d, 0)

    return t, p


def statistical_tests(errors):
    names = list(errors.keys())
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            a, b = names[i], names[j]

            e1 = np.asarray(errors[a])
            e2 = np.asarray(errors[b])

            n = min(len(e1), len(e2))
            e1 = e1[-n:]
            e2 = e2[-n:]

            t1, p1 = dm_test(e1, e2)

            t2, p2 = stats.ttest_rel(e1, e2)

            try:
                w, p3 = stats.wilcoxon(e1, e2)
            except ValueError:
                w, p3 = np.nan, np.nan
    return pd.DataFrame(rows, columns=[
        "Model1", "Model2", "DM Statistic", "DM p",
        "Paired t", "t p", "Wilcoxon", "Wilcoxon p"
    ])


def radar(metrics_df):

    labels = ["MAE", "RMSE", "MAPE", "R2"]

    vals = metrics_df.copy()

    # Normalize metrics
    for col in ["MAE", "RMSE", "MAPE"]:
        vals[col] = (
            vals[col] - vals[col].min()
        ) / (vals[col].max() - vals[col].min() + 1e-9)

    # Higher R² is better, so invert it for comparison
    vals["R2"] = 1 - (
        (vals["R2"] - vals["R2"].min())
        / (vals["R2"].max() - vals["R2"].min() + 1e-9)
    )

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])

    fig = plt.figure(figsize=(8, 8))
    ax = plt.subplot(111, polar=True)

    for _, row in vals.iterrows():

        data = row[labels].tolist()
        data.append(data[0])

        ax.plot(angles, data, linewidth=2, label=row["Model"])
        ax.fill(angles, data, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)

    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    plt.savefig("../../results/Model_Comparison_Radar.png", dpi=300)
    plt.close()


def main():
    models = load_predictions()
    if not models:
        print("No prediction files found.")
        return

    metric_rows = []
    errors = {}

    plt.figure(figsize=(12,5))

    actual_master = None

    for name, obj in models.items():
        df = obj["df"]
        actual = df[obj["actual"]].values
        pred = df[obj["pred"]].values
        if actual_master is None:
            actual_master = actual
            x = df[obj["date"]] if obj["date"] else np.arange(len(actual))
            plt.plot(x, actual, label="Actual", linewidth=2)

        x = df[obj["date"]] if obj["date"] else np.arange(len(actual))
        plt.plot(x, pred, label=name)
        m = metrics(actual, pred)
        m["Model"] = name
        metric_rows.append(m)
        errors[name] = actual - pred

    plt.legend()
    plt.title("Forecast Comparison")
    plt.tight_layout()
    plt.savefig("../../results/Model_Comparison_Forecast.png", dpi=300)
    plt.close()

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df["Rank"] = (
        metrics_df["RMSE"].rank() +
        metrics_df["MAE"].rank() +
        metrics_df["MAPE"].rank() +
        metrics_df["R2"].rank(ascending=False)
    )
    metrics_df = metrics_df.sort_values("Rank").reset_index(drop=True)
    metrics_df.to_csv("../../results/Model_Comparison_Metrics.csv", index=False)

    print("="*30)
    print("MODEL RANKING")
    print("="*30)
    for i, r in metrics_df.iterrows():
        print(f"{i+1}. {r['Model']}")

    # metrics bar
    fig, axs = plt.subplots(2,2, figsize=(10,8))
    for ax, col in zip(axs.ravel(), ["MAE","RMSE","MAPE","R2"]):
        sns.barplot(data=metrics_df, x="Model", y=col, ax=ax)
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig("../../results/Model_Comparison_Metrics_Bar.png", dpi=300)
    plt.close()

    # error distribution
    err_df = pd.DataFrame(
        {k: pd.Series(v) for k, v in errors.items()}
    )
    plt.figure(figsize=(10,6))
    for c in err_df.columns:
        sns.kdeplot(err_df[c], label=c)
    plt.legend()
    plt.title("Residual Density")
    plt.tight_layout()
    plt.savefig("../../results/Model_Comparison_Error_Distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8,6))
    sns.boxplot(data=err_df)
    plt.tight_layout()
    plt.savefig("../../results/Model_Comparison_Residual_Boxplots.png", dpi=300)
    plt.close()

    # QQ + hist + correlation
    fig, axs = plt.subplots(len(models),3, figsize=(12,4*len(models)))
    if len(models)==1:
        axs=np.array([axs])
    for i,(name,obj) in enumerate(models.items()):
        df=obj["df"]
        a=df[obj["actual"]]
        p=df[obj["pred"]]
        e=a-p
        axs[i,0].hist(e,bins=30)
        axs[i,0].set_title(f"{name} Residuals")
        stats.probplot(e, dist="norm", plot=axs[i,1])
        sns.regplot(x=a,y=p,ax=axs[i,2],scatter_kws={"s":12})
        corr=np.corrcoef(a,p)[0,1]
        axs[i,2].set_title(f"{name} Corr={corr:.3f}")
    plt.tight_layout()
    plt.savefig("../../results/Model_Comparison_Correlation_Plots.png", dpi=300)
    plt.close()

    radar(metrics_df)

    tests = statistical_tests(errors)

    best = metrics_df.iloc[0]
    worst = metrics_df.iloc[-1]

    print("\n==========================")
    print("BEST MODEL")
    print("==========================")
    print(best["Model"])
    print(best[["RMSE","MAE","R2","MAPE"]])

    report = []
    report.append("MODEL COMPARISON REPORT\n")
    report.append("="*60+"\n")
    report.append("Summary of forecasting models:\n")
    report.append(metrics_df.to_string(index=False))
    report.append("\n\nStatistical Tests\n")
    report.append(tests.to_string(index=False))
    report.append("\n\nInterpretation:\n")
    report.append(
        "ARIMA captures linear temporal structures but may struggle with nonlinear dynamics.\n"
        "LSTM models complex sequential dependencies but requires more data and computational resources.\n"
        "XGBoost efficiently models nonlinear relationships and feature interactions while remaining interpretable.\n"
        "Lower MAE, RMSE and MAPE indicate smaller forecast errors, whereas higher R² and explained variance indicate better predictive performance.\n"
        "Paired statistical tests evaluate whether observed performance differences are statistically significant.\n"
        f"\nThe best performing model was {best['Model']} because it achieved the most favourable combination of error metrics and goodness-of-fit.\n"
        f"The weakest model was {worst['Model']}.\n"
        "\nFuture work may include Transformer-based forecasting, hybrid ARIMA-LSTM models, probabilistic forecasting and extensive hyperparameter optimisation.\n"
    )
    Path("Model_Comparison_Report.txt").write_text("\n".join(report), encoding="utf-8")
    logging.info("Completed successfully.")


if __name__ == "__main__":
    main()
