import os
import logging
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

from xgboost import XGBRegressor, plot_importance

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

DATA_FILE = "../../data/processed/merged_energy_features.csv"


def detect_date_column(df):
    for c in df.columns:
        if "date" in c.lower():
            return c
    raise ValueError("Date column not found.")


def detect_target(df):
    for c in df.columns:
        if "energy" in c.lower():
            return c
    raise ValueError("Energy target column not found.")


def load_data():
    df = pd.read_csv(DATA_FILE)
    d = detect_date_column(df)
    t = detect_target(df)
    df[d] = pd.to_datetime(df[d])
    df = df.sort_values(d).set_index(d)

    numeric = df.select_dtypes(include=np.number)
    X = numeric.drop(columns=[t], errors="ignore")
    y = numeric[t]
    mask = X.notna().all(axis=1) & y.notna()
    return X.loc[mask], y.loc[mask]


def metrics(y, p):
    mae = mean_absolute_error(y, p)
    rmse = np.sqrt(mean_squared_error(y, p))
    mape = np.mean(np.abs((y-p)/y))*100
    r2 = r2_score(y, p)
    return mae, rmse, mape, r2


def main():
    X, y = load_data()

    split = int(len(X)*0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    tscv = TimeSeriesSplit(n_splits=5)

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        tree_method="hist"
    )

    params = {
        "n_estimators":[200,400,600],
        "learning_rate":[0.01,0.05,0.1],
        "max_depth":[3,5,7],
        "min_child_weight":[1,3,5],
        "subsample":[0.8,1.0],
        "colsample_bytree":[0.8,1.0],
        "gamma":[0,0.1,0.3],
        "reg_alpha":[0,0.1,1],
        "reg_lambda":[1,5,10]
    }

    search = RandomizedSearchCV(
        model,
        params,
        n_iter=20,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)
    print(search.best_params_)

    best = XGBRegressor(
        **search.best_params_,
        objective="reg:squarederror",
        random_state=42
    )

    eval_set=[(X_train,y_train),(X_test,y_test)]

    try:
        best.fit(
            X_train,y_train,
            eval_set=eval_set,
            verbose=False
        )
    except TypeError:
        best.fit(X_train,y_train)

    pred = best.predict(X_test)

    mae,rmse,mape,r2 = metrics(y_test,pred)

    print("="*26)
    print("XGBOOST MODEL PERFORMANCE")
    print("="*26)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"MAPE : {mape:.2f}%")
    print(f"R²   : {r2:.4f}")
    print("="*26)

    pd.DataFrame({
        "Actual":y_test,
        "Predicted":pred
    }).to_csv("../../results/xgboost/XGBoost_Predictions.csv")

    pd.DataFrame({
        "Metric":["MAE","RMSE","MAPE","R2"],
        "Value":[mae,rmse,mape,r2]
    }).to_csv("../../results/xgboost/XGBoost_Evaluation_Metrics.csv",index=False)

    joblib.dump(best,"../../model/best_xgboost_model.pkl")

    fi=pd.DataFrame({
        "Feature":X.columns,
        "Importance":best.feature_importances_
    }).sort_values("Importance",ascending=False)

    fi.to_csv("../../results/xgboost/XGBoost_Feature_Importance.csv",index=False)

    plt.figure(figsize=(12,6),dpi=300)
    plt.plot(y_train.index,y_train,label="Training")
    plt.plot(y_test.index,y_test,label="Actual")
    plt.plot(y_test.index,pred,label="Predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig("../../results/xgboost/XGBoost_Forecast_Plot.png")

    residual=y_test-pred

    plt.figure(figsize=(8,5),dpi=300)
    sns.scatterplot(x=pred,y=residual)
    plt.axhline(0,color="red")
    plt.tight_layout()
    plt.savefig("../../results/xgboost/XGBoost_Residual_Plot.png")

    plt.figure(figsize=(8,5),dpi=300)
    sns.histplot(residual,kde=True)
    plt.tight_layout()
    plt.savefig("../../results/xgboost/XGBoost_Residual_Histogram.png")

    for imp in ["weight","gain","cover"]:
        plt.figure(figsize=(8,8),dpi=300)
        plot_importance(best,importance_type=imp,max_num_features=20)
        plt.tight_layout()
        plt.savefig(f"../../results/xgboost/XGBoost_Importance_{imp}.png")

    if SHAP_AVAILABLE:
        explainer=shap.TreeExplainer(best)
        sv=explainer.shap_values(X_test)

        shap.summary_plot(sv,X_test,show=False)
        plt.tight_layout()
        plt.savefig("../../results/xgboost/XGBoost_SHAP_Summary.png")
        plt.close()

        shap.summary_plot(sv,X_test,plot_type="bar",show=False)
        plt.tight_layout()
        plt.savefig("../../results/xgboost/XGBoost_SHAP_Bar.png")
        plt.close()

        top=fi.iloc[0]["Feature"]
        shap.dependence_plot(top,sv,X_test,show=False)
        plt.tight_layout()
        plt.savefig("../../results/xgboost/XGBoost_SHAP_Dependence.png")
        plt.close()

        try:
            ex=shap.Explanation(values=sv[0],
                                base_values=explainer.expected_value,
                                data=X_test.iloc[0],
                                feature_names=X_test.columns)
            shap.plots.waterfall(ex,show=False)
            plt.tight_layout()
            plt.savefig("../../results/xgboost/XGBoost_SHAP_Waterfall.png")
            plt.close()
        except Exception:
            pass
    else:
        perm=permutation_importance(best,X_test,y_test,n_repeats=10,random_state=42)
        pd.DataFrame({
            "Feature":X.columns,
            "PermutationImportance":perm.importances_mean
        }).sort_values("PermutationImportance",ascending=False)\
          .to_csv("../../results/xgboost/XGBoost_Permutation_Importance.csv",index=False)

    logging.info("Completed successfully.")


if __name__=="__main__":
    try:
        main()
    except Exception:
        logging.exception("Execution failed.")
        raise
