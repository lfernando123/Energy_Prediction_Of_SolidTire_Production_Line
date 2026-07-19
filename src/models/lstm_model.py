import os
import logging
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)
from tensorflow.keras.optimizers import Adam

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

TIME_STEPS = 30
EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
LSTM1_UNITS = 128
LSTM2_UNITS = 64
DROPOUT = 0.20


def detect_columns(df):
    date_col = None
    for c in df.columns:
        if "date" in c.lower():
            date_col = c
            break
    if date_col is None:
        raise ValueError("Date column not found.")

    energy_cols = [c for c in df.columns if "energy" in c.lower()]
    if not energy_cols:
        raise ValueError("Energy column not found.")
    return date_col, energy_cols[0]


def create_sequences(x, y, steps):
    xs, ys = [], []
    for i in range(len(x) - steps):
        xs.append(x[i:i + steps])
        ys.append(y[i + steps])
    return np.array(xs), np.array(ys)


def permutation_importance(model, X, y, feature_names):
    base = mean_squared_error(y, model.predict(X, verbose=0).flatten())
    scores = []
    for i, f in enumerate(feature_names):
        temp = X.copy()
        flat = temp[:, :, i].copy()
        np.random.shuffle(flat)
        temp[:, :, i] = flat
        err = mean_squared_error(y, model.predict(temp, verbose=0).flatten())
        scores.append(err - base)
    return pd.DataFrame(
        {"Feature": feature_names, "Importance": scores}
    ).sort_values("Importance", ascending=False)


def main():
    try:
        df = pd.read_csv("../../data/processed/merged_energy_features.csv")

        date_col, target = detect_columns(df)

        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col)
        df.set_index(date_col, inplace=True)
        df.dropna(inplace=True)

        predictors = df.select_dtypes(include=np.number).columns.tolist()
        predictors.remove(target)

        X = df[predictors].values
        y = df[target].values.reshape(-1, 1)

        x_scaler = MinMaxScaler()
        y_scaler = MinMaxScaler()

        X = x_scaler.fit_transform(X)
        y = y_scaler.fit_transform(y)

        joblib.dump(
            {"x_scaler": x_scaler, "y_scaler": y_scaler},
            "../../model/lstm_scaler.pkl",
        )

        split = int(len(df) * 0.8)

        X_train = X[:split]
        X_test = X[split:]
        y_train = y[:split]
        y_test = y[split:]

        X_train_seq, y_train_seq = create_sequences(
            X_train, y_train, TIME_STEPS
        )
        X_test_seq, y_test_seq = create_sequences(
            X_test, y_test, TIME_STEPS
        )

        model = Sequential([
            LSTM(LSTM1_UNITS,
                 return_sequences=True,
                 input_shape=(TIME_STEPS, X_train_seq.shape[2])),
            Dropout(DROPOUT),
            LSTM(LSTM2_UNITS),
            Dropout(DROPOUT),
            Dense(32, activation="relu"),
            Dense(1)
        ])

        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss="mse"
        )

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=15,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                patience=5,
                factor=0.5
            ),
            ModelCheckpoint(
                "../../model/best_lstm_model.keras",
                save_best_only=True
            ),
        ]

        history = model.fit(
            X_train_seq,
            y_train_seq,
            validation_split=0.2,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )

        pred = model.predict(X_test_seq, verbose=0)

        pred_inv = y_scaler.inverse_transform(pred)
        actual_inv = y_scaler.inverse_transform(y_test_seq)

        mae = mean_absolute_error(actual_inv, pred_inv)
        rmse = np.sqrt(mean_squared_error(actual_inv, pred_inv))
        mape = mean_absolute_percentage_error(actual_inv, pred_inv) * 100
        r2 = r2_score(actual_inv, pred_inv)

        print("=" * 30)
        print("LSTM MODEL PERFORMANCE")
        print("=" * 30)
        print(f"MAE  : {mae:.4f}")
        print(f"RMSE : {rmse:.4f}")
        print(f"MAPE : {mape:.2f}%")
        print(f"R²   : {r2:.4f}")
        print("=" * 30)

        metrics = pd.DataFrame({
            "Metric": ["MAE", "RMSE", "MAPE", "R2"],
            "Value": [mae, rmse, mape, r2]
        })
        metrics.to_csv("../../results/lstm/LSTM_Evaluation_Metrics.csv", index=False)

        pred_df = pd.DataFrame({
            "Actual": actual_inv.flatten(),
            "Predicted": pred_inv.flatten()
        })
        pred_df.to_csv("../../results/lstm/LSTM_Predictions.csv", index=False)

        sns.set_style("whitegrid")

        plt.figure(figsize=(12,5))
        plt.plot(actual_inv, label="Actual")
        plt.plot(pred_inv, label="Predicted")
        plt.legend()
        plt.tight_layout()
        plt.savefig("../../results/lstm/Actual_vs_Predicted.png")
        plt.close()

        residuals = actual_inv.flatten()-pred_inv.flatten()

        for name, plotter in [
            ("Residual_Histogram.png", lambda: sns.histplot(residuals, kde=True)),
            ("Residual_Density.png", lambda: sns.kdeplot(residuals, fill=True))
        ]:
            plt.figure(figsize=(8,5))
            plotter()
            plt.tight_layout()
            plt.savefig(f"../../results/lstm/{name}")
            plt.close()

        plt.figure(figsize=(8,5))
        plt.scatter(pred_inv, residuals)
        plt.axhline(0,color="red")
        plt.tight_layout()
        plt.savefig("../../results/lstm/Residual_Plot.png")
        plt.close()

        plt.figure(figsize=(10,5))
        plt.plot(history.history["loss"], label="Train")
        plt.plot(history.history["val_loss"], label="Validation")
        plt.legend()
        plt.tight_layout()
        plt.savefig("../../results/lstm/Training_History.png")
        plt.close()

        imp = permutation_importance(
            model,
            X_test_seq,
            y_test_seq,
            predictors
        )

        plt.figure(figsize=(10,6))
        sns.barplot(data=imp, x="Importance", y="Feature")
        plt.tight_layout()
        plt.savefig("../../results/lstm/Permutation_Feature_Importance.png")
        plt.close()

        logging.info("Completed successfully.")

    except Exception:
        logging.exception("Execution failed.")
        raise


if __name__ == "__main__":
    main()
