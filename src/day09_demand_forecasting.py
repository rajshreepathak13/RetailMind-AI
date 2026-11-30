"""Day 9: RNN/LSTM demand forecasting for RetailMind AI.

Dataset supported: Kaggle Rossmann Store Sales.
Expected files:
    data/train.csv
    data/store.csv

The module keeps data preparation, windowing, model creation, training,
evaluation, plotting, and artifact saving outside the notebook.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TRAIN_PATH = DATA_DIR / "train.csv"
STORE_PATH = DATA_DIR / "store.csv"

LOOK_BACK = 28
HOLDOUT_WEEKS = 8
SEED = 42


def load_and_prepare_sales(train_path=TRAIN_PATH, store_path=STORE_PATH,
                           store_id=None, resample_rule="W"):
    """Load Rossmann files, merge store metadata, and aggregate daily sales.

    Rossmann has store-level sales, not product-level sales. If store_id is
    supplied, only that store is returned; otherwise the busiest store is used.
    Closed days are excluded because their zero sales are not demand observations.
    """
    train_path, store_path = Path(train_path), Path(store_path)
    if not train_path.exists():
        raise FileNotFoundError(
            f"Missing {train_path}. Download Rossmann train.csv from Kaggle "
            "and place it in the project's data/ folder."
        )
    if not store_path.exists():
        raise FileNotFoundError(
            f"Missing {store_path}. Download Rossmann store.csv and place it "
            "in the project's data/ folder."
        )

    sales = pd.read_csv(train_path, parse_dates=["Date"])
    stores = pd.read_csv(store_path)
    required = {"Store", "Date", "Sales", "Open"}
    missing = required.difference(sales.columns)
    if missing:
        raise ValueError(f"train.csv is missing required columns: {sorted(missing)}")
    if "Store" not in stores.columns:
        raise ValueError("store.csv must contain a 'Store' column.")

    data = sales.merge(stores, on="Store", how="left")
    data = data[(data["Open"].fillna(1) == 1) & (data["Sales"] >= 0)].copy()
    if data.empty:
        raise ValueError("No open-store sales rows remain after cleaning.")

    if store_id is None:
        store_id = int(data.groupby("Store")["Sales"].sum().idxmax())
    data = data[data["Store"] == int(store_id)].sort_values("Date")
    if data.empty:
        raise ValueError(f"No sales rows found for Store={store_id}.")

    series = (data.set_index("Date")["Sales"]
              .resample(resample_rule).sum()
              .asfreq(resample_rule).fillna(0.0))
    frame = series.rename("Demand").to_frame()
    frame.index.name = "Date"
    return frame, int(store_id)


def create_supervised_windows(values, look_back=LOOK_BACK, holdout=HOLDOUT_WEEKS):
    """Create look-back windows and a chronological recent-period test split.

    Scaling parameters are fitted on the training portion only to avoid leakage.
    Returns X_train, y_train, X_test, y_test, scale_info, split_index.
    """
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(values) <= look_back + holdout:
        raise ValueError(
            f"Need more than {look_back + holdout} time steps; got {len(values)}. "
            "Use a longer sales history or reduce LOOK_BACK/HOLDOUT_WEEKS."
        )
    split_index = len(values) - holdout
    train_values = values[:split_index]
    vmin, vmax = float(train_values.min()), float(train_values.max())
    scale = vmax - vmin
    if scale == 0:
        scale = 1.0
    scaled = (values - vmin) / scale

    X, y, target_positions = [], [], []
    for i in range(look_back, len(scaled)):
        X.append(scaled[i-look_back:i])
        y.append(scaled[i])
        target_positions.append(i)
    X = np.asarray(X, dtype=np.float32)[..., np.newaxis]
    y = np.asarray(y, dtype=np.float32)
    target_positions = np.asarray(target_positions)

    train_mask = target_positions < split_index
    test_mask = target_positions >= split_index
    scale_info = {"min": vmin, "max": vmax, "scale": scale,
                  "look_back": int(look_back)}
    return (X[train_mask], y[train_mask], X[test_mask], y[test_mask],
            scale_info, int(split_index))


def build_lstm_model(look_back=LOOK_BACK):
    """Build a compact LSTM regressor for one-step-ahead demand forecasting."""
    keras.utils.set_random_seed(SEED)
    model = keras.Sequential([
        layers.Input(shape=(look_back, 1)),
        layers.LSTM(64, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dense(16, activation="relu"),
        layers.Dense(1)
    ], name="retailmind_day9_lstm")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="mse", metrics=["mae"])
    return model


def train_lstm_model(model, X_train, y_train, epochs=30, batch_size=32):
    """Train with a chronological validation tail and early stopping."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
    ]
    return model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=1
    )


def inverse_scale(values, scale_info):
    values = np.asarray(values, dtype=np.float32)
    return values * scale_info["scale"] + scale_info["min"]


def evaluate_forecast(model, X_test, y_test, scale_info):
    """Return MAE/RMSE in original sales units plus actual/predicted arrays."""
    pred_scaled = model.predict(X_test, verbose=0).reshape(-1)
    actual = inverse_scale(y_test, scale_info)
    predicted = inverse_scale(pred_scaled, scale_info)
    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    return {"mae": mae, "rmse": rmse,
            "actual": actual.tolist(), "predicted": predicted.tolist()}


def plot_forecast(actual, predicted, output_path=None):
    """Plot actual versus predicted demand for the held-out recent weeks."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(actual, label="Actual demand", marker="o")
    ax.plot(predicted, label="Predicted demand", marker="o")
    ax.set_title("Day 9 – LSTM Demand Forecast (test period)")
    ax.set_xlabel("Test week")
    ax.set_ylabel("Sales")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def save_day9_outputs(model, history, metrics, scale_info, store_id,
                      model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    """Save trained model, scaling metadata, metrics, and training history."""
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / "day9_lstm_demand_forecasting.keras")
    metadata = {
        "store_id": int(store_id),
        "look_back": int(scale_info["look_back"]),
        "scaler": scale_info,
        "mae": float(metrics["mae"]),
        "rmse": float(metrics["rmse"])
    }
    (report_dir / "day9_forecast_metadata.json").write_text(
        json.dumps(metadata, indent=4)
    )
    (report_dir / "day9_forecast_metrics.json").write_text(
        json.dumps({"store_id": int(store_id),
                    "mae": float(metrics["mae"]),
                    "rmse": float(metrics["rmse"])}, indent=4)
    )
    if history is not None:
        history_data = {
            key: [float(v) for v in values]
            for key, values in history.history.items()
        }
        (report_dir / "day9_training_history.json").write_text(
            json.dumps(history_data, indent=4)
        )
    return model_dir / "day9_lstm_demand_forecasting.keras"
