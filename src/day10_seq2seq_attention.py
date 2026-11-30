"""Day 10: Seq2Seq LSTM with attention for multi-horizon RetailMind demand forecasting.

Uses the same Rossmann weekly, single-store demand series as Day 9.
Only TensorFlow/Keras, NumPy, pandas, and Matplotlib are used.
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
HORIZON = 4
HOLDOUT_WEEKS = 8
SEED = 42

# Keeps the attention-inspection model created from the same connected
# Functional graph as the forecasting model.
_ATTENTION_PROBES = {}


def load_weekly_demand(train_path=TRAIN_PATH, store_path=STORE_PATH, store_id=None):
    """Reuse Day 9 data logic: merge Rossmann metadata and aggregate one store weekly."""
    train_path, store_path = Path(train_path), Path(store_path)
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Place Rossmann train.csv in data/.")
    if not store_path.exists():
        raise FileNotFoundError(f"Missing {store_path}. Place Rossmann store.csv in data/.")
    sales = pd.read_csv(train_path, parse_dates=["Date"])
    stores = pd.read_csv(store_path)
    required = {"Store", "Date", "Sales", "Open"}
    missing = required.difference(sales.columns)
    if missing:
        raise ValueError(f"train.csv is missing required columns: {sorted(missing)}")
    if "Store" not in stores.columns:
        raise ValueError("store.csv must contain a Store column.")
    data = sales.merge(stores, on="Store", how="left")
    data = data[(data["Open"].fillna(1) == 1) & (data["Sales"] >= 0)].copy()
    if data.empty:
        raise ValueError("No open-store sales rows remain after cleaning.")
    if store_id is None:
        store_id = int(data.groupby("Store")["Sales"].sum().idxmax())
    data = data[data["Store"] == int(store_id)].sort_values("Date")
    if data.empty:
        raise ValueError(f"No sales rows found for Store={store_id}.")
    weekly = (data.set_index("Date")["Sales"].resample("W").sum()
              .asfreq("W").fillna(0.0))
    frame = weekly.rename("Demand").to_frame()
    frame.index.name = "Date"
    return frame, int(store_id)


def make_seq2seq_windows(values, look_back=LOOK_BACK, horizon=HORIZON,
                         holdout=HOLDOUT_WEEKS):
    """Build multi-step windows; scaler is fitted only on pre-holdout history."""
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if horizon < 1 or holdout < horizon:
        raise ValueError("horizon must be >= 1 and holdout must be >= horizon.")
    split = len(values) - holdout
    if split <= look_back:
        raise ValueError(f"Need more than {look_back + holdout} observations; got {len(values)}.")
    train_values = values[:split]
    vmin, vmax = float(train_values.min()), float(train_values.max())
    scale = vmax - vmin
    if scale == 0:
        scale = 1.0
    scaled = (values - vmin) / scale

    # Training windows must have all target steps before the holdout.
    X_train, y_train = [], []
    for end in range(look_back, split - horizon + 1):
        X_train.append(scaled[end-look_back:end])
        y_train.append(scaled[end:end+horizon])

    # Rolling-origin test windows use only observed history before each forecast.
    # For the held-out horizon, this creates one forecast origin per complete horizon.
    X_test, y_test = [], []
    for start in range(split, len(values) - horizon + 1, horizon):
        X_test.append(scaled[start-look_back:start])
        y_test.append(scaled[start:start+horizon])

    if not X_train or not X_test:
        raise ValueError("Not enough observations to form train/test sequence windows.")
    X_train = np.asarray(X_train, dtype=np.float32)[..., None]
    y_train = np.asarray(y_train, dtype=np.float32)[..., None]
    X_test = np.asarray(X_test, dtype=np.float32)[..., None]
    y_test = np.asarray(y_test, dtype=np.float32)[..., None]
    scaler = {"min": vmin, "max": vmax, "scale": scale,
              "look_back": int(look_back), "horizon": int(horizon)}
    return X_train, y_train, X_test, y_test, scaler, int(split)


def build_attention_seq2seq(look_back=LOOK_BACK, horizon=HORIZON):
    """Encoder-decoder LSTM with additive attention over encoder time steps."""
    keras.utils.set_random_seed(SEED)
    encoder_inputs = keras.Input(shape=(look_back, 1), name="encoder_history")
    encoder_seq, state_h, state_c = layers.LSTM(
        64, return_sequences=True, return_state=True, name="encoder_lstm"
    )(encoder_inputs)

    # Repeat the final encoder state for each requested future step.
    repeated_context = layers.RepeatVector(horizon, name="repeat_decoder_context")(state_h)
    decoder_seq = layers.LSTM(
        64, return_sequences=True, name="decoder_lstm"
    )(repeated_context, initial_state=[state_h, state_c])

    # Attention: each decoder step attends to all encoder outputs.
    attention = layers.AdditiveAttention(name="temporal_attention")

    # Request the attention scores during the ORIGINAL layer call. This ensures
    # that the scores remain connected to encoder_inputs in the Keras graph.
    context_seq, attention_scores = attention(
        [decoder_seq, encoder_seq],
        return_attention_scores=True
    )

    combined = layers.Concatenate(name="attention_decoder_concat")(
        [decoder_seq, context_seq]
    )
    outputs = layers.TimeDistributed(
        layers.Dense(1), name="multi_week_demand"
    )(combined)

    model = keras.Model(
        inputs=encoder_inputs,
        outputs=outputs,
        name="retailmind_day10_seq2seq_attention"
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]
    )

    # Build the attention probe from tensors in the same graph as `model`.
    attention_probe = keras.Model(
        inputs=encoder_inputs,
        outputs=attention_scores,
        name="retailmind_day10_attention_probe"
    )
    _ATTENTION_PROBES[id(attention)] = attention_probe

    return model, attention


def train_seq2seq_model(model, X_train, y_train, epochs=40, batch_size=16):
    callbacks = [keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )]
    return model.fit(
        X_train, y_train, validation_split=0.15, shuffle=False,
        epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=1
    )


def inverse_scale(values, scaler):
    values = np.asarray(values, dtype=np.float32)
    return values * scaler["scale"] + scaler["min"]


def evaluate_multi_horizon(model, X_test, y_test, scaler):
    pred_scaled = model.predict(X_test, verbose=0)
    actual = inverse_scale(y_test.squeeze(-1), scaler)
    predicted = inverse_scale(pred_scaled.squeeze(-1), scaler)
    errors = actual - predicted
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mae_by_horizon": np.mean(np.abs(errors), axis=0).astype(float).tolist(),
        "rmse_by_horizon": np.sqrt(np.mean(errors ** 2, axis=0)).astype(float).tolist(),
        "actual": actual.tolist(),
        "predicted": predicted.tolist()
    }


def get_attention_weights(model, attention_layer, sample):
    """Return attention weights: (forecast horizon, encoder history steps)."""
    probe = _ATTENTION_PROBES.get(id(attention_layer))

    if probe is None:
        raise ValueError(
            "No attention probe was found for this layer. "
            "Build the model with build_attention_seq2seq() in the current "
            "kernel, then call get_attention_weights() using the returned "
            "attention layer."
        )

    sample = np.asarray(sample, dtype=np.float32)
    if sample.ndim == 2:
        sample = sample[..., None]
    if sample.ndim != 3 or sample.shape[0] < 1:
        raise ValueError(
            "sample must have shape (batch, look_back, 1) or "
            "(look_back, 1)."
        )

    # The probe is connected to the original encoder input graph.
    weights = probe.predict(sample, verbose=0)
    return np.asarray(weights[0], dtype=np.float32)


def plot_multi_horizon(metrics, output_path=None):
    actual = np.asarray(metrics["actual"])
    predicted = np.asarray(metrics["predicted"])
    horizon = actual.shape[1]
    actual_flat, predicted_flat = actual.reshape(-1), predicted.reshape(-1)
    fig, ax = plt.subplots(figsize=(11, 4))
    positions = np.arange(len(actual_flat))
    ax.plot(positions, actual_flat, marker="o", label="Actual")
    ax.plot(positions, predicted_flat, marker="o", label="Seq2Seq + attention")
    ax.set_title("Day 10 – Multi-horizon demand forecast")
    ax.set_xlabel("Forecasted week (flattened across test origins)")
    ax.set_ylabel("Weekly sales")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_attention(weights, output_path=None):
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(weights, aspect="auto", cmap="viridis")
    ax.set_title("Attention weights: forecast horizon vs historical week")
    ax.set_xlabel("Historical week in the 28-week input window")
    ax.set_ylabel("Forecast step")
    ax.set_yticks(range(weights.shape[0]), [f"Week +{i+1}" for i in range(weights.shape[0])])
    fig.colorbar(image, ax=ax, label="Attention weight")
    fig.tight_layout()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def load_day9_metrics(report_dir=REPORT_DIR):
    """Read Day 9 baseline metrics if present; return None when unavailable."""
    path = Path(report_dir) / "day9_forecast_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_day10_outputs(model, history, metrics, scaler, store_id,
                       model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "day10_seq2seq_attention.keras"
    model.save(model_path)
    metadata = {
        "store_id": int(store_id), "look_back": int(scaler["look_back"]),
        "horizon": int(scaler["horizon"]), "scaler": scaler
    }
    (report_dir / "day10_forecast_metadata.json").write_text(json.dumps(metadata, indent=4))
    summary = {k: v for k, v in metrics.items() if k not in ("actual", "predicted")}
    summary["store_id"] = int(store_id)
    (report_dir / "day10_forecast_metrics.json").write_text(json.dumps(summary, indent=4))
    (report_dir / "day10_forecast_predictions.json").write_text(
        json.dumps({"actual": metrics["actual"], "predicted": metrics["predicted"]}, indent=4)
    )
    if history is not None:
        (report_dir / "day10_training_history.json").write_text(
            json.dumps({k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=4)
        )
    return model_path
