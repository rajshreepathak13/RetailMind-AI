"""Day 6: CNN image classification using Keras Fashion-MNIST."""

from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

SEED = 42
BATCH_SIZE = 128


def load_fashion_mnist():
    """Load Fashion-MNIST from Keras, normalize pixels, and add channel dimension."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train.astype("int64")), (x_test, y_test.astype("int64"))


def create_or_load_split(y_train, y_test, validation_size=0.10, random_state=SEED,
                         data_dir=None):
    """Save and return the reproducible train/validation/test index split."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[1] / "data"
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    split_path = data_dir / "fashion_mnist_split.json"
    class_names_path = data_dir / "fashion_mnist_class_names.json"

    if split_path.exists() and class_names_path.exists():
        try:
            saved = json.loads(split_path.read_text(encoding="utf-8"))
            if (len(saved.get("train_indices", [])) + len(saved.get("validation_indices", []))
                    == len(y_train)
                    and len(saved.get("test_indices", [])) == len(y_test)):
                return saved, json.loads(class_names_path.read_text(encoding="utf-8"))
        except (ValueError, KeyError, OSError):
            pass

    indices = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train
    )

    split = {
        "train_indices": train_idx.tolist(),
        "validation_indices": val_idx.tolist(),
        "test_indices": list(range(len(y_test))),
        "random_state": random_state,
        "validation_size": validation_size,
        "dataset": "Fashion-MNIST loaded using tensorflow.keras.datasets.fashion_mnist"
    }

    split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")
    class_names_path.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")
    return split, CLASS_NAMES


def make_train_val_split(x_train, y_train, validation_size=0.10, random_state=SEED):
    """Create a stratified, reproducible split from the official Keras training set."""
    indices = np.arange(len(y_train))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train
    )
    return (
        x_train[train_idx], x_train[val_idx],
        y_train[train_idx], y_train[val_idx],
        train_idx.tolist(), val_idx.tolist()
    )


def make_datasets(x_train, y_train, x_val, y_val, x_test, y_test,
                  batch_size=BATCH_SIZE):
    """Create tf.data datasets; apply augmentation only to training images."""
    augmentation = keras.Sequential([
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomRotation(0.04)
    ], name="fashion_mnist_augmentation")

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(
        buffer_size=len(x_train), seed=SEED, reshuffle_each_iteration=True
    )
    train_ds = train_ds.map(
        lambda image, label: (augmentation(image, training=True), label),
        num_parallel_calls=tf.data.AUTOTUNE
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    test_ds = test_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


def build_cnn(input_shape=(28, 28, 1), num_classes=10):
    """Build a CNN from scratch for 10 Fashion-MNIST categories."""
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.30),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.20),
        layers.Dense(num_classes, activation="softmax")
    ], name="retailmind_day6_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def train_cnn(model, train_ds, val_ds, epochs=10):
    """Train the CNN with early stopping."""
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
    ]
    return model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks
    )


def evaluate_classifier(model, x_test, y_test):
    """Evaluate the model and return loss, accuracy, predictions and reports."""
    test_loss, test_accuracy = model.evaluate(
        x_test, y_test, batch_size=BATCH_SIZE, verbose=0
    )
    probabilities = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    return {
        "loss": float(test_loss),
        "accuracy": float(test_accuracy),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=list(range(10))
        ).tolist(),
        "classification_report": classification_report(
            y_test, predictions,
            labels=list(range(10)),
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0
        ),
        "y_true": y_test.tolist(),
        "y_pred": predictions.tolist()
    }


def save_day6_outputs(model, history, evaluation, models_dir=None, reports_dir=None):
    """Save the trained model, training history, and evaluation metrics."""
    project_root = Path(__file__).resolve().parents[1]
    models_dir = Path(models_dir) if models_dir else project_root / "models"
    reports_dir = Path(reports_dir) if reports_dir else project_root / "reports"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "day6_cnn.keras"
    model.save(model_path)

    metrics_to_save = {
        key: value for key, value in evaluation.items()
        if key not in {"y_true", "y_pred"}
    }
    metrics_to_save["training_history"] = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }

    metrics_path = reports_dir / "day6_cnn_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_to_save, indent=2), encoding="utf-8"
    )

    predictions_path = reports_dir / "day6_cnn_predictions.json"
    predictions_path.write_text(json.dumps({
        "y_true": evaluation["y_true"],
        "y_pred": evaluation["y_pred"]
    }), encoding="utf-8")

    return model_path, metrics_path, predictions_path
