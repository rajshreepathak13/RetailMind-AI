"""Day 7: MobileNetV2 transfer learning with Keras Fashion-MNIST."""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SPLIT_PATH = DATA_DIR / "fashion_mnist_split.json"
CLASS_NAMES_PATH = DATA_DIR / "fashion_mnist_class_names.json"
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]
SEED = 42
IMAGE_SIZE = 96
BATCH_SIZE = 64


def load_fashion_mnist():
    """Load Fashion-MNIST directly from tf.keras; return four arrays."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
    return x_train, y_train.astype("int64"), x_test, y_test.astype("int64")


def get_or_create_split(y_train, y_test, validation_size=0.10, random_state=SEED):
    """Reuse Day 6's saved train/validation indices when available.

    If the Day 6 split file does not contain those indices, create a reproducible
    stratified split and save it using the keys consumed by Day 6/Day 8.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    split = {}
    if SPLIT_PATH.exists():
        try:
            split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            split = {}

    train_idx = split.get("cnn_training_indices_from_train")
    val_idx = split.get("validation_indices_from_train")
    valid = (
        train_idx is not None and val_idx is not None
        and len(train_idx) + len(val_idx) == len(y_train)
        and len(split.get("test_indices", list(range(len(y_test))))) == len(y_test)
    )
    if not valid:
        indices = np.arange(len(y_train))
        train_idx, val_idx = train_test_split(
            indices, test_size=validation_size, random_state=random_state,
            stratify=y_train
        )
        split.update({
            "train_indices": list(range(len(y_train))),
            "test_indices": list(range(len(y_test))),
            "cnn_training_indices_from_train": train_idx.tolist(),
            "validation_indices_from_train": val_idx.tolist(),
            "random_state": random_state,
            "validation_size": validation_size,
            "dataset": "Fashion-MNIST loaded using tensorflow.keras.datasets.fashion_mnist"
        })
        SPLIT_PATH.write_text(json.dumps(split, indent=2), encoding="utf-8")

    CLASS_NAMES_PATH.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")
    return np.asarray(train_idx), np.asarray(val_idx)


def _resize_rgb_preprocess(image, label):
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    image = tf.image.grayscale_to_rgb(image)
    image = preprocess_input(image * 255.0)
    return image, label


def prepare_for_mobilenet(x, y, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
                          shuffle=False):
    """Resize grayscale Fashion-MNIST to RGB and build a tf.data pipeline."""
    global IMAGE_SIZE
    IMAGE_SIZE = image_size
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_resize_rgb_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_transfer_model(image_size=IMAGE_SIZE, num_classes=10):
    """Create a frozen ImageNet MobileNetV2 feature extractor and classifier."""
    backbone = MobileNetV2(
        weights="imagenet", include_top=False,
        input_shape=(image_size, image_size, 3)
    )
    backbone.trainable = False
    inputs = keras.Input(shape=(image_size, image_size, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="retailmind_day7_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )
    return model, backbone


def train_transfer_model(model, train_ds, val_ds, epochs=5):
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
    ]
    return model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks
    )


def evaluate_transfer_model(model, test_ds, y_test=None, class_names=CLASS_NAMES):
    """Evaluate and return metrics, predictions and confusion matrix."""
    loss, accuracy = model.evaluate(test_ds, verbose=0)
    probabilities = model.predict(test_ds, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    if y_test is None:
        y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    else:
        y_true = np.asarray(y_test)
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=list(range(len(class_names)))
        ).tolist(),
        "classification_report": classification_report(
            y_true, predictions, labels=list(range(len(class_names))),
            target_names=class_names, output_dict=True, zero_division=0
        ),
        "y_true": y_true.tolist(),
        "y_pred": predictions.tolist()
    }


def save_day7_outputs(model, history, evaluation, day6_accuracy=None,
                      models_dir=None, reports_dir=None):
    """Save model and metrics in the existing RetailMind folders."""
    models_dir = Path(models_dir) if models_dir else MODEL_DIR
    reports_dir = Path(reports_dir) if reports_dir else REPORT_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "day7_transfer_learning.keras"
    metrics_path = reports_dir / "day7_transfer_metrics.json"
    predictions_path = reports_dir / "day7_transfer_predictions.json"
    model.save(model_path)
    payload = {k: v for k, v in evaluation.items() if k not in {"y_true", "y_pred"}}
    payload["day6_cnn_accuracy"] = day6_accuracy
    payload["day7_transfer_accuracy"] = evaluation["accuracy"]
    payload["comparison"] = (
        "Day 7 transfer learning improved accuracy"
        if day6_accuracy is not None and evaluation["accuracy"] > day6_accuracy
        else "Day 7 transfer learning did not exceed Day 6 accuracy"
        if day6_accuracy is not None else "Day 6 accuracy not supplied"
    )
    payload["training_history"] = {
        key: [float(v) for v in values] for key, values in history.history.items()
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    predictions_path.write_text(json.dumps({
        "y_true": evaluation["y_true"], "y_pred": evaluation["y_pred"]
    }), encoding="utf-8")
    return model_path, metrics_path, predictions_path
