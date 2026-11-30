"""RetailMind Day 5: Keras ANN churn model and classical champion benchmark."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.model_selection import train_test_split
from src.day01_pipeline import get_project_paths, make_preprocessor
from src.day03_tuning import load_day2_split

RANDOM_STATE = 42

def run_mnist_warmup(epochs=3):
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train.astype("float32") / 255.0, x_test.astype("float32") / 255.0
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28)), tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=epochs, batch_size=128, validation_split=0.1, verbose=1)
    return model.evaluate(x_test, y_test, verbose=0)

def transform_for_ann(X_train, X_test):
    preprocessor = make_preprocessor(X_train)
    train = preprocessor.fit_transform(X_train)
    test = preprocessor.transform(X_test)
    if hasattr(train, "toarray"):
        train, test = train.toarray(), test.toarray()
    return (np.asarray(train, dtype="float32"),
            np.asarray(test, dtype="float32"), preprocessor)

def build_ann(input_dim):
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.20),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")]
    )
    return model

def train_ann(model, X_train, y_train, epochs=50, batch_size=32):
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train)
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)
    return model.fit(X_fit, y_fit, validation_data=(X_val, y_val),
                     epochs=epochs, batch_size=batch_size,
                     callbacks=[callback], verbose=1)

def evaluate_ann(model, X_test, y_test, threshold=0.5):
    probabilities = model.predict(X_test, verbose=0).ravel()
    predictions = (probabilities >= threshold).astype("int32")
    metrics = {
        "Model": "ANN",
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-Score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }
    return metrics, predictions, probabilities, confusion_matrix(y_test, predictions)

def save_day5_outputs(model, preprocessor, history, comparison, paths):
    model_path = paths["models"] / "churn_ann_v5.keras"
    prep_path = paths["models"] / "churn_ann_preprocessor_v5.joblib"
    model.save(model_path); joblib.dump(preprocessor, prep_path)
    comparison.to_csv(paths["reports"] / "day5_ann_comparison.csv", index=False)
    pd.DataFrame(history.history).to_csv(paths["reports"] / "day5_ann_training_history.csv", index=False)
    with open(paths["reports"] / "day5_ann_metrics.json", "w", encoding="utf-8") as f:
        json.dump(comparison.to_dict(orient="records"), f, indent=2)
    return model_path, prep_path
