"""RetailMind Day 3: hyperparameter tuning and bias-variance diagnostics."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, learning_curve
from sklearn.metrics import confusion_matrix, classification_report
from src.day01_pipeline import (
    get_project_paths, load_telco_data, prepare_features_target,
    split_data, make_preprocessor, evaluate_classifier
)

RANDOM_STATE = 42

def load_day2_split(project_root=None):
    paths = get_project_paths(project_root)
    df = load_telco_data(paths["data"] / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    X, y = prepare_features_target(df)
    return (*split_data(X, y), paths)

def tune_day3_models(X_train, y_train, cv=5, n_jobs=-1):
    """Tune Decision Tree and Random Forest on training data only, optimizing recall."""
    candidates = {
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {"classifier__max_depth": [4, 6, 8, None],
             "classifier__min_samples_split": [2, 10, 20],
             "classifier__min_samples_leaf": [1, 5, 10]}
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"classifier__n_estimators": [150, 250],
             "classifier__max_depth": [8, 12, None],
             "classifier__min_samples_split": [2, 10],
             "classifier__min_samples_leaf": [1, 3]}
        )
    }
    searches = {}
    rows = []
    for name, (estimator, grid) in candidates.items():
        pipe = Pipeline([("preprocessor", make_preprocessor(X_train)),
                         ("classifier", estimator)])
        search = GridSearchCV(pipe, grid, scoring="recall", cv=cv,
                              n_jobs=n_jobs, refit=True, return_train_score=True)
        search.fit(X_train, y_train)
        searches[name] = search
        rows.append({"Model": name, "Best CV Recall": search.best_score_,
                     "Best Parameters": json.dumps(search.best_params_, default=str)})
    return searches, pd.DataFrame(rows).sort_values("Best CV Recall", ascending=False)

def compare_tuned_models(searches, X_train, y_train, X_test, y_test):
    rows, fitted = [], {}
    for name, search in searches.items():
        model = search.best_estimator_
        fitted[name] = model
        row = evaluate_classifier(model, X_test, y_test, name)
        row["Best CV Recall"] = search.best_score_
        rows.append(row)
    comparison = pd.DataFrame(rows).sort_values(
        ["Recall", "ROC-AUC"], ascending=False).reset_index(drop=True)
    return comparison, fitted

def plot_learning_curve(model, X, y, output_path, cv=5):
    sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring="recall",
        train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1
    )
    train_mean, val_mean = train_scores.mean(axis=1), val_scores.mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, train_mean, marker="o", label="Training recall")
    ax.plot(sizes, val_mean, marker="o", label="Cross-validation recall")
    ax.set(title="Day 3 Learning Curve", xlabel="Training examples", ylabel="Recall")
    ax.set_ylim(0, 1); ax.legend(); fig.tight_layout()
    fig.savefig(output_path, dpi=150); plt.show()
    return pd.DataFrame({"Training examples": sizes, "Training recall": train_mean,
                         "Validation recall": val_mean})

def save_day3_outputs(champion_name, champion, comparison, searches, paths):
    model_path = paths["models"] / "churn_v3.joblib"
    joblib.dump(champion, model_path)
    comparison.to_csv(paths["reports"] / "day3_tuning_results.csv", index=False)
    params = {name: search.best_params_ for name, search in searches.items()}
    with open(paths["reports"] / "day3_best_parameters.json", "w", encoding="utf-8") as f:
        json.dump({"champion": champion_name, "parameters": params}, f, indent=2, default=str)
    return model_path
