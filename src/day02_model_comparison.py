"""RetailMind Day 2: compare Decision Tree, Random Forest and SVM."""

from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from src.day01_pipeline import (
    RANDOM_STATE, DATA_FILENAME, get_project_paths, load_telco_data,
    prepare_features_target, split_data, make_preprocessor,
    evaluate_classifier, load_day1_model
)


def build_day2_models():
    """Model settings from the Day 2 implementation/instructions."""
    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def recreate_day1_split(project_root=None):
    """Recreate the exact Day 1 cleaning, feature/target and split steps."""
    paths = get_project_paths(project_root)
    df = load_telco_data(paths["data"] / DATA_FILENAME)
    X, y = prepare_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return X_train, X_test, y_train, y_test


def train_day2_models(X_train, y_train):
    """Fit each Day 2 classifier using Day 1's identical preprocessing recipe."""
    fitted = {}
    for name, estimator in build_day2_models().items():
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("classifier", estimator),
        ])
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
    return fitted


def run_day2(project_root=None):
    paths = get_project_paths(project_root)
    X_train, X_test, y_train, y_test = recreate_day1_split(paths["root"])

    # Load and evaluate the persisted Day 1 baseline on the identical holdout rows.
    baseline = load_day1_model(paths["root"])
    baseline_metrics = evaluate_classifier(
        baseline, X_test, y_test, "Logistic Regression (Day 1)"
    )

    fitted_models = train_day2_models(X_train, y_train)
    rows = [baseline_metrics]
    for name, model in fitted_models.items():
        rows.append(evaluate_classifier(model, X_test, y_test, name))

    results = pd.DataFrame(rows)
    results.to_csv(paths["reports"] / "day2_comparison.csv", index=False)

    # Day 2 champion is selected among the three Day 2 models (not the Day 1 baseline).
    day2_only = results[results["Model"].isin(fitted_models)].sort_values(
        ["Recall", "ROC-AUC"], ascending=False
    ).reset_index(drop=True)
    champion_name = day2_only.loc[0, "Model"]
    champion = fitted_models[champion_name]

    for name, model in fitted_models.items():
        filename = {
            "Decision Tree": "day2_decision_tree.pkl",
            "Random Forest": "day2_random_forest.pkl",
            "SVM": "day2_svm.pkl",
        }[name]
        joblib.dump(model, paths["models"] / filename)

    champion_path = paths["models"] / "day2_champion.pkl"
    joblib.dump(champion, champion_path)

    y_pred = champion.predict(X_test)
    report = classification_report(
        y_test, y_pred, target_names=["No Churn", "Churn"],
        output_dict=True, zero_division=0
    )
    with open(paths["reports"] / "day2_champion_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=["Actual No Churn", "Actual Churn"],
        columns=["Predicted No Churn", "Predicted Churn"],
    ).to_csv(paths["reports"] / "day2_champion_confusion_matrix.csv")

    return {
        "results": results.sort_values(["Recall", "ROC-AUC"], ascending=False).reset_index(drop=True),
        "day2_only_results": day2_only,
        "champion_name": champion_name,
        "champion_model": champion,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "X_test": X_test,
        "y_test": y_test,
        "models": fitted_models,
        "baseline_metrics": baseline_metrics,
        "champion_path": champion_path,
    }
