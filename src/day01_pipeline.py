"""RetailMind Day 1: end-to-end churn baseline and prediction helper."""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_FILENAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def get_project_paths(project_root=None):
    root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    if root.name == "notebooks":
        root = root.parent
    paths = {
        "root": root,
        "data": root / "data",
        "src": root / "src",
        "models": root / "models",
        "reports": root / "reports",
        "notebooks": root / "notebooks",
    }
    for key in ("models", "reports"):
        paths[key].mkdir(parents=True, exist_ok=True)
    return paths


def load_telco_data(data_path):
    """Load the CSV and inspect basic dataset quality."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Place the Kaggle CSV in RetailMind/data/."
        )
    df = pd.read_csv(data_path)
    required = {"Churn", "customerID", "TotalCharges"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def inspect_dataset(df):
    """Return reusable inspection outputs for the notebook."""
    return {
        "shape": df.shape,
        "head": df.head(),
        "info": df.info(),
        "descriptive_statistics": df.describe(include="all").T,
        "missing_values": df.isna().sum().sort_values(ascending=False),
        "target_counts": df["Churn"].value_counts(),
        "target_proportions": df["Churn"].value_counts(normalize=True),
    }


def prepare_features_target(df):
    """Drop identifier, map churn No/Yes to 0/1, and return X and y."""
    X = df.drop(columns=["Churn", "customerID"]).copy()
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected values found in Churn; expected only 'No' and 'Yes'.")
    return X, y.astype("int32")


def split_data(X, y, test_size=0.20, random_state=RANDOM_STATE):
    """Create the fixed, stratified holdout split used by Days 1 and 2."""
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )


def make_preprocessor(X_reference):
    """Day 1 preprocessing: median+scaler for numeric; mode+one-hot for categorical."""
    numeric_columns = X_reference.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X_reference.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns),
        ("cat", categorical_pipeline, categorical_columns),
    ])


def build_baseline_model(X_train):
    """Build the Day 1 Logistic Regression baseline pipeline."""
    return Pipeline([
        ("preprocessor", make_preprocessor(X_train)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def evaluate_classifier(model, X_eval, y_eval, model_name):
    """Evaluate positive class (Churn=1), matching the Day 1 metric definitions."""
    predictions = model.predict(X_eval)
    probabilities = model.predict_proba(X_eval)[:, 1]
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_eval, predictions),
        "Precision": precision_score(y_eval, predictions, zero_division=0),
        "Recall": recall_score(y_eval, predictions, zero_division=0),
        "F1-Score": __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(
            y_eval, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_eval, probabilities),
    }


def train_day1_baseline(X_train, y_train):
    model = build_baseline_model(X_train)
    model.fit(X_train, y_train)
    return model


def save_day1_artifacts(model, metrics, project_root=None):
    paths = get_project_paths(project_root)
    model_path = paths["models"] / "churn_pipeline.pkl"
    metrics_path = paths["reports"] / "day1_baseline_metrics.csv"
    joblib.dump(model, model_path)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    return {"model_path": model_path, "metrics_path": metrics_path}


def load_day1_model(project_root=None):
    paths = get_project_paths(project_root)
    model_path = paths["models"] / "churn_pipeline.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Day 1 model not found at {model_path}. Run the Day 1 notebook first."
        )
    return joblib.load(model_path)


def predict_churn(customer_records, model=None, project_root=None):
    """Predict churn for one record or a DataFrame of customer records.

    customer_records must contain the same predictor columns used in training.
    Do not include customerID or Churn.
    """
    if model is None:
        model = load_day1_model(project_root)
    if isinstance(customer_records, dict):
        customer_records = pd.DataFrame([customer_records])
    if not isinstance(customer_records, pd.DataFrame):
        raise TypeError("customer_records must be a dictionary or pandas DataFrame.")
    predictions = model.predict(customer_records)
    probabilities = model.predict_proba(customer_records)[:, 1]
    return pd.DataFrame({
        "churn_prediction": predictions.astype(int),
        "churn_probability": probabilities,
        "prediction_label": ["Churn" if value == 1 else "No Churn" for value in predictions],
    })


def save_day1_reports(model, X_test, y_test, project_root=None):
    paths = get_project_paths(project_root)
    predictions = model.predict(X_test)
    report = classification_report(
        y_test, predictions, target_names=["No Churn", "Churn"],
        output_dict=True, zero_division=0
    )
    pd.DataFrame(confusion_matrix(y_test, predictions)).to_csv(
        paths["reports"] / "day1_confusion_matrix.csv", index=False
    )
    pd.DataFrame(report).transpose().to_csv(
        paths["reports"] / "day1_classification_report.csv"
    )
    return report
