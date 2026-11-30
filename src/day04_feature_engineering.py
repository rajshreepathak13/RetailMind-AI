"""RetailMind Day 4: domain feature engineering, feature selection and ensembles."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, classification_report
from xgboost import XGBClassifier

from src.day01_pipeline import get_project_paths, evaluate_classifier
from src.day03_tuning import load_day2_split

RANDOM_STATE = 42

class RetailFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create customer-tenure, charge-ratio, contract and service-count features."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        if "tenure" in X:
            X["tenure_bucket"] = pd.cut(
                pd.to_numeric(X["tenure"], errors="coerce"),
                bins=[-1, 6, 12, 24, 48, 72],
                labels=["0-6", "7-12", "13-24", "25-48", "49-72"]
            ).astype("object")
        if {"MonthlyCharges", "tenure", "TotalCharges"}.issubset(X.columns):
            monthly = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
            tenure = pd.to_numeric(X["tenure"], errors="coerce")
            total = pd.to_numeric(X["TotalCharges"], errors="coerce")
            expected = monthly * tenure
            X["total_to_expected_charge_ratio"] = total / expected.replace(0, np.nan)
            X["average_monthly_charge"] = total / tenure.replace(0, np.nan)
        service_cols = [c for c in [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
        ] if c in X.columns]
        if service_cols:
            X["service_count"] = sum((X[c].astype(str) == "Yes").astype(int) for c in service_cols)
        if "Contract" in X:
            X["is_month_to_month"] = (X["Contract"] == "Month-to-month").astype(int)
        if "PaperlessBilling" in X:
            X["paperless_billing_flag"] = (X["PaperlessBilling"] == "Yes").astype(int)
        return X

def build_day4_pipeline(X_train, estimator, selection_k=40):
    engineered = RetailFeatureEngineer().fit_transform(X_train)
    numeric = engineered.select_dtypes(include=["number"]).columns.tolist()
    categorical = engineered.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                             ("scaler", StandardScaler())])
    categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                 ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([("num", numeric_pipe, numeric),
                                      ("cat", categorical_pipe, categorical)])
    # SelectKBest is fitted inside the pipeline to avoid CV leakage.
    return Pipeline([("feature_engineering", RetailFeatureEngineer()),
                     ("preprocessor", preprocessor),
                     ("feature_selection", SelectKBest(f_classif, k=selection_k)),
                     ("classifier", estimator)])

def train_day4_models(X_train, y_train, X_test, y_test):
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    estimators = {
        "Random Forest Day 4": RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_split=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=250, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=neg / max(pos, 1), eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1)
    }
    results, models = [], {}
    for name, estimator in estimators.items():
        pipe = build_day4_pipeline(X_train, estimator, selection_k=40)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="recall", n_jobs=1)
        pipe.fit(X_train, y_train)
        row = evaluate_classifier(pipe, X_test, y_test, name)
        row["CV Recall"] = cv_scores.mean()
        row["CV Recall Std"] = cv_scores.std()
        results.append(row); models[name] = pipe
    return (pd.DataFrame(results).sort_values(
        ["CV Recall", "ROC-AUC"], ascending=False).reset_index(drop=True), models)

def select_phase1_champion(day3_model, day4_models, X_test, y_test):
    candidates = {"Day 3 Tuned Champion": day3_model, **day4_models}
    rows = [evaluate_classifier(model, X_test, y_test, name)
            for name, model in candidates.items()]
    table = pd.DataFrame(rows).sort_values(
        ["Recall", "ROC-AUC"], ascending=False).reset_index(drop=True)
    name = table.loc[0, "Model"]
    return name, candidates[name], table

def save_day4_outputs(champion_name, champion, comparison, paths):
    model_path = paths["models"] / "phase1_classical_champion.joblib"
    joblib.dump(champion, model_path)
    comparison.to_csv(paths["reports"] / "classical_champion_comparison.csv", index=False)
    comparison.to_csv(paths["reports"] / "day4_model_comparison.csv", index=False)
    with open(paths["reports"] / "day4_champion.json", "w", encoding="utf-8") as f:
        json.dump({"champion": champion_name}, f, indent=2)
    return model_path
