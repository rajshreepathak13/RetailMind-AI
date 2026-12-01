"""Day 12: NLP and classical text processing for RetailMind review analytics.

Builds a review-processing pipeline on Amazon product reviews (amazon_polarity):
clean text -> TF-IDF features -> classical sentiment baseline (logistic
regression and linear SVM) -> most informative terms per sentiment.

Modelling uses scikit-learn and NLTK only. pandas, NumPy and Matplotlib handle
data and plots; joblib (installed with scikit-learn) persists the model.
Later days upgrade this module with BERT, so the public functions are kept small
and stable: load_reviews, add_clean_text, train_baselines, evaluate_model,
top_terms, save_day12_outputs and predict_sentiment.
"""
from pathlib import Path
from functools import lru_cache
import json
import re
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "day12_sentiment_pipeline.joblib"

# Local export of Hugging Face `amazon_polarity` (or the Kaggle Amazon reviews CSV).
# Not "train.csv": that name is already used by the Rossmann data in Days 9-10.
CANDIDATE_FILES = ["amazon_polarity_train.csv", "amazon_polarity.csv",
                   "amazon_reviews.csv", "amazon_reviews_train.csv"]

SEED = 42
MAX_ROWS_READ = 200_000   # rows read from the CSV (the full file has 3.6M reviews)
SAMPLE_SIZE = 60_000      # balanced sample used for the experiment
TEST_SIZE = 0.2
MAX_FEATURES = 100_000
LABEL_NAMES = {0: "negative", 1: "positive"}

_LABEL_COLS = ("label", "polarity", "sentiment", "target")
_TITLE_COLS = ("title", "summary")
_BODY_COLS = ("content", "text", "review", "review_text", "reviewtext")


# ---------------------------------------------------------------- data
def find_reviews_file(data_dir=DATA_DIR):
    """Return the first matching reviews CSV in data/, or explain how to add one."""
    data_dir = Path(data_dir)
    for name in CANDIDATE_FILES:
        if (data_dir / name).exists():
            return data_dir / name
    raise FileNotFoundError(
        f"No Amazon reviews CSV found in {data_dir}. Add one named one of {CANDIDATE_FILES}. "
        "Export amazon_polarity from Hugging Face (columns: label, title, content) "
        "or use the Kaggle Amazon reviews CSV (polarity, title, text; no header)."
    )


def _normalise_labels(series):
    """Map labels to 0 = negative, 1 = positive.

    Hugging Face amazon_polarity already uses 0/1. The original Kaggle CSV uses
    1 = negative and 2 = positive. Text labels are also accepted.
    """
    text = series.astype(str).str.strip().str.lower()
    if set(text.unique()) <= {"negative", "positive"}:
        return text.map({"negative": 0, "positive": 1}).astype(int)
    numeric = pd.to_numeric(series, errors="coerce")
    values = set(numeric.dropna().unique())
    if values <= {0, 1}:
        return numeric.astype(int)
    if values <= {1, 2}:
        return numeric.map({1: 0, 2: 1}).astype(int)
    raise ValueError(f"Unrecognised label values: {sorted(values)[:10]}")


def load_reviews(path=None, max_rows=MAX_ROWS_READ, sample_size=SAMPLE_SIZE, seed=SEED):
    """Load reviews into a DataFrame with columns label (0/1) and text (title + content).

    Reads at most `max_rows` rows, then draws a class-balanced sample of
    `sample_size` reviews so the experiment runs in minutes on a laptop.
    """
    path = find_reviews_file() if path is None else Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}.")

    header_probe = [str(c).strip().lower() for c in pd.read_csv(path, nrows=0).columns]
    known = set(_LABEL_COLS) | set(_TITLE_COLS) | set(_BODY_COLS)
    if known.intersection(header_probe):
        raw = pd.read_csv(path, nrows=max_rows)
        raw.columns = [str(c).strip().lower() for c in raw.columns]
    else:  # headerless Kaggle format: polarity, title, text
        raw = pd.read_csv(path, header=None, names=["label", "title", "text"], nrows=max_rows)

    label_col = next((c for c in _LABEL_COLS if c in raw.columns), None)
    body_col = next((c for c in _BODY_COLS if c in raw.columns), None)
    title_col = next((c for c in _TITLE_COLS if c in raw.columns), None)
    if label_col is None or body_col is None:
        raise ValueError(f"Could not find label and review-text columns in {list(raw.columns)}.")

    title = raw[title_col].fillna("").astype(str) if title_col else ""
    body = raw[body_col].fillna("").astype(str)
    text = (title + ". " + body) if title_col else body
    df = pd.DataFrame({"label": _normalise_labels(raw[label_col]), "text": text.str.strip()})
    df = df[df["text"].str.len() > 1].reset_index(drop=True)

    counts = df["label"].value_counts()
    if len(counts) < 2:
        raise ValueError(
            f"Only one sentiment class found in the first {max_rows} rows ({counts.to_dict()}). "
            "Increase max_rows or export a shuffled sample of the dataset."
        )
    per_class = min(int(counts.min()), int(sample_size) // 2)
    df = (df.groupby("label").sample(n=per_class, random_state=seed)
            .sample(frac=1.0, random_state=seed).reset_index(drop=True))
    return df


# ---------------------------------------------------------------- cleaning
_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_ESCAPED_NEWLINE = re.compile(r"\\n")
_NOT_TEXT = re.compile(r"[^a-z' ]+")
_TOKENIZER = RegexpTokenizer(r"[a-z]+(?:'[a-z]+)?")


@lru_cache(maxsize=1)
def _load_stopwords():
    """NLTK English stopwords, minus negations. Falls back to scikit-learn's list."""
    source, words = "nltk", None
    try:
        from nltk.corpus import stopwords
        try:
            words = set(stopwords.words("english"))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
    except Exception:
        warnings.warn("NLTK stopwords unavailable; using scikit-learn's English stop words.")
        source, words = "sklearn-fallback", set(ENGLISH_STOP_WORDS)
    # Negations flip sentiment ("not good"), so they must survive stopword removal.
    negations = {w for w in words if w in {"no", "nor", "not", "never"} or "n't" in w}
    return frozenset(words - negations), source


def get_stopwords():
    return _load_stopwords()[0]


def stopword_source():
    return _load_stopwords()[1]


def tokenize_review(text, stopwords=None):
    """Lowercase, strip noise (HTML, URLs, digits, punctuation), tokenize, drop stopwords."""
    stopwords = get_stopwords() if stopwords is None else stopwords
    text = str(text).lower().replace("\u2019", "'")
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _ESCAPED_NEWLINE.sub(" ", text)
    text = _NOT_TEXT.sub(" ", text)
    return [t for t in _TOKENIZER.tokenize(text) if t not in stopwords and len(t) > 1]


def clean_review(text, stopwords=None):
    """Cleaned review as a single space-separated string of tokens."""
    return " ".join(tokenize_review(text, stopwords))


def add_clean_text(df, text_col="text"):
    """Add `clean_text` and `n_tokens` columns to a copy of df."""
    stopwords = get_stopwords()
    out = df.copy()
    out["clean_text"] = [clean_review(t, stopwords) for t in out[text_col]]
    out["n_tokens"] = out["clean_text"].str.split().str.len()
    return out[out["n_tokens"] > 0].reset_index(drop=True)


# ---------------------------------------------------------------- features and models
def make_vectorizer(max_features=MAX_FEATURES):
    """TF-IDF over already-cleaned text: unigrams and bigrams, sublinear term frequency."""
    return TfidfVectorizer(
        token_pattern=r"\S+", lowercase=False, ngram_range=(1, 2),
        min_df=5, max_features=max_features, sublinear_tf=True, dtype=np.float32,
    )


def build_pipeline(kind="logreg", max_features=MAX_FEATURES):
    """TF-IDF followed by a linear classifier. kind is 'logreg' or 'linear_svm'."""
    if kind == "logreg":
        clf = LogisticRegression(max_iter=1000)
    elif kind == "linear_svm":
        clf = LinearSVC(dual=True, max_iter=5000)
    else:
        raise ValueError("kind must be 'logreg' or 'linear_svm'.")
    return Pipeline([("tfidf", make_vectorizer(max_features)), ("clf", clf)])


def split_reviews(df, test_size=TEST_SIZE, seed=SEED):
    """Stratified train/test split of a cleaned DataFrame."""
    return train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)


def train_baselines(train_text, y_train, max_features=MAX_FEATURES):
    """Fit both baselines on cleaned text. Returns {name: fitted Pipeline}."""
    models = {}
    for name in ("logreg", "linear_svm"):
        models[name] = build_pipeline(name, max_features).fit(train_text, y_train)
    return models


# ---------------------------------------------------------------- evaluation
def evaluate_model(pipeline, test_text, y_test):
    """Accuracy, precision/recall/F1 (positive class), ROC-AUC and the confusion matrix."""
    y_test = np.asarray(y_test)
    pred = pipeline.predict(test_text)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="binary", pos_label=1, zero_division=0)
    scores = pipeline.decision_function(test_text)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
        "report": classification_report(
            y_test, pred, target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
            output_dict=True, zero_division=0),
    }


def top_terms(pipeline, n=20):
    """Most informative terms per sentiment, from the linear model's coefficients.

    Positive coefficients push a review towards 'positive'; negative ones towards
    'negative'. Bigrams such as 'waste money' are included.
    """
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = pipeline.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    return {
        "negative": [(str(names[i]), float(coef[i])) for i in order[:n]],
        "positive": [(str(names[i]), float(coef[i])) for i in order[::-1][:n]],
    }


# ---------------------------------------------------------------- plots
def _finish_figure(fig, output_path):
    fig.tight_layout()
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_confusion_matrix(cm, title="Confusion matrix", output_path=None):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], [LABEL_NAMES[0], LABEL_NAMES[1]])
    ax.set_yticks([0, 1], [LABEL_NAMES[0], LABEL_NAMES[1]])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for (i, j), value in np.ndenumerate(cm):
        ax.text(j, i, f"{value:,}", ha="center", va="center",
                color="white" if value > cm.max() / 2 else "black")
    fig.colorbar(image, ax=ax)
    _finish_figure(fig, output_path)


def plot_top_terms(terms, n=15, output_path=None):
    """Horizontal bars of the strongest negative and positive terms."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, key, color in zip(axes, ("negative", "positive"), ("tab:red", "tab:green")):
        items = terms[key][:n][::-1]
        ax.barh([t for t, _ in items], [abs(c) for _, c in items], color=color)
        ax.set_title(f"Top {key} terms")
        ax.set_xlabel("Coefficient magnitude")
        ax.grid(alpha=0.25, axis="x")
    _finish_figure(fig, output_path)


# ---------------------------------------------------------------- persistence and use
def save_day12_outputs(pipeline, metrics, terms, config,
                       model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    """Persist the fitted pipeline and the metrics/terms reports.

    The saved object is a plain scikit-learn Pipeline (TF-IDF + classifier), so it
    can be loaded without importing this module. Raw reviews must be cleaned with
    clean_review() first; predict_sentiment() does that for you.
    """
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "day12_sentiment_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    payload = {"config": config, "metrics": metrics}
    (report_dir / "day12_sentiment_metrics.json").write_text(json.dumps(payload, indent=4))
    (report_dir / "day12_top_terms.json").write_text(json.dumps(terms, indent=4))
    return model_path


def predict_sentiment(texts, model=None, model_path=MODEL_PATH):
    """Clean raw reviews and predict sentiment with the saved Day 12 pipeline.

    Returns a list of dicts with the review, label, and the model's confidence
    that the review is positive (None for models without probabilities).
    """
    if isinstance(texts, str):
        texts = [texts]
    if model is None:
        model = joblib.load(model_path)
    stopwords = get_stopwords()
    cleaned = [clean_review(t, stopwords) for t in texts]
    labels = model.predict(cleaned)
    proba = model.predict_proba(cleaned)[:, 1] if hasattr(model, "predict_proba") else [None] * len(cleaned)
    return [
        {"review": t, "sentiment": LABEL_NAMES[int(l)],
         "positive_probability": None if p is None else round(float(p), 4)}
        for t, l, p in zip(texts, labels, proba)
    ]
