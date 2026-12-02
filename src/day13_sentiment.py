"""
Day 13 — Classical Amazon review sentiment baseline.

Source-image task:
1. Load Amazon reviews and build a cleaning pipeline.
2. Vectorise with TF-IDF.
3. Train a classical classifier (Logistic Regression).
4. Evaluate and surface informative terms.
5. Persist the review-processing module for later upgrade with BERT.

Expected CSV:
- Hugging Face export: label,title,content
- Kaggle polarity CSV: polarity,title,text (often without a header)

Labels are normalised to 0=negative and 1=positive.
"""

import csv
import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

TOKENIZER = RegexpTokenizer(r"[A-Za-z]+")
_STOP_WORDS = None


def get_stop_words():
    global _STOP_WORDS
    if _STOP_WORDS is None:
        try:
            _STOP_WORDS = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            _STOP_WORDS = set(stopwords.words("english"))
    return _STOP_WORDS


def clean_text(text):
    """Lowercase, tokenise, remove noise and English stopwords."""
    tokens = TOKENIZER.tokenize(str(text or "").lower().strip())
    stops = get_stop_words()
    return " ".join(token for token in tokens if token not in stops and len(token) > 1)


def normalise_label(value):
    value = str(value).strip().lower()
    if value in {"0", "negative", "neg"}:
        return 0
    if value in {"1", "positive", "pos", "2"}:
        return 1
    raise ValueError(f"Unknown sentiment label: {value}")


def load_reviews(csv_path):
    """Load supported Hugging Face or Kaggle Amazon polarity CSV formats."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        first = next(reader, None)
        if not first:
            raise ValueError("Dataset is empty.")
        headers = [v.strip().lower() for v in first]
        has_header = any(v in headers for v in ("label", "polarity", "content", "text"))
        if has_header:
            rows = reader
            label_i = headers.index("label") if "label" in headers else headers.index("polarity")
            title_i = headers.index("title") if "title" in headers else None
            text_i = headers.index("content") if "content" in headers else (
                headers.index("text") if "text" in headers else None
            )
        else:
            rows = iter([first] + list(reader))
            label_i, title_i, text_i = 0, 1, 2

        result = []
        for row in rows:
            if len(row) <= label_i:
                continue
            try:
                label = normalise_label(row[label_i])
            except ValueError:
                continue
            title = row[title_i] if title_i is not None and len(row) > title_i else ""
            body = row[text_i] if text_i is not None and len(row) > text_i else ""
            review = f"{title} {body}".strip()
            if review:
                result.append((review, label))
    if not result:
        raise ValueError("No valid review rows found. Check CSV columns and labels.")
    return result


def get_top_terms(vectorizer, classifier, n=15):
    names = vectorizer.get_feature_names_out()
    weights = classifier.coef_[0]
    negative = [(names[i], float(weights[i])) for i in weights.argsort()[:n]]
    positive = [(names[i], float(weights[i])) for i in weights.argsort()[-n:][::-1]]
    return negative, positive


def train_sentiment(csv_path, max_reviews=50000):
    records = load_reviews(csv_path)
    if max_reviews:
        records = records[:max_reviews]
    texts = [r[0] for r in records]
    labels = [r[1] for r in records]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(X_train_vec, y_train)
    predictions = classifier.predict(X_test_vec)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "classification_report": classification_report(
            y_test, predictions, target_names=["Negative", "Positive"], zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "negative_terms": get_top_terms(vectorizer, classifier)[0],
        "positive_terms": get_top_terms(vectorizer, classifier)[1],
        "reviews_used": len(records),
    }
    return vectorizer, classifier, metrics


def save_sentiment_module(vectorizer, classifier, output_path):
    """Persist vectoriser and classifier together for later reuse/upgrade."""
    import pickle
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as file:
        pickle.dump(
            {"vectorizer": vectorizer, "classifier": classifier,
             "label_mapping": {0: "Negative", 1: "Positive"}},
            file,
        )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    candidates = [
        "amazon_polarity_train.csv", "amazon_polarity.csv",
        "amazon_reviews.csv", "amazon_reviews_train.csv",
    ]
    csv_file = next((data_dir / name for name in candidates if (data_dir / name).exists()), None)
    if csv_file is None:
        raise FileNotFoundError(
            f"No Amazon reviews CSV in {data_dir}. Expected one of: {candidates}"
        )

    vectorizer, classifier, metrics = train_sentiment(csv_file)
    model_path = project_root / "models" / "day13_sentiment_baseline.joblib"
    report_dir = project_root / "reports"
    report_dir.mkdir(exist_ok=True)
    save_sentiment_module(vectorizer, classifier, model_path)

    report_path = report_dir / "day13_sentiment_metrics.txt"
    with report_path.open("w", encoding="utf-8") as report:
        report.write(f"Dataset: {csv_file.name}\n")
        report.write(f"Reviews used: {metrics['reviews_used']}\n")
        report.write(f"Accuracy: {metrics['accuracy']:.4f}\n\n")
        report.write(metrics["classification_report"])
        report.write(f"\nConfusion matrix:\n{metrics['confusion_matrix']}\n")
        report.write(f"\nMost informative negative terms:\n{metrics['negative_terms']}\n")
        report.write(f"\nMost informative positive terms:\n{metrics['positive_terms']}\n")

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(metrics["classification_report"])
    print(f"Saved model: {model_path}")
    print(f"Saved report: {report_path}")
