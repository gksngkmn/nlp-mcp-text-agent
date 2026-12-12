"""NLP model tools (owner: Person 3): analyze_sentiment, classify_topic, compare_texts.

Uses TF-IDF features with Logistic Regression (sentiment) and Multinomial Naive Bayes (topic),
trained on the small labelled English/Turkish dataset in data/dataset.csv.
Trained models are saved to data/models.pkl and loaded from there on the next start;
delete that file (or call train_models()) after you change the dataset.

Pure Python, no MCP code here: server.py registers the tools.
Every tool returns {"ok": True, "result": ...} or {"ok": False, "error": "..."} and never raises.
"""

import csv
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATASET = DATA_DIR / "dataset.csv"
MODELS = DATA_DIR / "models.pkl"

TOPICS = ["complaint", "suggestion", "question"]
SENTIMENTS = ["negative", "neutral", "positive"]
MAX_CHARS = 20_000

_models: dict | None = None


def _normalize(text: str) -> str:
    """Lowercase with Turkish dotted/dotless I handled first (same idea as stats.tokenize)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def _vectorizer() -> TfidfVectorizer:
    # Word 1-2 grams plus character n-grams: char n-grams help with Turkish suffixes
    # ("gelmedi", "gelmediği") on such a small dataset.
    from sklearn.pipeline import FeatureUnion
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=_normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=_normalize, analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
    ])


def _load_rows() -> list[dict]:
    with DATASET.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["text"].strip()]


def train_models() -> dict:
    """Train both classifiers from data/dataset.csv and save them to data/models.pkl."""
    rows = _load_rows()
    topic_rows = [r for r in rows if r["topic"] in TOPICS]
    sentiment_rows = [r for r in rows if r["sentiment"] in SENTIMENTS]

    topic = make_pipeline(_vectorizer(), MultinomialNB(alpha=0.3))
    topic.fit([r["text"] for r in topic_rows], [r["topic"] for r in topic_rows])

    sentiment = make_pipeline(_vectorizer(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    sentiment.fit([r["text"] for r in sentiment_rows], [r["sentiment"] for r in sentiment_rows])

    models = {"topic": topic, "sentiment": sentiment, "n_topic": len(topic_rows), "n_sentiment": len(sentiment_rows)}
    with MODELS.open("wb") as f:
        pickle.dump(models, f)
    return models


def _get_models() -> dict:
    """Load the saved models, or train them if they are missing or out of date."""
    global _models
    if _models is None:
        fresh = MODELS.exists() and MODELS.stat().st_mtime >= DATASET.stat().st_mtime
        if fresh:
            try:
                with MODELS.open("rb") as f:
                    _models = pickle.load(f)
            except Exception:
                _models = None
        if _models is None:
            _models = train_models()
    return _models


def _check_text(text, name: str = "text") -> str | None:
    if not isinstance(text, str) or not text.strip():
        return f"{name} is empty"
    if len(text) > MAX_CHARS:
        return f"{name} is too long ({len(text)} characters, max {MAX_CHARS})"
    return None


def _probabilities(model, text: str) -> dict:
    probs = model.predict_proba([text])[0]
    return {str(label): round(float(p), 3) for label, p in sorted(zip(model.classes_, probs), key=lambda x: -x[1])}


def analyze_sentiment(text: str) -> dict:
    """Detect the sentiment of an English or Turkish text: positive, negative or neutral.

    Returns {"ok": True, "result": {"label": ..., "score": ..., "confidence": ..., "probabilities": {...}}}.
    score is between -1 (very negative) and 1 (very positive): P(positive) - P(negative).
    confidence is the probability of the chosen label; below 0.5 the result is uncertain.
    """
    if error := _check_text(text):
        return {"ok": False, "error": error}
    try:
        probs = _probabilities(_get_models()["sentiment"], text)
    except Exception as exc:
        return {"ok": False, "error": f"sentiment model failed: {exc}"}
    label = next(iter(probs))
    return {
        "ok": True,
        "result": {
            "label": label,
            "score": round(probs.get("positive", 0) - probs.get("negative", 0), 3),
            "confidence": probs[label],
            "probabilities": probs,
        },
    }


def classify_topic(text: str) -> dict:
    """Classify a customer message (English or Turkish) as a complaint, a suggestion or a question.

    Returns {"ok": True, "result": {"label": ..., "confidence": ..., "probabilities": {...}}}.
    confidence below 0.5 means the model is unsure; the message may fit none of the three classes.
    """
    if error := _check_text(text):
        return {"ok": False, "error": error}
    try:
        probs = _probabilities(_get_models()["topic"], text)
    except Exception as exc:
        return {"ok": False, "error": f"topic model failed: {exc}"}
    label = next(iter(probs))
    return {"ok": True, "result": {"label": label, "confidence": probs[label], "probabilities": probs}}


def compare_texts(text1: str, text2: str) -> dict:
    """Measure how similar two texts are with TF-IDF cosine similarity (0 = unrelated, 1 = identical).

    Returns {"ok": True, "result": {"similarity": ..., "level": "high" | "medium" | "low", "common_words": [...]}}.
    """
    for value, name in ((text1, "text1"), (text2, "text2")):
        if error := _check_text(value, name):
            return {"ok": False, "error": error}
    try:
        vectorizer = TfidfVectorizer(preprocessor=_normalize, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([text1, text2])
        similarity = float(cosine_similarity(matrix[0], matrix[1])[0][0])
    except ValueError:
        return {"ok": False, "error": "texts contain no words to compare"}
    except Exception as exc:
        return {"ok": False, "error": f"comparison failed: {exc}"}

    words1 = set(_normalize(text1).split())
    words2 = set(_normalize(text2).split())
    common = sorted(w.strip(".,!?;:") for w in words1 & words2 if len(w.strip(".,!?;:")) > 2)
    level = "high" if similarity >= 0.6 else "medium" if similarity >= 0.3 else "low"
    return {"ok": True, "result": {"similarity": round(similarity, 3), "level": level, "common_words": common[:20]}}


if __name__ == "__main__":
    m = train_models()
    print(f"trained on {m['n_topic']} topic rows and {m['n_sentiment']} sentiment rows -> {MODELS}")
