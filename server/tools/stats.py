"""text_stats tool: tokenization, word frequencies and n-grams (Weeks 2 and 4).

Pure Python, no MCP code here: server.py registers it.
"""

import re
from collections import Counter

TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)  # words, letters only
SENTENCE_END = re.compile(r"[.!?]+(?:\s+|$)")  # a dot inside 10.12.2026 or a URL is not an end
NOISE = re.compile(r"\bhttps?://\S+|\bwww\.\S+|\S+@\S+")  # URLs and emails are not words

STOPWORDS = {
    # English
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with", "by",
    "from", "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "i", "you", "he", "she", "we", "they", "me", "my", "your", "our", "their", "not", "no", "so",
    "as", "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "very",
    # Turkish
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "da", "de", "ki", "mi", "mı", "mu", "mü", "için",
    "gibi", "çok", "daha", "en", "ama", "fakat", "ancak", "ben", "sen", "biz", "siz", "onlar",
    "ne", "her", "olarak", "olan", "var", "yok", "değil",
}


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens. Turkish dotted/dotless I is handled before lowercasing."""
    text = text.replace("I", "ı").replace("İ", "i")
    return TOKEN.findall(text.lower())


def text_stats(text: str, top_n: int = 10, ngram: int = 2, remove_stopwords: bool = True) -> dict:
    """Basic statistics of a text: token, type and sentence counts, most frequent words and n-grams.

    top_n: how many frequent words / n-grams to return (1-50).
    ngram: n-gram size (1-5).
    remove_stopwords: drop English and Turkish stop words before counting frequencies.
    """
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "text is empty"}
    if not 1 <= top_n <= 50:
        return {"ok": False, "error": "top_n must be between 1 and 50"}
    if not 1 <= ngram <= 5:
        return {"ok": False, "error": "ngram must be between 1 and 5"}

    tokens = tokenize(NOISE.sub(" ", text))
    if not tokens:
        return {"ok": False, "error": "text contains no words"}
    content = [t for t in tokens if t not in STOPWORDS] if remove_stopwords else tokens
    grams = Counter(" ".join(content[i:i + ngram]) for i in range(len(content) - ngram + 1))
    sentences = [s for s in SENTENCE_END.split(text.strip()) if s.strip()]

    return {
        "ok": True,
        "result": {
            "tokens": len(tokens),
            "unique_tokens": len(set(tokens)),
            "type_token_ratio": round(len(set(tokens)) / len(tokens), 3),
            "sentences": len(sentences),
            "avg_tokens_per_sentence": round(len(tokens) / max(len(sentences), 1), 2),
            "top_words": Counter(content).most_common(top_n),
            f"top_{ngram}grams": grams.most_common(top_n),
        },
    }
