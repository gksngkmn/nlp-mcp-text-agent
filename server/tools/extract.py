"""extract_info tool: rule-based information extraction with regular expressions (Week 3).

Works on English and Turkish text. Pure Python, no MCP code here: server.py registers it.
"""

import re

MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?|"
    r"Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)"
)

PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}\b"),
    "url": re.compile(r"\bhttps?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+", re.IGNORECASE),
    "date": re.compile(
        r"\b\d{4}-\d{2}-\d{2}\b"                            # 2026-12-10
        r"|\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b"               # 10.12.2026, 10/12/26
        rf"|\b\d{{1,2}}\s+{MONTHS}\s+\d{{4}}\b"             # 10 December 2026, 10 Aralık 2026
        rf"|\b{MONTHS}\s+\d{{1,2}},?\s+\d{{4}}\b",          # December 10, 2026
        re.IGNORECASE,
    ),
    "phone": re.compile(
        r"(?<![\w.+])(?:\+\d{1,3}[\s-]?)?(?:\(?0?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d|[.,]\d)"
    ),
    "money": re.compile(
        r"(?:[$€£₺]\s?\d[\d.,]*)"
        r"|(?:\b\d[\d.,]*\s?(?:TL|TRY|USD|EUR|GBP|dollars?|euros?|lira)\b)",
        re.IGNORECASE,
    ),
}

VALID_TYPES = sorted(PATTERNS)


def extract_info(text: str, types: list[str] | None = None) -> dict:
    """Extract emails, URLs, dates, phone numbers and money amounts from text.

    types: optional subset of ["date", "email", "money", "phone", "url"]; default is all.
    Returns {"ok": True, "result": {type: [matches, ...]}, "total": n}
    or {"ok": False, "error": ...}.
    """
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "text is empty"}
    wanted = types or VALID_TYPES
    unknown = [t for t in wanted if t not in PATTERNS]
    if unknown:
        return {"ok": False, "error": f"unknown types {unknown}; valid types are {VALID_TYPES}"}

    found = {}
    for kind in wanted:
        matches = [m.group(0).rstrip(".,;:") for m in PATTERNS[kind].finditer(text)]
        found[kind] = list(dict.fromkeys(matches))  # unique, original order
    return {"ok": True, "result": found, "total": sum(len(v) for v in found.values())}
