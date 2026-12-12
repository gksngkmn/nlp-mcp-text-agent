"""Contract tests for the NLP tools of Person 3 (owner: Person 4).

Run: python -m pytest tests/test_nlp_tools.py -v

Checks analyze_sentiment, classify_topic and compare_texts through MCP (never as direct calls).
A tool that is not registered on the server yet is skipped, so these tests can live in main before the
tools are finished. Argument names are read from each tool's MCP input schema, so the tests keep working
if a parameter is renamed.
"""

import asyncio
import json

import pytest

from agent.client import call_tool, connect, discover_tools

NEGATIVE = "This is terrible, my order never arrived and nobody answers. I am very angry."
POSITIVE = "Great service, fast delivery and a lovely product. Thank you so much!"
QUESTION = "How can I change the delivery address of my order?"


def run(coro_fn):
    async def wrapper():
        async with connect() as client:
            return await coro_fn(client)
    return asyncio.run(wrapper())


TOOLS = {t["name"]: t for t in run(discover_tools)}


def schema_for(name):
    if name not in TOOLS:
        pytest.skip(f"{name} is not registered on the MCP server yet")
    return TOOLS[name]["input_schema"] or {}


def call(name, *texts, **extra):
    """Call a tool over MCP, putting the texts into its required parameters in order."""
    required = schema_for(name).get("required", [])
    args = dict(zip(required, texts))
    args.update(extra)
    return run(lambda c: call_tool(c, name, args))


def as_text(result):
    return json.dumps(result, ensure_ascii=False).lower()


def first_number(result):
    """First number in a result, e.g. the similarity score of compare_texts."""
    def walk(v):
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return float(v)
        items = v.values() if isinstance(v, dict) else v if isinstance(v, list) else []
        for x in items:
            n = walk(x)
            if n is not None:
                return n
        return None
    return walk(result.get("result"))


def check_contract(r):
    assert isinstance(r, dict) and isinstance(r.get("ok"), bool), f"breaks the tool contract: {r}"
    if r["ok"]:
        assert "result" in r
    else:
        assert isinstance(r.get("error"), str) and r["error"]


# ---------- every NLP tool follows the contract ----------

@pytest.mark.parametrize("name", ["analyze_sentiment", "classify_topic", "compare_texts"])
def test_has_description(name):
    schema_for(name)
    assert len(TOOLS[name]["description"].strip()) > 20, f"{name} needs a clearer docstring for the LLM"


@pytest.mark.parametrize("name", ["analyze_sentiment", "classify_topic", "compare_texts"])
def test_valid_input(name):
    r = call(name, NEGATIVE, POSITIVE)
    check_contract(r)
    assert r["ok"], r


@pytest.mark.parametrize("name", ["analyze_sentiment", "classify_topic", "compare_texts"])
@pytest.mark.parametrize("bad", ["", "   \n\t"])
def test_empty_input_returns_error(name, bad):
    r = call(name, bad, bad)
    check_contract(r)
    assert r["ok"] is False


@pytest.mark.parametrize("name", ["analyze_sentiment", "classify_topic", "compare_texts"])
def test_odd_input_does_not_crash(name):
    for text in ["!!! ??? 123", "😀😀😀", NEGATIVE * 300]:
        check_contract(call(name, text, text))


@pytest.mark.parametrize("name", ["analyze_sentiment", "classify_topic", "compare_texts"])
def test_missing_argument_returns_error(name):
    schema_for(name)
    r = run(lambda c: call_tool(c, name, {}))
    assert r["ok"] is False


# ---------- the tools give sensible answers ----------

def test_sentiment_negative():
    r = call("analyze_sentiment", NEGATIVE)
    assert any(w in as_text(r) for w in ("negative", "olumsuz", "negatif")), r


def test_sentiment_positive():
    r = call("analyze_sentiment", POSITIVE)
    assert any(w in as_text(r) for w in ("positive", "olumlu", "pozitif")), r


def test_topic_complaint():
    r = call("classify_topic", NEGATIVE)
    assert any(w in as_text(r) for w in ("complaint", "şikayet", "sikayet")), r


def test_topic_question():
    r = call("classify_topic", QUESTION)
    assert any(w in as_text(r) for w in ("question", "soru")), r


def test_compare_identical_texts():
    score = first_number(call("compare_texts", NEGATIVE, NEGATIVE))
    assert score is not None and score > 0.95


def test_compare_unrelated_texts():
    score = first_number(call("compare_texts", "The cat sleeps in the garden.", "Stock prices fell two percent."))
    assert score is not None and score < 0.3
