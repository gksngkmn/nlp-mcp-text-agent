"""Tests for the NLP tools (owner: Person 3). Every call goes through MCP, not a direct function call.

Run: python -m pytest tests/test_nlp_models.py -v
"""

import asyncio

from agent.client import call_tool, connect, discover_tools


def run(coro_fn):
    async def wrapper():
        async with connect() as client:
            return await coro_fn(client)
    return asyncio.run(wrapper())


def test_nlp_tools_discovered():
    names = {t["name"] for t in run(discover_tools)}
    assert {"analyze_sentiment", "classify_topic", "compare_texts"} <= names


def test_sentiment():
    r = run(lambda c: call_tool(c, "analyze_sentiment", {"text": "Ürünüm hâlâ gelmedi, çok kızgınım!"}))
    assert r["ok"] and r["result"]["label"] == "negative" and r["result"]["score"] < 0


def test_topic():
    for text, label in [
        ("Kargo ücreti ne kadar?", "question"),
        ("Fiyat filtresi eklenirse güzel olur", "suggestion"),
        ("Where is my refund? This is terrible", "complaint"),
    ]:
        r = run(lambda c: call_tool(c, "classify_topic", {"text": text}))
        assert r["ok"] and r["result"]["label"] == label, (text, r)


def test_compare():
    r = run(lambda c: call_tool(c, "compare_texts", {"text1": "Kargo geç geldi", "text2": "Kargo çok geç geldi"}))
    assert r["ok"] and r["result"]["similarity"] > 0.4 and "kargo" in r["result"]["common_words"]


def test_errors():
    assert run(lambda c: call_tool(c, "analyze_sentiment", {"text": " "})) == {"ok": False, "error": "text is empty"}
    r = run(lambda c: call_tool(c, "compare_texts", {"text1": "hi", "text2": ""}))
    assert not r["ok"] and "text2" in r["error"]
    r = run(lambda c: call_tool(c, "classify_topic", {}))
    assert not r["ok"]
