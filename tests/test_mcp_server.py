"""Tests for the MCP server, its tools and the client (owner: Person 2).

Run: python -m pytest tests/test_mcp_server.py -v
Every tool call goes through MCP (the real server is started over stdio), not a direct function call.
"""

import asyncio

from agent.client import call_tool, connect, discover_tools

REVIEW = (
    "Siparişim 10.12.2026 tarihinde gelmedi! Bana ali.veli@example.com ya da 0532 123 45 67 "
    "numarasından ulaşın. Ödediğim tutar 1.250,50 TL idi. I also paid $49.99 on December 3, 2026; "
    "see https://shop.example.com/orders/123."
)


def run(coro_fn):
    async def wrapper():
        async with connect() as client:
            return await coro_fn(client)
    return asyncio.run(wrapper())


def test_tool_discovery():
    tools = run(discover_tools)
    names = {t["name"] for t in tools}
    assert {"extract_info", "text_stats"} <= names
    for t in tools:
        assert t["description"], f"{t['name']} has no description"
        assert "properties" in t["input_schema"]


def test_extract_info_all_types():
    r = run(lambda c: call_tool(c, "extract_info", {"text": REVIEW}))
    assert r["ok"]
    found = r["result"]
    assert found["email"] == ["ali.veli@example.com"]
    assert found["phone"] == ["0532 123 45 67"]
    assert "10.12.2026" in found["date"] and "December 3, 2026" in found["date"]
    assert "1.250,50 TL" in found["money"] and "$49.99" in found["money"]
    assert found["url"] == ["https://shop.example.com/orders/123"]


def test_extract_info_selected_types():
    r = run(lambda c: call_tool(c, "extract_info", {"text": REVIEW, "types": ["email"]}))
    assert r["ok"] and list(r["result"]) == ["email"]


def test_text_stats():
    r = run(lambda c: call_tool(c, "text_stats", {"text": "Kargo geç geldi. Kargo çok geç geldi!", "top_n": 3}))
    assert r["ok"]
    stats = r["result"]
    assert stats["tokens"] == 7 and stats["sentences"] == 2
    assert stats["top_words"][0] == ["kargo", 2]
    assert ["kargo geç", 2] in stats["top_2grams"]


# --- error handling: every failure comes back as ok=False, never as an exception ---

def test_empty_text():
    assert run(lambda c: call_tool(c, "extract_info", {"text": "  "})) == {"ok": False, "error": "text is empty"}


def test_invalid_argument_value():
    r = run(lambda c: call_tool(c, "extract_info", {"text": "hi", "types": ["passport"]}))
    assert not r["ok"] and "unknown types" in r["error"]
    r = run(lambda c: call_tool(c, "text_stats", {"text": "hi", "ngram": 9}))
    assert not r["ok"] and "ngram" in r["error"]


def test_unknown_tool():
    r = run(lambda c: call_tool(c, "translate", {"text": "hi"}))
    assert not r["ok"] and "Unknown tool" in r["error"]


def test_missing_argument():
    r = run(lambda c: call_tool(c, "text_stats", {}))
    assert not r["ok"] and "text" in r["error"]


def test_wrong_argument_type():
    r = run(lambda c: call_tool(c, "text_stats", {"text": "hi", "top_n": "many"}))
    assert not r["ok"] and "top_n" in r["error"]
