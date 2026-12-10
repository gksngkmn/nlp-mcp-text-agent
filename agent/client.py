"""MCP client helpers (owner: Person 2).

Starts the MCP server as a subprocess over stdio, discovers its tools and calls them.
"""

import json
import sys
from contextlib import asynccontextmanager

from mcp import Client, StdioServerParameters

SERVER = StdioServerParameters(command=sys.executable, args=["-m", "server.server"])


@asynccontextmanager
async def connect():
    """Open an MCP session to our server."""
    async with Client(SERVER) as client:
        yield client


async def discover_tools(client) -> list[dict]:
    """Return the server's tools as name / description / input schema dicts (tool discovery)."""
    result = await client.list_tools()
    return [
        {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
        for t in result.tools
    ]


async def call_tool(client, name: str, arguments: dict) -> dict:
    """Call a tool through MCP and always return a dict in the tool contract format.

    Covers three kinds of failure so the agent can react instead of crashing:
    - the tool itself reports a problem      -> its own {"ok": False, "error": ...}
    - MCP rejects the call (unknown tool,
      missing or wrongly typed arguments)    -> {"ok": False, "error": <MCP error text>}
    - the connection or server breaks        -> {"ok": False, "error": "tool call failed: ..."}
    """
    try:
        result = await client.call_tool(name, arguments)
    except Exception as exc:
        return {"ok": False, "error": f"tool call failed: {exc}"}

    text = "".join(getattr(c, "text", "") for c in result.content).strip()
    if result.is_error:
        return {"ok": False, "error": text or "tool returned an error"}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"ok": True, "result": text}
    return data if isinstance(data, dict) and "ok" in data else {"ok": True, "result": data}
