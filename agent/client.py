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
    """Call a tool through MCP and return its result as a dict. Transport errors become ok=False."""
    try:
        result = await client.call_tool(name, arguments)
    except Exception as exc:  # server crashed, unknown tool, bad arguments...
        return {"ok": False, "error": f"tool call failed: {exc}"}
    if getattr(result, "structured_content", None):
        data = result.structured_content
        return data.get("result", data) if set(data) == {"result"} else data
    text = "".join(getattr(c, "text", "") for c in result.content)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"ok": not result.is_error, "result": text}
