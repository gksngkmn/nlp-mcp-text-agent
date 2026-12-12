"""MCP server for the text analysis agent (owner: Person 2).

Run standalone:  python -m server.server
The agent starts this file itself over stdio, so you rarely need to run it by hand.

Tool contract (see the work plan): every tool returns a JSON-friendly dict,
{"ok": True, "result": ...} on success or {"ok": False, "error": "..."} on failure.
Tools never raise; the agent decides what to do with an error.
"""

from mcp.server.mcpserver import MCPServer

from server.tools.extract import extract_info
from server.tools.nlp_models import analyze_sentiment, classify_topic, compare_texts
from server.tools.stats import text_stats

mcp = MCPServer("text-analysis")


@mcp.tool()
def echo(text: str) -> dict:
    """Return the given text unchanged. Placeholder tool used to test the agent end to end."""
    if not text.strip():
        return {"ok": False, "error": "text is empty"}
    return {"ok": True, "result": text}


# Tools written as plain functions in server/tools/ are registered here.
# The docstring and type hints become the tool description and input schema the agent sees.
mcp.tool()(extract_info)
mcp.tool()(text_stats)

mcp.tool()(analyze_sentiment)
mcp.tool()(classify_topic)
mcp.tool()(compare_texts)


if __name__ == "__main__":
    mcp.run()  # stdio transport
