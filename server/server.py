"""MCP server for the text analysis agent (owner: Person 2).

Run standalone:  python -m server.server
The agent starts this file itself over stdio, so you rarely need to run it by hand.

Tool contract (see the work plan): every tool returns a JSON-friendly dict,
{"ok": True, "result": ...} on success or {"ok": False, "error": "..."} on failure.
Tools never raise; the agent decides what to do with an error.
"""

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("text-analysis")


@mcp.tool()
def echo(text: str) -> dict:
    """Return the given text unchanged. Placeholder tool used to test the agent end to end."""
    if not text.strip():
        return {"ok": False, "error": "text is empty"}
    return {"ok": True, "result": text}


# TODO(Person 2): register extract_info and text_stats from server/tools/
# TODO(Person 3): register analyze_sentiment, classify_topic and compare_texts from server/tools/nlp_models.py


if __name__ == "__main__":
    mcp.run()  # stdio transport
