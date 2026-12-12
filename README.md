# Text Analysis Agent (CSE452 NLP Project)

An MCP-based agentic AI system: an LLM agent discovers and calls text analysis tools
exposed by our own MCP server, and decides its next step from the tool results.

> Status: project skeleton. The MCP server, client and a placeholder `echo` tool work end to end;
> the LLM loop and the NLP tools are still to be written.

## Structure

| Path | Contents | Owner |
|------|----------|-------|
| `server/server.py` | MCP server, tool registration | Person 2 |
| `server/tools/` | Tool implementations (`extract_info`, `text_stats`, NLP models) | Person 2, Person 3 |
| `data/` | Dataset and trained models | Person 3 |
| `agent/client.py` | MCP client: tool discovery and tool calls | Person 2 |
| `agent/agent.py`, `main.py` | LLM agent loop, terminal app | Person 1 |
| `tests/` | Test scenarios and results | Person 4 |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your own API key in .env
```

## Run

```bash
python main.py
```

The agent starts the MCP server itself over stdio. Type a request, or `quit` to exit.

## Tests

```bash
python -m pytest tests/ -v          # automated tests, no API key needed
python tests/run_scenarios.py       # end-to-end scenarios with the real LLM (needs .env)
```

- `tests/test_mcp_server.py`: MCP server, tool discovery, tools and MCP-level errors.
- `tests/test_agent.py`: the agent loop and its error handling, with a scripted fake LLM and the real MCP server.
- `tests/test_nlp_tools.py`: the NLP tools over MCP (skipped until they are registered).
- `tests/run_scenarios.py`: runs the scenarios in `tests/scenarios.md` and writes `tests/results.md` and `tests/logs/`.

## Rules

- Tools return `{"ok": true, "result": ...}` or `{"ok": false, "error": "..."}` and never raise.
- Tools are always called through MCP, never as direct function calls.
- Work on your own branch and merge into `main` with a pull request reviewed by one teammate.
- Never commit `.env` or any API key.

Uses the MCP Python SDK v2 (`mcp>=2.3`), where FastMCP is called `MCPServer`
(`from mcp.server.mcpserver import MCPServer`). Tutorials written for v1 use `FastMCP`; the decorators work the same way.
