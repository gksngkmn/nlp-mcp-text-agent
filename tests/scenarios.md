# Test scenarios (owner: Person 4)

End-to-end scenarios run with the real LLM by `python tests/run_scenarios.py`.
The script writes the filled-in table to `tests/results.md` and the full agent log of each run to `tests/logs/`.
The exact request texts are in `tests/run_scenarios.py`.

They cover every situation the project guide asks for: a single tool, multiple tools, a decision based on a
tool result, a request that needs no tool, and failed tool calls / invalid requests.

| # | Type | User request (short) | Expected tools | What it shows |
|---|------|----------------------|----------------|---------------|
| 1 | Single tool | Extract e-mails and phone numbers from a text | extract_info | Picks the right tool |
| 2 | Single tool | Word statistics of a text | text_stats | Picks the right tool |
| 3 | Single tool (Turkish) | Bu metindeki tarihleri ve tutarları bul | extract_info | Works in Turkish, answers in Turkish |
| 4 | Multiple tools | Sentiment and topic of a suggestion | analyze_sentiment, classify_topic | Uses two tools for one request |
| 5 | Multiple tools | How similar are two reviews | compare_texts | Tool with two text inputs |
| 6 | Decision from result | If negative -> topic; if complaint -> contacts (complaint text) | analyze_sentiment -> classify_topic -> extract_info | Each step depends on the previous result |
| 7 | Decision from result | Same request, positive text | analyze_sentiment | Same request, different path: stops after one tool |
| 8 | Decision from result | If there is an e-mail, also give statistics | extract_info -> text_stats | Second tool only because the first found an e-mail |
| 9 | No tool needed | Hi! What can you do? | - | Answers directly without tools |
| 10 | Invalid request | Analyse the sentiment of my text (no text given) | - | Asks the user for the missing text |
| 11 | Invalid request | Translate into German | - | Says it has no tool for this, does not invent |
| 12 | Failed tool call | Find passport numbers with the 'passport' type | extract_info (error) | Tool returns ok=false, agent explains instead of crashing |

**Demo:** run scenarios 6 and 7 one after the other. The request is the same, only the text differs,
and the agent takes a different path. This is the "different decisions from intermediate results" the guide asks to see.

## Automated tests (no API key needed)

| File | What it checks |
|------|----------------|
| `test_mcp_server.py` | MCP server, tool discovery, extract_info and text_stats, MCP-level errors (Person 2) |
| `test_agent.py` | Agent loop with a scripted fake LLM and the real MCP server: tool results reach the LLM, next step depends on a result, recovery after a tool error, unknown tool, broken JSON arguments, missing / wrong arguments, repeated call blocked, step limit, LLM outage |
| `test_nlp_tools.py` | analyze_sentiment, classify_topic, compare_texts over MCP: tool contract, empty / odd input, sensible answers. Skipped until the tools are registered |
