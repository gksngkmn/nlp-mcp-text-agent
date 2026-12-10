"""Agent loop (owner: Person 1).

Planned loop: understand request -> plan -> pick a tool -> call it via MCP -> observe the result
-> decide the next step (another tool, retry, or finish) -> final answer.
The LLM is not chosen yet; until then this file only shows where each step goes.
"""

from agent.client import call_tool, discover_tools

MAX_STEPS = 8  # safety limit so the loop always terminates


async def run_agent(client, user_request: str) -> str:
    tools = await discover_tools(client)
    state = {"request": user_request, "steps": []}  # state management: every tool call and result

    # TODO(Person 1): replace this placeholder with the LLM-driven loop:
    #   for step in range(MAX_STEPS):
    #       decision = llm.decide(state, tools)      # tool call or final answer
    #       if decision is final: return decision.answer
    #       observation = await call_tool(client, decision.tool, decision.args)
    #       state["steps"].append({...})              # the LLM sees this on the next step
    print(f"[agent] discovered tools: {[t['name'] for t in tools]}")
    observation = await call_tool(client, "echo", {"text": user_request})
    state["steps"].append({"tool": "echo", "args": {"text": user_request}, "observation": observation})
    print(f"[agent] echo -> {observation}")
    return f"(placeholder) {observation}"
