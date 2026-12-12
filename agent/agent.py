"""LLM agent loop (owner: Person 1).

Loop: understand the request -> pick a tool -> call it through MCP -> observe the result
-> decide the next step (another tool, a retry with other arguments, ask the user, or finish).

Tools are never hard-coded here: they are discovered from the MCP server with list_tools,
so new tools on the server are picked up automatically. The LLM side (Groq, Gemini, Ollama,
with automatic fallback) lives in agent/llm.py.
"""

import json

from agent.client import call_tool, discover_tools
from agent.llm import LLMError, LLMRouter, load_providers

MAX_STEPS = 8  # safety limit: the loop always terminates
MAX_LOG_CHARS = 300  # tool results longer than this are shortened in the terminal log

SYSTEM_PROMPT = """You are a text analysis agent. You answer the user's request by calling the text analysis tools
you are given, and you decide each next step from the results you have seen so far.

How to work:
- Decide which tool or tools the request needs. Call a tool only when it is needed; if the request needs no tool
  (a greeting, a general question), answer directly.
- After every tool result, look at it and decide the next step. The result of one tool may mean another tool is
  needed (for example: a negative sentiment may call for checking the topic, a found e-mail or date may be worth
  reporting). Do not call tools you do not need.
- Every tool returns {"ok": true, "result": ...} or {"ok": false, "error": "..."}. If ok is false, read the error
  and decide: call the tool again with corrected arguments, try a different tool, ask the user for what is missing,
  or explain why the task cannot be done. Never invent a tool result.
- Do not call the same tool with the same arguments twice.
- If the request is unclear or the text to analyse is missing, ask the user instead of guessing.
- When you have enough information, give a short final answer based on the tool results.
  Answer in the same language as the user."""


class Agent:
    """Keeps the conversation across turns, so a follow-up such as an answer to the agent's question works."""

    def __init__(self, client, router: LLMRouter | None = None):
        self.mcp = client
        self.llm = router or LLMRouter(load_providers(), log=log)
        self.tools: list[dict] = []
        self.messages: list[dict] = []
        self.reset()

    def reset(self) -> None:
        """Forget the conversation (the 'new' command in the terminal)."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    async def load_tools(self) -> list[str]:
        """Discover the server's tools through MCP and convert them to the LLM's function format."""
        discovered = await discover_tools(self.mcp)
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"] or {"type": "object", "properties": {}},
                },
            }
            for t in discovered
        ]
        return [t["name"] for t in discovered]

    async def run(self, user_request: str) -> str:
        """Handle one user request and return the final answer."""
        if not self.tools:
            names = await self.load_tools()
            log(f"discovered tools: {', '.join(names) or '(none)'}")

        start = len(self.messages)
        self.messages.append({"role": "user", "content": user_request})
        done_calls: set[tuple[str, str]] = set()  # (tool, args) already called for this request

        try:
            for step in range(1, MAX_STEPS + 1):
                reply, provider = self.llm.chat(self.messages, self.tools)
                msg = reply.choices[0].message

                if not msg.tool_calls:  # no tool call means the agent decided the task is complete
                    answer = (msg.content or "").strip() or "(the model returned an empty answer)"
                    self.messages.append({"role": "assistant", "content": answer})
                    log(f"step {step} [{provider.label}]: final answer")
                    return answer

                self.messages.append(assistant_message(msg))
                if msg.content and msg.content.strip():
                    log(f"step {step} [{provider.label}]: thinking: {shorten(msg.content.strip())}")

                for call in msg.tool_calls:
                    observation = await self._run_tool_call(
                        f"step {step} [{provider.label}]", call.function.name, call.function.arguments, done_calls
                    )
                    self.messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": json.dumps(observation, ensure_ascii=False)}
                    )

            # Step limit reached: ask for a final answer from what is known, without more tools.
            log(f"step limit ({MAX_STEPS}) reached, asking for a final answer")
            self.messages.append(
                {"role": "user", "content": "Stop calling tools. Give your final answer from the results so far."}
            )
            reply, _ = self.llm.chat(self.messages, tools=None)
            answer = (reply.choices[0].message.content or "").strip()
            self.messages.append({"role": "assistant", "content": answer})
            return answer

        except LLMError as exc:
            del self.messages[start:]  # drop the unfinished turn so the next request starts clean
            return f"Sorry, no language model could answer: {exc}"

    async def _run_tool_call(self, where: str, name: str, raw_args: str, done_calls: set) -> dict:
        """Validate one tool call from the LLM, run it through MCP and return the observation."""
        try:
            args = json.loads(raw_args or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            observation = {"ok": False, "error": f"invalid arguments, send a JSON object: {exc}"}
            log(f"{where}: {name}({shorten(raw_args, 60)}) -> {shorten(observation)}")
            return observation

        if name not in {t["function"]["name"] for t in self.tools}:
            observation = {"ok": False, "error": f"unknown tool '{name}'"}
        elif (key := (name, json.dumps(args, sort_keys=True))) in done_calls:
            observation = {"ok": False, "error": "this exact call was already made; use its earlier result"}
        else:
            done_calls.add(key)
            observation = normalize(await call_tool(self.mcp, name, args))

        log(f"{where}: {name}({format_args(args)}) -> {shorten(observation)}")
        return observation


def assistant_message(msg) -> dict:
    """Store the model's tool-call message for the next request.

    Each tool call is kept whole, including provider extras such as Gemini's thought signature
    (agent/llm.py removes those again for providers that do not use them).
    """
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [c.model_dump(exclude_none=True) for c in msg.tool_calls],
    }


def normalize(result) -> dict:
    """Make every tool result follow the {"ok", "result"} / {"ok", "error"} contract."""
    if not isinstance(result, dict) or "ok" not in result:
        return {"ok": True, "result": result}
    if not result["ok"] and "error" not in result:  # transport errors may carry the message in "result"
        return {"ok": False, "error": str(result.get("result", "unknown error"))}
    return result


def format_args(args: dict) -> str:
    return ", ".join(f"{k}={shorten(v, 60)}" for k, v in args.items())


def shorten(value, limit: int = MAX_LOG_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def log(message: str) -> None:
    print(f"  [agent] {message}", flush=True)
