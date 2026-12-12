"""Agent loop and error-handling tests (owner: Person 4).

Run: python -m pytest tests/test_agent.py -v

The real agent (agent/agent.py) and the real MCP server are used; every tool call goes through MCP.
Only the LLM is replaced by a scripted fake, so the tests need no API key, cost nothing and always give the
same result. This lets us check exactly how the agent reacts to each kind of failure:
unknown tool, invalid arguments, missing arguments, tool errors, repeated calls, the step limit
and an LLM outage.
"""

import asyncio
import json
from types import SimpleNamespace

import agent.agent as agent_module
from agent.agent import MAX_STEPS, Agent
from agent.client import connect
from agent.llm import LLMError

TEXT = "Siparişim gelmedi! Bana ali.veli@example.com adresinden ulaşın."


# ---------- a scripted stand-in for the LLM ----------

class ToolCall:
    def __init__(self, i, name, arguments):
        self.id = f"call_{i}"
        self.type = "function"
        self.function = SimpleNamespace(name=name, arguments=arguments)

    def model_dump(self, exclude_none=True):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name, "arguments": self.function.arguments}}


def reply(content=None, calls=()):
    """Build an object shaped like an OpenAI chat completion.
    calls: list of (tool_name, arguments); arguments is a dict, or a raw string to simulate broken JSON."""
    tool_calls = [ToolCall(i, n, a if isinstance(a, str) else json.dumps(a)) for i, (n, a) in enumerate(calls)]
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeLLM:
    """Plays a script. Each step is either a fixed reply or a function(messages) -> reply,
    so a step can decide from the tool results the agent sent back, like a real LLM."""

    def __init__(self, *script, fail=False):
        self.script = list(script)
        self.fail = fail
        self.calls = 0
        self.current = SimpleNamespace(label="fake:test", name="fake")

    def chat(self, messages, tools=None):
        if self.fail:
            raise LLMError("all providers are down (simulated)")
        self.calls += 1
        if tools is None:  # the agent asks for a final answer without tools (step limit)
            return reply("final answer after step limit"), self.current
        step = self.script.pop(0) if self.script else reply("done")
        return (step(messages) if callable(step) else step), self.current


def run_agent(llm, request):
    """Run one request through the real agent + real MCP server. Returns (answer, observations, agent)."""
    async def go():
        async with connect() as client:
            agent = Agent(client, llm)
            await agent.load_tools()
            answer = await agent.run(request)
            return answer, agent
    answer, agent = asyncio.run(go())
    observations = [json.loads(m["content"]) for m in agent.messages if m["role"] == "tool"]
    return answer, observations, agent


def last_observation(messages):
    return json.loads([m for m in messages if m["role"] == "tool"][-1]["content"])


def quiet(monkeypatch):
    monkeypatch.setattr(agent_module, "log", lambda *_: None)


# ---------- normal behaviour ----------

def test_tools_are_discovered_over_mcp(monkeypatch):
    quiet(monkeypatch)

    async def go():
        async with connect() as client:
            return await Agent(client, FakeLLM()).load_tools()
    names = asyncio.run(go())
    assert {"extract_info", "text_stats"} <= set(names)


def test_request_without_tools(monkeypatch):
    quiet(monkeypatch)
    answer, observations, _ = run_agent(FakeLLM(reply("Hello! I analyse texts.")), "Hi, what can you do?")
    assert answer == "Hello! I analyse texts."
    assert observations == []  # no tool was called


def test_single_tool_result_reaches_the_llm(monkeypatch):
    quiet(monkeypatch)
    llm = FakeLLM(reply(calls=[("extract_info", {"text": TEXT})]), reply("Found one e-mail."))
    answer, observations, _ = run_agent(llm, "Extract the contact info")
    assert observations[0]["ok"] is True
    assert observations[0]["result"]["email"] == ["ali.veli@example.com"]
    assert answer == "Found one e-mail."


def test_next_step_depends_on_tool_result(monkeypatch):
    """The second decision is made from the first tool's real result (dynamic decision)."""
    quiet(monkeypatch)

    def decide(messages):
        found = last_observation(messages)["result"]
        if found["email"]:
            return reply(calls=[("text_stats", {"text": TEXT, "top_n": 3})])
        return reply("No contact info, nothing else to do.")

    llm = FakeLLM(reply(calls=[("extract_info", {"text": TEXT})]), decide, reply("done"))
    _, observations, _ = run_agent(llm, "If there is an e-mail, also give text statistics")
    assert len(observations) == 2 and observations[1]["ok"] is True  # branch taken: e-mail was found

    llm = FakeLLM(reply(calls=[("extract_info", {"text": "No contacts here."})]), decide)
    answer, observations, _ = run_agent(llm, "If there is an e-mail, also give text statistics")
    assert len(observations) == 1 and "nothing else" in answer  # other branch: stopped after one tool


def test_multiple_tools_in_one_step(monkeypatch):
    quiet(monkeypatch)
    llm = FakeLLM(reply(calls=[("extract_info", {"text": TEXT}), ("text_stats", {"text": TEXT})]), reply("ok"))
    _, observations, _ = run_agent(llm, "Extract info and give statistics")
    assert [o["ok"] for o in observations] == [True, True]


# ---------- error handling: the agent never crashes, the LLM always gets a readable error ----------

def test_tool_reports_error_and_agent_recovers(monkeypatch):
    quiet(monkeypatch)

    def retry_with_text(messages):
        assert last_observation(messages) == {"ok": False, "error": "text is empty"}
        return reply(calls=[("extract_info", {"text": TEXT})])

    llm = FakeLLM(reply(calls=[("extract_info", {"text": "   "})]), retry_with_text, reply("recovered"))
    answer, observations, _ = run_agent(llm, "Extract info from my text")
    assert [o["ok"] for o in observations] == [False, True]
    assert answer == "recovered"


def test_unknown_tool(monkeypatch):
    quiet(monkeypatch)
    llm = FakeLLM(reply(calls=[("translate", {"text": "hi"})]), reply("I cannot translate."))
    answer, observations, _ = run_agent(llm, "Translate this")
    assert observations[0] == {"ok": False, "error": "unknown tool 'translate'"}
    assert answer == "I cannot translate."


def test_broken_json_arguments(monkeypatch):
    quiet(monkeypatch)
    llm = FakeLLM(reply(calls=[("extract_info", '{"text": "abc"')]), reply("fixed"))
    _, observations, _ = run_agent(llm, "Extract info")
    assert observations[0]["ok"] is False and "invalid arguments" in observations[0]["error"]


def test_missing_argument(monkeypatch):
    quiet(monkeypatch)
    llm = FakeLLM(reply(calls=[("text_stats", {})]), reply("asked user"))
    _, observations, _ = run_agent(llm, "Give statistics")
    assert observations[0]["ok"] is False and "text" in observations[0]["error"]


def test_wrong_argument_value(monkeypatch):
    quiet(monkeypatch)
    llm = FakeLLM(reply(calls=[("extract_info", {"text": TEXT, "types": ["passport"]})]), reply("ok"))
    _, observations, _ = run_agent(llm, "Find passport numbers")
    assert observations[0]["ok"] is False and "unknown types" in observations[0]["error"]


def test_repeated_identical_call_is_blocked(monkeypatch):
    quiet(monkeypatch)
    same = ("extract_info", {"text": TEXT})
    llm = FakeLLM(reply(calls=[same]), reply(calls=[same]), reply("ok"))
    _, observations, _ = run_agent(llm, "Extract info")
    assert observations[0]["ok"] is True
    assert observations[1]["ok"] is False and "already made" in observations[1]["error"]


def test_step_limit_always_terminates(monkeypatch):
    """An LLM that never stops calling tools is cut off after MAX_STEPS and a final answer is still given."""
    quiet(monkeypatch)
    endless = [reply(calls=[("text_stats", {"text": f"word number {i}"})]) for i in range(MAX_STEPS + 5)]
    llm = FakeLLM(*endless)
    answer, observations, _ = run_agent(llm, "Loop forever")
    assert len(observations) == MAX_STEPS
    assert answer == "final answer after step limit"


def test_llm_outage_is_reported_and_state_is_clean(monkeypatch):
    quiet(monkeypatch)
    answer, _, agent = run_agent(FakeLLM(fail=True), "Analyse this")
    assert answer.startswith("Sorry, no language model could answer")
    assert [m["role"] for m in agent.messages] == ["system"]  # the failed turn was rolled back
