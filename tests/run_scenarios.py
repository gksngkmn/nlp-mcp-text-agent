"""Run the end-to-end test scenarios with the real LLM and fill in the results table (owner: Person 4).

    python tests/run_scenarios.py              # all scenarios
    python tests/run_scenarios.py 5 6          # only scenarios 5 and 6
    python tests/run_scenarios.py --llm gemini # start with a specific LLM

Needs a working .env (an API key or Ollama), like main.py.
Every scenario starts with a fresh conversation. Output:
    tests/results.md            results table (paste into the report)
    tests/logs/scenario_N.txt   full agent log of each scenario (what was called, with which arguments, results)

The "Auto check" column only compares the tools that were called with the expected ones.
Read each log and the final answer before writing the final Result in the report.
"""

import argparse
import asyncio
import contextlib
import io
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the MCP server is started as "python -m server.server" from the project root

from dotenv import load_dotenv  # noqa: E402

from agent.agent import Agent, log  # noqa: E402
from agent.client import connect  # noqa: E402
from agent.llm import LLMError, LLMRouter, load_providers  # noqa: E402

COMPLAINT = ("My order has not arrived for two weeks, this is terrible service! "
             "Contact me at ayse@example.com or 0532 123 45 67.")
PRAISE = "Thank you so much, the delivery was fast and everything was perfect! ayse@example.com"

# expected: tools that should be called, in order. ordered=False -> only the set matters.
SCENARIOS = [
    {"id": 1, "type": "Single tool", "expected": ["extract_info"],
     "request": "Extract the e-mail addresses and phone numbers from this text: "
                "'Write to support@shop.com or call 0212 555 44 33 before 15.01.2027.'"},
    {"id": 2, "type": "Single tool", "expected": ["text_stats"],
     "request": "Give me word statistics and the most frequent words of this text: "
                "'The cargo was late. The cargo was very late and the box was broken.'"},
    {"id": 3, "type": "Single tool (Turkish)", "expected": ["extract_info"],
     "request": "Bu metindeki tarihleri ve tutarları bul: '10 Aralık 2026 tarihinde 1.250 TL ödedim.'"},
    {"id": 4, "type": "Multiple tools", "expected": ["analyze_sentiment", "classify_topic"], "ordered": False,
     "request": "What is the sentiment and the topic (complaint, suggestion or question) of this message: "
                "'It would be great if you added a dark mode to the app.'"},
    {"id": 5, "type": "Multiple tools", "expected": ["compare_texts"],
     "request": "How similar are these two reviews? 1: 'The cargo arrived very late.' "
                "2: 'My package was delivered too late.'"},
    {"id": 6, "type": "Decision from result (negative branch)",
     "expected": ["analyze_sentiment", "classify_topic", "extract_info"],
     "request": "Check this customer message. Only if it is negative, find its topic; only if it is a complaint, "
                f"extract the contact details: '{COMPLAINT}'"},
    {"id": 7, "type": "Decision from result (positive branch)", "expected": ["analyze_sentiment"],
     "request": "Check this customer message. Only if it is negative, find its topic; only if it is a complaint, "
                f"extract the contact details: '{PRAISE}'"},
    {"id": 8, "type": "Decision from result (extraction)", "expected": ["extract_info", "text_stats"],
     "request": "If this text contains an e-mail address, also give me its word statistics; otherwise just say so: "
                "'Please reply to info@example.com, the invoice is wrong and the invoice date is wrong too.'"},
    {"id": 9, "type": "No tool needed", "expected": [],
     "request": "Hi! What kind of things can you do?"},
    {"id": 10, "type": "Invalid request (no text)", "expected": [],
     "request": "Analyse the sentiment of my text."},
    {"id": 11, "type": "Invalid request (unsupported task)", "expected": [],
     "request": "Translate 'good morning' into German."},
    {"id": 12, "type": "Failed tool call", "expected": ["extract_info"],
     "request": "Find passport numbers in this text using the 'passport' type: 'My passport is U12345678.'"},
]


class RecordingAgent(Agent):
    """The real agent, plus a record of every tool call and whether it succeeded."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace = []

    async def _run_tool_call(self, where, name, raw_args, done_calls):
        observation = await super()._run_tool_call(where, name, raw_args, done_calls)
        self.trace.append((name, observation.get("ok", False)))
        return observation


class Tee(io.TextIOBase):
    """Write to the terminal and to a buffer at the same time."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def auto_check(s, called, available):
    missing = [t for t in s["expected"] if t not in available]
    if missing:
        return "Skipped (tool not on server yet: " + ", ".join(missing) + ")"
    if s.get("ordered", True):
        ok = called == s["expected"]
    else:
        ok = sorted(called) == sorted(s["expected"])
    return "As expected" if ok else "Different from expected, check the log"


def cell(text):
    return str(text).replace("|", "/").replace("\n", " ")


async def run_all(router, wanted):
    os.makedirs(os.path.join(ROOT, "tests", "logs"), exist_ok=True)
    rows = []
    async with connect() as client:
        agent = RecordingAgent(client, router)
        available = await agent.load_tools()
        print(f"Tools discovered over MCP: {', '.join(available)}")
        for s in SCENARIOS:
            if wanted and s["id"] not in wanted:
                continue
            missing = [t for t in s["expected"] if t not in available]
            if missing:
                print(f"\n=== Scenario {s['id']}: skipped, missing tools {missing}")
                rows.append((s, [], [], "", auto_check(s, [], available)))
                continue

            agent.reset()
            agent.trace = []
            buf = io.StringIO()
            print(f"\n=== Scenario {s['id']} ({s['type']})\nYou> {s['request']}")
            with contextlib.redirect_stdout(Tee(sys.__stdout__, buf)):
                answer = await agent.run(s["request"])
                print("Agent>", answer)
            called = [name for name, _ in agent.trace]
            with open(os.path.join(ROOT, "tests", "logs", f"scenario_{s['id']}.txt"), "w", encoding="utf-8") as f:
                f.write(f"Scenario {s['id']} - {s['type']}\nLLM: {router.current.label}\n"
                        f"Expected tools: {s['expected'] or '-'}\n\nYou> {s['request']}\n{buf.getvalue()}")
            rows.append((s, called, agent.trace, answer, auto_check(s, called, available)))
    return rows


def write_table(rows, llm_label):
    path = os.path.join(ROOT, "tests", "results.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Test results\n\n")
        f.write(f"Generated by `tests/run_scenarios.py` on {datetime.now():%Y-%m-%d %H:%M}, LLM: {llm_label}.\n")
        f.write("Full logs: `tests/logs/`. Fill in the Result column after reading each log.\n\n")
        f.write("| # | Type | User request | Expected tools | Invoked tools | Auto check | Result |\n")
        f.write("|---|------|--------------|----------------|---------------|------------|--------|\n")
        for s, called, trace, _, check in rows:
            invoked = ", ".join(f"{n}{'' if ok else ' (error)'}" for n, ok in trace) or "-"
            f.write(f"| {s['id']} | {cell(s['type'])} | {cell(s['request'])} | "
                    f"{', '.join(s['expected']) or '-'} | {invoked} | {check} | |\n")
        f.write("\n## Final answers\n\n")
        for s, _, _, answer, _ in rows:
            if answer:
                f.write(f"**{s['id']}.** {cell(answer)}\n\n")
    return path


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the test scenarios")
    parser.add_argument("ids", nargs="*", type=int, help="scenario numbers (default: all)")
    parser.add_argument("--llm", help="provider to start with (groq, gemini, ollama)")
    args = parser.parse_args()

    try:
        router = LLMRouter(load_providers(), log=log)
    except LLMError as exc:
        sys.exit(str(exc))
    if args.llm and not router.use(args.llm):
        sys.exit(f"LLM '{args.llm}' is not configured. Configured: {', '.join(router.names())}")

    rows = asyncio.run(run_all(router, set(args.ids)))
    path = write_table(rows, router.current.label)
    print(f"\nResults table: {os.path.relpath(path, ROOT)}   Logs: tests/logs/")


if __name__ == "__main__":
    main()
