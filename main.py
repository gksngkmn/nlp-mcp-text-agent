"""Terminal entry point.

    python main.py              # uses the providers in LLM_PROVIDERS order (first one is active)
    python main.py --llm gemini # start with a specific provider

Commands: 'llm' shows the LLMs, 'llm <name>' switches LLM, 'new' starts a fresh conversation,
'tools' lists the discovered tools, 'quit' exits.
"""

import argparse
import asyncio
import sys

from dotenv import load_dotenv

from agent.agent import Agent, log
from agent.client import connect
from agent.llm import LLMError, LLMRouter, load_providers


async def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="MCP text analysis agent")
    parser.add_argument("--llm", help="provider to start with (groq, gemini, ollama)")
    args = parser.parse_args()

    try:
        router = LLMRouter(load_providers(), log=log)
    except LLMError as exc:
        sys.exit(str(exc))
    if args.llm and not router.use(args.llm):
        sys.exit(f"LLM '{args.llm}' is not configured. Configured: {', '.join(router.names())}")

    async with connect() as client:
        agent = Agent(client, router)
        names = await agent.load_tools()
        print("Text analysis agent")
        print(f"LLMs (fallback order): {', '.join(p.label for p in router.providers)}  -> active: {router.current.name}")
        print(f"Tools discovered over MCP: {', '.join(names) or '(none)'}")
        print("Type a request. Commands: llm [name], new, tools, quit")

        while True:
            try:
                request = (await asyncio.to_thread(input, "\nYou> ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            command, _, arg = request.partition(" ")
            command = command.lower()
            if command in {"exit", "quit", "q"}:
                break
            if command == "new":
                agent.reset()
                print("(new conversation)")
            elif command == "tools":
                print(", ".join(await agent.load_tools()))
            elif command == "llm":
                if arg and not router.use(arg.strip()):
                    print(f"'{arg.strip()}' is not configured. Configured: {', '.join(router.names())}")
                print(f"active LLM: {router.current.label}")
            elif request:
                print("Agent>", await agent.run(request))


if __name__ == "__main__":
    asyncio.run(main())
