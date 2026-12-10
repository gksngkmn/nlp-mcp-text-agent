"""Terminal entry point: python main.py"""

import asyncio

from dotenv import load_dotenv

from agent.agent import run_agent
from agent.client import connect


async def main() -> None:
    load_dotenv()
    async with connect() as client:
        while True:
            try:
                request = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if request.lower() in {"exit", "quit", "q"}:
                break
            if request:
                print("Agent>", await run_agent(client, request))


if __name__ == "__main__":
    asyncio.run(main())
