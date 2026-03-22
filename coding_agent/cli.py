"""CLI entrypoint for Coding Agent."""

import asyncio
import sys

from coding_agent.agent import main
from coding_agent.chat import chat

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == 'chat':
        asyncio.run(chat())
    else:
        task = ' '.join(args) or "chat demo"
        asyncio.run(main(task))

