"""Interactive chat interface for Coding Agent - Ask anything!"""

import asyncio
from typing import List, Dict

from coding_agent.agent import CodingAgent

async def chat():
    agent = CodingAgent()
    print("BLACKBOXAI Agent Chat - Ask ANYTHING! (quit/exit/q to exit)")
    print("Pro Tip: export OPENAI_API_KEY=sk-your-key for GPT responses.")
    print("(Uses unrestricted system prompt)")
    print("You: ", end="")
    task = input().strip()
    history: List[Dict[str, str]] = []
    while task and task.lower() not in ('quit', 'exit', 'q'):
        print("\n🤖 AI:")
        full_response = ""
        async for line in agent.run(task, history):
            print(line, end="", flush=True)
            full_response += str(line)
        history.append({"role": "user", "content": task})
        history.append({"role": "assistant", "content": full_response.strip()})
        print("\n\nYou: ", end="")
        task = input().strip()
    print("\\nThanks for chatting!")

if __name__ == "__main__":
    asyncio.run(chat())

