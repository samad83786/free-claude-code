"""Core AI Coding Agent - Now supports asking anything!"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import AsyncGenerator, List, Dict

import openai
from loguru import logger

from coding_agent.tools import call_tool, WORKSPACE

with open(Path(__file__).parent / "system_prompt.md", "r") as f:
    SYSTEM_PROMPT = f.read()


async def parse_llm_response(content: str) -> dict | None:
    """Parse LLM JSON response."""
    try:
        start = content.find('{')
        end = content.rfind('}') + 1
        json_str = content[start:end]
        return json.loads(json_str)
    except:
        return None


class CodingAgent:
    def __init__(self, workspace: Path = WORKSPACE):
        self.workspace = workspace
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            self.client = openai.AsyncOpenAI(api_key=api_key)
        else:
            self.client = None
            logger.warning("OPENAI_API_KEY not set. Some features limited.")

    async def run(self, task: str, history: List[Dict[str, str]] = None) -> AsyncGenerator[str, None]:
        """Run agent on any query or task. Multi-turn conversation supported. Use GPT if key set."""
        logger.info(f"Query: {task}")

        if self.client is None:
            yield "To ask anything with full AI power, set export OPENAI_API_KEY=sk-... (get free from platform.openai.com)\\n"
            yield "Updated prompt allows unrestricted queries. Tools available for coding. What do you want to know?\\n"
            yield f"Example: {task[:50]}...\\n"
            return

        messages: List[Dict[str, str]] = history.copy() if history else []
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        messages.append({"role": "user", "content": task})

        try:
            stream = await self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                stream=True,
            )

            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

            logger.info("Query complete.")
        except Exception as e:
            logger.error(f"LLM error: {e}")
            yield f"Error connecting to LLM: {str(e)}. Check API key/credits.\\n"

async def main(task: str):
    agent = CodingAgent()
    async for line in agent.run(task):
        print(line, end="", flush=True)

if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "ask me anything demo"
    asyncio.run(main(task))

