#!/usr/bin/env python3
\"\"\"Simple FastAPI server for web chat with CodingAgent. Run: uvicorn chat_server:app --reload\"\"\"

import asyncio
import json
from typing import AsyncGenerator, Dict, List
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from coding_agent.agent import CodingAgent

app = FastAPI(title="BLACKBOXAI Chat Server")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

agent = CodingAgent()
history: List[Dict[str, str]] = [{"role": "system", "content": "You are BLACKBOXAI, ready to answer anything!"}]

@app.get("/")
async def root():
    return {"message": "Chat server running. Open demo.html for UI. POST to /chat {task: str}"}

@app.post("/chat")
async def chat(request: Request) -> StreamingResponse:
    data = await request.json()
    task = data.get("task", "")
    global history
    
    async def stream():
        async for line in agent.run(task, history):
            yield f"data: {json.dumps({'content': str(line)})}\n\n"
        history.append({"role": "user", "content": task})
    
    return StreamingResponse(stream(), media_type="text/event-stream")

@app.get("/clear")
async def clear():
    global history
    history = [{"role": "system", "content": "Chat cleared. Ask anything!"}]
    return {"status": "cleared"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
