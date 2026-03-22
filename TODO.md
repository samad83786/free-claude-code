# Chat Where You Can Ask Anything - IMPLEMENTATION PLAN

## Approved Plan Summary
- Transform demo.html to full web chat UI.
- Add chat_server.py for backend.
- Update this TODO.md.
- Test terminal/web chat.

## Steps to Complete
- [x] 1. Create coding_agent/chat_server.py (FastAPI backend using CodingAgent for /chat endpoint, streaming).
- [x] 2. Update coding_agent/demo.html to interactive chat UI (HTML/JS fetch to localhost:8000/chat).
- [x] 3. Test terminal chat: python coding_agent/chat.py (already functional)
- [x] 4. Install deps: uv add fastapi uvicorn openai ✓; uvicorn coding_agent.chat_server:app --reload
- [ ] 5. Test web chat: open coding_agent/demo.html in browser.
- [ ] 6. Mark complete, provide final usage.

Previous free-chat todos checked ✓
