import json
import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from backend.agent import AutonomousAgent
from backend.models import QueryRequest, QueryResponse
from backend.memory import SessionMemory

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parents[1] / ".env")

def anthropic_llm(system: str, messages: list[dict]):
    if os.getenv("AMANAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(api_key=os.environ["AMANAI_API_KEY"], base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"))
        response = client.chat.completions.create(model=os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5"), max_tokens=1024, messages=[{"role": "system", "content": system}] + messages)
        return response.choices[0].message.content or ""
    import anthropic
    response = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.create(model="claude-sonnet-4-5", max_tokens=1024, system=system, messages=messages)
    return response.content[0].text

app = FastAPI(title="Autonomous Agent API")
agent = AutonomousAgent(anthropic_llm)
memory = SessionMemory()

@app.post("/agent/query", response_model=QueryResponse)
def query(body: QueryRequest):
    memory.add_message(body.session_id, "user", body.query)
    result = agent.run(body.query, body.session_id)
    memory.add_message(body.session_id, "assistant", result["answer"])
    return {**result, "session_id": body.session_id}

@app.post("/agent/query/stream")
def stream(body: QueryRequest):
    def events():
        queued = []
        result = agent.run(body.query, body.session_id, queued.append)
        for event in queued: yield f"data: {json.dumps({'type': 'tool_call', **event})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'answer': result['answer']})}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

@app.get("/health")
def health(): return {"status": "ok"}

@app.get("/agent/sessions/{session_id}")
def session(session_id: str): return {"session_id": session_id, "messages": memory.history(session_id), "notes": memory.notes(session_id)}
