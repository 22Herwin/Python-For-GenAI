import json
import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from backend.agent import AutonomousAgent
from backend.models import QueryRequest, QueryResponse
from backend.memory import SessionMemory

def anthropic_llm(system: str, messages: list[dict]):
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
