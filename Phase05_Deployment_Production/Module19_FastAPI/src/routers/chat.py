import json
import time
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from src.middleware.auth import verify_api_key
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request, _key: str = Depends(verify_api_key)):
    start = time.perf_counter()
    response = await request.app.state.anthropic.messages.create(model=body.model, max_tokens=body.max_tokens, messages=[m.model_dump() for m in body.messages], **({"system": body.system_prompt} if body.system_prompt else {}))
    return ChatResponse(response=response.content[0].text, model=body.model, input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens, latency_ms=(time.perf_counter() - start) * 1000)

async def events(client, body: ChatRequest):
    try:
        async with client.messages.stream(model=body.model, max_tokens=body.max_tokens, messages=[m.model_dump() for m in body.messages], **({"system": body.system_prompt} if body.system_prompt else {})) as stream:
            async for token in stream.text_stream:
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            final = await stream.get_final_message()
            yield f"data: {json.dumps({'type': 'done', 'output_tokens': final.usage.output_tokens})}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request, _key: str = Depends(verify_api_key)):
    return StreamingResponse(events(request.app.state.anthropic, body), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
