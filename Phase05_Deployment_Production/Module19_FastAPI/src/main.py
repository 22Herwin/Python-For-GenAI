import os
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from src.routers import chat, embeddings, health, rag

load_dotenv()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.openai = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY", "not-set"))
    app.state.anthropic = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "not-set"))
    app.state.start_time, app.state.requests_total = time.time(), 0
    yield
    await app.state.openai.close()
    await app.state.anthropic.close()

app = FastAPI(title="GenAI Backend API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(","), allow_methods=["GET", "POST"], allow_headers=["*"])

@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    request.app.state.requests_total += 1
    response.headers["X-Process-Time-Ms"] = str(round((time.perf_counter() - start) * 1000, 2))
    return response

app.include_router(chat.router, prefix="/v1", tags=["chat"])
app.include_router(embeddings.router, prefix="/v1", tags=["embeddings"])
app.include_router(rag.router, prefix="/v1", tags=["rag"])
app.include_router(health.router, tags=["operations"])
