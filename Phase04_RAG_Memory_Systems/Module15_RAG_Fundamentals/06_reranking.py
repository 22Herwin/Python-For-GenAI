"""Module 15.6 - Two-stage retrieval with an injectable LLM reranker."""

import os
import json
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

LAST_RERANK_BACKEND = "not called"


def llm_rerank(query: str, chunks: list, score_fn: Callable[[str, list], list[float]], top_k: int = 3) -> list:
    if not chunks:
        return []
    scores = score_fn(query, chunks)
    if len(scores) != len(chunks):
        raise ValueError("The reranker must return one score per chunk")
    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    for chunk, score in ranked[:top_k]:
        chunk.score = max(0.0, min(float(score) / 10.0, 1.0))
    return [chunk for chunk, _ in ranked[:top_k]]


def openai_score(query: str, chunks: list) -> list[float]:
    """Use Amanai's native rerank endpoint and return scores on a 0-10 scale."""
    import httpx
    from openai import OpenAI

    global LAST_RERANK_BACKEND

    key = os.getenv("AMANAI_API_KEY")
    if not key:
        raise RuntimeError("AMANAI_API_KEY is required for the native rerank demo")
    base_url = os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1").rstrip("/")
    selected_model = os.getenv("AMANAI_RERANK_MODEL", "amanai/voyage-rerank-3-lite")

    def request(model: str):
        return httpx.post(
            f"{base_url}/rerank",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "query": query,
                "documents": [chunk.text for chunk in chunks],
                "top_n": len(chunks),
            },
            timeout=60,
        )

    native_models = list(dict.fromkeys([
        selected_model,
        "amanai/voyage-rerank-3-lite",
        "amanai/voyage-rerank-2.5-lite",
    ]))
    for model in native_models:
        response = request(model)
        if response.is_success:
            scores = [0.0] * len(chunks)
            for item in response.json()["results"]:
                scores[item["index"]] = float(item["relevance_score"]) * 10
            LAST_RERANK_BACKEND = f"native endpoint ({model})"
            return scores
        if response.status_code < 500:
            response.raise_for_status()

    # The native service can be temporarily unavailable. Keep the experiment
    # operational with a real Amanai chat-model judge and label the fallback.
    candidates = "\n".join(f"[{index}] {chunk.text}" for index, chunk in enumerate(chunks))
    client = OpenAI(api_key=key, base_url=base_url)
    chat_model = os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5")
    completion = client.chat.completions.create(
        model=chat_model,
        temperature=0,
        max_tokens=100,
        messages=[{
            "role": "user",
            "content": (
                "Score each document's relevance to the query from 0 to 10. "
                "Return only JSON in this exact shape: {\"scores\": [number, ...]}.\n"
                f"Query: {query}\nDocuments:\n{candidates}"
            ),
        }],
    )
    content = (completion.choices[0].message.content or "").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    scores = [float(value) for value in json.loads(content)["scores"]]
    if len(scores) != len(chunks):
        raise ValueError("Chat reranker returned an invalid number of scores")
    LAST_RERANK_BACKEND = f"chat fallback ({chat_model}) after native HTTP 5xx"
    return scores


def retrieve_and_rerank(query: str, retriever, score_fn: Callable = openai_score, first_pass_k: int = 10, final_k: int = 3) -> list:
    candidates = retriever.retrieve(query, k=first_pass_k)
    return candidates if len(candidates) <= final_k else llm_rerank(query, candidates, score_fn, final_k)


if __name__ == "__main__":
    from types import SimpleNamespace

    query = "How do embeddings support semantic search in RAG?"
    candidates = [
        SimpleNamespace(text="Embeddings convert text into vectors so semantically similar passages can be retrieved.", score=0.72),
        SimpleNamespace(text="FastAPI is an ASGI framework for building Python APIs.", score=0.69),
        SimpleNamespace(text="Reranking reorders first-pass candidates using query-document relevance.", score=0.65),
    ]
    ranked = llm_rerank(query, candidates, openai_score, top_k=3)
    print("=== Amanai Reranking ===")
    print(f"Backend: {LAST_RERANK_BACKEND}")
    print(f"Query: {query}\n")
    for rank, chunk in enumerate(ranked, 1):
        print(f"{rank}. relevance={chunk.score:.4f} - {chunk.text}")
