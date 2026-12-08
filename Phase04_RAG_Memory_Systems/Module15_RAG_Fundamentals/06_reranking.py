"""Module 15.6 - Two-stage retrieval with an injectable LLM reranker."""

import json
from typing import Callable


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
    import os
    from openai import OpenAI
    candidates = "\n\n".join(f"[{i}] {chunk.text}" for i, chunk in enumerate(chunks, 1))
    response = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
        model="gpt-4o-mini", temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": f"Score relevance 0-10. Return {{\"scores\": [...]}}.\nQuery: {query}\n{candidates}"}],
    )
    return [float(value) for value in json.loads(response.choices[0].message.content)["scores"]]


def retrieve_and_rerank(query: str, retriever, score_fn: Callable = openai_score, first_pass_k: int = 10, final_k: int = 3) -> list:
    candidates = retriever.retrieve(query, k=first_pass_k)
    return candidates if len(candidates) <= final_k else llm_rerank(query, candidates, score_fn, final_k)
