"""Module 16.5 - Iterative multi-hop retrieval."""

from typing import Callable


def multi_hop_rag(question: str, retrieve: Callable[[str, int], list], plan_follow_up: Callable[[str, list], str | None], max_hops: int = 3, k_per_hop: int = 3) -> dict:
    chunks, seen, queries = [], set(), [question]
    for hop in range(max_hops):
        for chunk in retrieve(queries[-1], k_per_hop):
            key = f"{getattr(chunk, 'doc_id', '')}:{getattr(chunk, 'chunk_index', '')}:{getattr(chunk, 'text', '')[:30]}"
            if key not in seen:
                seen.add(key)
                chunks.append(chunk)
        if hop == max_hops - 1:
            break
        follow_up = plan_follow_up(question, chunks)
        if not follow_up:
            break
        queries.append(follow_up)
    return {"chunks": chunks, "hops": len(queries), "queries_used": queries}
