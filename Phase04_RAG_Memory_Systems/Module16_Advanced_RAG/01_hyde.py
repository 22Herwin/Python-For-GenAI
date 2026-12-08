"""Module 16.1 - Hypothetical Document Embeddings (HyDE)."""

from typing import Callable


def hyde_retrieve(query: str, generate_hypothesis: Callable[[str], str], search: Callable[[str, int], list], k: int = 5, use_both: bool = True) -> list:
    hypothesis = generate_hypothesis(query)
    result_lists = [search(hypothesis, k)]
    if use_both:
        result_lists.append(search(query, k))
    best: dict[str, object] = {}
    for results in result_lists:
        for item in results:
            item_id = getattr(item, "id", f"{getattr(item, 'doc_id', '')}:{getattr(item, 'chunk_index', 0)}")
            if item_id not in best or item.score > best[item_id].score:
                best[item_id] = item
    return sorted(best.values(), key=lambda item: item.score, reverse=True)[:k]
