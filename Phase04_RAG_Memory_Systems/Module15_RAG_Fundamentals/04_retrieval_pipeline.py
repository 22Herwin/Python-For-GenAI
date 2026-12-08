"""Module 15.4 - Semantic retrieval with optional metadata filtering."""

from dataclasses import dataclass
from typing import Callable


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


class RAGRetriever:
    def __init__(self, collection, embed_fn: Callable[[list[str]], list[list[float]]]):
        self.collection = collection
        self.embed_fn = embed_fn

    def retrieve(self, query: str, k: int = 5, metadata_filter: dict | None = None) -> list[RetrievedChunk]:
        if self.collection.count() == 0:
            return []
        kwargs = {
            "query_embeddings": [self.embed_fn([query])[0]],
            "n_results": min(k, self.collection.count()),
            "include": ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            kwargs["where"] = metadata_filter
        result = self.collection.query(**kwargs)
        chunks = [
            RetrievedChunk(text, meta.get("doc_id", ""), meta.get("chunk_index", 0), round(1 - distance / 2, 4), meta)
            for text, distance, meta in zip(result["documents"][0], result["distances"][0], result["metadatas"][0])
        ]
        return sorted(chunks, key=lambda chunk: chunk.score, reverse=True)
