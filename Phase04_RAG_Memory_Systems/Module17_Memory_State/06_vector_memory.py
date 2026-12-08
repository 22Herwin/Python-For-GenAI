"""Module 17.6 - Searchable long-term conversation memory."""

import time
import uuid
from pathlib import Path
from typing import Callable


class VectorMemory:
    def __init__(self, session_id: str, embed_fn: Callable[[list[str]], list[list[float]]], persist_dir: str = "data/vector_memory"):
        import chromadb
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.session_id, self.embed_fn = session_id, embed_fn
        self.collection = chromadb.PersistentClient(path=persist_dir).get_or_create_collection(f"memory_{session_id.replace('-', '_')}", metadata={"hnsw:space": "cosine"})

    def add_turn(self, role: str, content: str) -> None:
        self.collection.add(ids=[str(uuid.uuid4())], documents=[content], embeddings=[self.embed_fn([content])[0]], metadatas=[{"role": role, "timestamp": time.time()}])

    def recall(self, query: str, k: int = 5, role_filter: str | None = None) -> list[dict]:
        if self.collection.count() == 0:
            return []
        kwargs = {"query_embeddings": [self.embed_fn([query])[0]], "n_results": min(k, self.collection.count()), "include": ["documents", "metadatas", "distances"]}
        if role_filter:
            kwargs["where"] = {"role": {"$eq": role_filter}}
        result = self.collection.query(**kwargs)
        return [{"content": text, "role": meta["role"], "timestamp": meta["timestamp"], "relevance": round(1 - distance / 2, 4)} for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])]
