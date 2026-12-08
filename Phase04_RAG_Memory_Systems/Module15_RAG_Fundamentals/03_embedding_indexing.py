"""Module 15.3 - Batched embeddings and a persistent ChromaDB index."""

import os
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv()


def embed_texts(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    embeddings = []
    for start in range(0, len(texts), 100):
        response = client.embeddings.create(model=model, input=texts[start:start + 100])
        embeddings.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
    return embeddings


class RAGIndexer:
    def __init__(self, collection_name: str = "rag_docs", persist_dir: str = "data/chroma_db", embed_fn: Callable = embed_texts):
        import chromadb
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self._client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})
        self.embed_fn = embed_fn

    def index_chunks(self, chunks: list[Any], extra_metadata: dict | None = None) -> int:
        ids = [f"{c.doc_id}_chunk_{c.chunk_index}" for c in chunks]
        existing = set(self.collection.get(ids=ids, include=[])["ids"]) if ids else set()
        fresh = [(chunk_id, chunk) for chunk_id, chunk in zip(ids, chunks) if chunk_id not in existing]
        if not fresh:
            return 0
        texts = [chunk.text for _, chunk in fresh]
        self.collection.add(
            ids=[chunk_id for chunk_id, _ in fresh],
            documents=texts,
            embeddings=self.embed_fn(texts),
            metadatas=[{"doc_id": c.doc_id, "chunk_index": c.chunk_index, "char_start": c.char_start, "char_end": c.char_end, **(extra_metadata or {})} for _, c in fresh],
        )
        return len(fresh)

    def delete_document(self, doc_id: str) -> int:
        ids = self.collection.get(where={"doc_id": {"$eq": doc_id}}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    @property
    def count(self) -> int:
        return self.collection.count()
