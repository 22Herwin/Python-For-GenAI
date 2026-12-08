import os
from pathlib import Path
import chromadb
from openai import OpenAI
from src.ingestion import ingest_file

class ResearchIndex:
    def __init__(self, persist_dir: str = "data/chroma_db"):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.collection = chromadb.PersistentClient(path=persist_dir).get_or_create_collection("research_docs", metadata={"hnsw:space": "cosine"})
        self.openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.openai.embeddings.create(model="text-embedding-3-small", input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def add_file(self, path: str, source_name: str | None = None) -> int:
        chunks = ingest_file(path)
        if source_name:
            for chunk in chunks:
                chunk.source = source_name
                chunk.__post_init__()
        existing = set(self.collection.get(include=[])["ids"])
        chunks = [chunk for chunk in chunks if chunk.doc_id not in existing]
        if chunks: self.collection.add(ids=[c.doc_id for c in chunks], documents=[c.text for c in chunks], embeddings=self.embed([c.text for c in chunks]), metadatas=[{"source": c.source, "page": c.page or 0, "chunk_index": c.chunk_index} for c in chunks])
        return len(chunks)

    def sources(self) -> list[str]:
        return sorted({m["source"] for m in self.collection.get(include=["metadatas"])["metadatas"]}) if self.collection.count() else []

    def remove(self, source: str) -> int:
        ids = self.collection.get(where={"source": {"$eq": source}}, include=[])["ids"]
        if ids: self.collection.delete(ids=ids)
        return len(ids)
