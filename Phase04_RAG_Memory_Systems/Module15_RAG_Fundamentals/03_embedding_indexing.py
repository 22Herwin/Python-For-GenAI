"""Module 15.3 - Batched embeddings and a persistent ChromaDB index."""

from pathlib import Path
from typing import Any, Callable

from _amanai_client import embedding_model, get_client


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    client = get_client()
    selected_model = model or embedding_model()
    embeddings = []
    for start in range(0, len(texts), 100):
        response = client.embeddings.create(model=selected_model, input=texts[start:start + 100])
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


if __name__ == "__main__":
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("chunking", Path(__file__).with_name("02_chunking_strategies.py"))
    chunking = module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(chunking)

    source = Path(__file__).parent / "data" / "docs" / "rag_notes.txt"
    chunks = chunking.sentence_chunk(source.read_text(encoding="utf-8"), source.stem, sentences_per_chunk=1, overlap_sentences=0)
    vectors = embed_texts([chunk.text for chunk in chunks])
    indexer = RAGIndexer(collection_name="module15_embedding_demo", persist_dir="data/chroma_module15")
    added = indexer.index_chunks(chunks, {"source": source.name})

    print("=== Batched Embeddings and Persistent Index ===")
    print(f"Provider:        {'Amanai' if get_client().base_url.host == 'api.amanai.sh' else 'OpenAI'}")
    print(f"Embedding model: {embedding_model()}")
    print(f"Documents:       1 ({source.name})")
    print(f"Chunks:          {len(chunks)}")
    print(f"Vector dimension:{len(vectors[0]):>5}")
    print(f"Newly indexed:   {added}")
    print(f"Collection size: {indexer.count}")
