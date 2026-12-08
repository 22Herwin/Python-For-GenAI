"""Module 15.7 - Provider-neutral end-to-end RAG orchestration."""

from typing import Callable


class RAGPipeline:
    def __init__(self, indexer, retriever, prompt_builder, generator: Callable[[str, str], str]):
        self.indexer, self.retriever = indexer, retriever
        self.prompt_builder, self.generator = prompt_builder, generator

    def add_chunks(self, chunks: list, metadata: dict | None = None) -> int:
        return self.indexer.index_chunks(chunks, metadata)

    def query(self, question: str, k: int = 3, metadata_filter: dict | None = None) -> dict:
        chunks = self.retriever.retrieve(question, k=k, metadata_filter=metadata_filter)
        system, user = self.prompt_builder.build(question, chunks)
        return {
            "question": question,
            "answer": self.generator(system, user),
            "sources": [{"doc_id": c.doc_id, "chunk_index": c.chunk_index, "score": c.score} for c in chunks],
            "chunks_used": len(chunks),
        }
