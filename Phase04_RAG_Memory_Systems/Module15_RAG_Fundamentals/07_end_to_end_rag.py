"""Module 15.7 - Provider-neutral end-to-end RAG orchestration."""

from typing import Callable
from pathlib import Path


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


if __name__ == "__main__":
    from importlib.util import module_from_spec, spec_from_file_location

    def load_sibling(filename: str, name: str):
        spec = spec_from_file_location(name, Path(__file__).with_name(filename))
        module = module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        return module

    chunking = load_sibling("02_chunking_strategies.py", "chunking")
    indexing = load_sibling("03_embedding_indexing.py", "indexing")
    retrieval = load_sibling("04_retrieval_pipeline.py", "retrieval")
    prompts = load_sibling("05_context_prompt_builder.py", "prompts")
    amanai = load_sibling("_amanai_client.py", "amanai")

    source = Path(__file__).parent / "data" / "docs" / "rag_notes.txt"
    text = source.read_text(encoding="utf-8")
    chunks = chunking.sentence_chunk(text, source.stem, sentences_per_chunk=1, overlap_sentences=0)
    indexer = indexing.RAGIndexer(collection_name="module15_end_to_end", persist_dir="data/chroma_module15")
    retriever = retrieval.RAGRetriever(indexer.collection, indexing.embed_texts)
    pipeline = RAGPipeline(indexer, retriever, prompts.RAGPromptBuilder(), amanai.generate_answer)
    added = pipeline.add_chunks(chunks, {"source": source.name})
    result = pipeline.query("Why are chunking and reranking useful in RAG?", k=3)

    print("=== End-to-End Amanai RAG ===")
    print(f"Chat model:      {amanai.chat_model()}")
    print(f"Embedding model: {amanai.embedding_model()}")
    print(f"New chunks:      {added}")
    print(f"Chunks used:     {result['chunks_used']}")
    print(f"\nQuestion: {result['question']}")
    print(f"\nAnswer: {result['answer']}")
    print("\nSources:")
    for source_info in result["sources"]:
        print(f"- {source_info['doc_id']} chunk {source_info['chunk_index']} (score={source_info['score']:.4f})")
