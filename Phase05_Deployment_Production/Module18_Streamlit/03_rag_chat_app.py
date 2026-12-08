"""Module 18.3 - RAG chat with Amanai embeddings and generation."""

import hashlib
import os
import textwrap
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def client() -> OpenAI:
    return OpenAI(api_key=os.environ["AMANAI_API_KEY"], base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"))


def chunks(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    return [text[start:start + size] for start in range(0, len(text), size - overlap)]


def embed(texts: list[str]) -> list[list[float]]:
    response = client().embeddings.create(model=os.getenv("AMANAI_EMBEDDING_MODEL", "amanai/bge-m3"), input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def answer(question: str, context: str) -> str:
    response = client().chat.completions.create(
        model=os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5"),
        temperature=0,
        max_tokens=250,
        messages=[
            {"role": "system", "content": f"Answer only from this context:\n{context}"},
            {"role": "user", "content": question},
        ],
    )
    return response.choices[0].message.content or ""


def streamlit_app() -> None:
    import chromadb
    import streamlit as st

    st.set_page_config(page_title="RAG Chat", layout="wide")
    st.title("Chat with Your Documents")
    collection = chromadb.Client().get_or_create_collection("uploaded_docs", metadata={"hnsw:space": "cosine"})
    with st.sidebar:
        uploads = st.file_uploader("TXT or MD", type=["txt", "md"], accept_multiple_files=True)
        for upload in uploads or []:
            parts = chunks(upload.read().decode("utf-8", errors="ignore"))
            prefix = hashlib.md5(upload.name.encode()).hexdigest()[:8]
            ids = [f"{prefix}_{index}" for index in range(len(parts))]
            existing = set(collection.get(ids=ids, include=[])["ids"])
            fresh = [(item_id, value) for item_id, value in zip(ids, parts) if item_id not in existing]
            if fresh:
                collection.add(ids=[item[0] for item in fresh], documents=[item[1] for item in fresh], embeddings=embed([item[1] for item in fresh]), metadatas=[{"filename": upload.name}] * len(fresh))
                st.success(f"Indexed {len(fresh)} chunks from {upload.name}")
    if question := st.chat_input("Ask about indexed documents..."):
        with st.chat_message("user"):
            st.markdown(question)
        result = collection.query(query_embeddings=[embed([question])[0]], n_results=min(4, collection.count()), include=["documents"]) if collection.count() else {"documents": [[]]}
        context = "\n\n---\n\n".join(result["documents"][0]) or "No documents indexed."
        with st.chat_message("assistant"):
            st.markdown(answer(question, context))


def cli_demo() -> None:
    import chromadb

    collection = chromadb.Client().get_or_create_collection("module18_cli", metadata={"hnsw:space": "cosine"})
    existing = collection.get(include=[])["ids"]
    if existing:
        collection.delete(ids=existing)
    documents = [
        "Streamlit reruns the Python script after each user interaction.",
        "Session state preserves chat messages across Streamlit reruns.",
        "Resource caching avoids recreating expensive API clients.",
    ]
    collection.add(ids=["d1", "d2", "d3"], documents=documents, embeddings=embed(documents))
    question = "How are chat messages preserved across reruns?"
    result = collection.query(query_embeddings=[embed([question])[0]], n_results=2, include=["documents", "distances"])
    context = "\n".join(result["documents"][0])
    response = answer(question, context)
    print("=== Streamlit RAG Chat CLI Demo ===")
    print(f"Embedding model: {os.getenv('AMANAI_EMBEDDING_MODEL', 'amanai/bge-m3')}")
    print(f"Chat model:      {os.getenv('AMANAI_CHAT_MODEL', 'amanai/claude-sonnet-5.5')}")
    print(f"Indexed chunks:  {collection.count()}")
    print(f"Question:        {question}")
    safe_response = response.replace("’", "'").replace("‘", "'").replace("—", "-")
    wrapped_answer = textwrap.wrap(safe_response, width=92) or [""]
    print(f"Answer:          {wrapped_answer[0]}")
    for line in wrapped_answer[1:]:
        print(f"                 {line}")
    print(f"Sources used:    {len(result['documents'][0])}")


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True):
        streamlit_app()
    else:
        cli_demo()
