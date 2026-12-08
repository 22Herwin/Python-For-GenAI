"""Module 18.3 - Compact RAG chat app with text/Markdown upload."""

import hashlib
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="RAG Chat", layout="wide")
st.title("Chat with Your Documents")

@st.cache_resource
def resources():
    import chromadb
    import anthropic
    from openai import OpenAI
    collection = chromadb.Client().get_or_create_collection("uploaded_docs", metadata={"hnsw:space": "cosine"})
    return collection, OpenAI(api_key=os.environ["OPENAI_API_KEY"]), anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

collection, openai_client, anthropic_client = resources()

def chunks(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    return [text[start:start + size] for start in range(0, len(text), size - overlap)]

def embed(texts: list[str]) -> list[list[float]]:
    response = openai_client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

with st.sidebar:
    uploads = st.file_uploader("TXT or MD", type=["txt", "md"], accept_multiple_files=True)
    for upload in uploads or []:
        text = upload.read().decode("utf-8", errors="ignore")
        parts = chunks(text)
        prefix = hashlib.md5(upload.name.encode()).hexdigest()[:8]
        existing = set(collection.get(ids=[f"{prefix}_{i}" for i in range(len(parts))], include=[])["ids"])
        fresh = [(f"{prefix}_{i}", value) for i, value in enumerate(parts) if f"{prefix}_{i}" not in existing]
        if fresh:
            collection.add(ids=[x[0] for x in fresh], documents=[x[1] for x in fresh], embeddings=embed([x[1] for x in fresh]), metadatas=[{"filename": upload.name}] * len(fresh))
            st.success(f"Indexed {len(fresh)} chunks from {upload.name}")

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]): st.markdown(message["content"])

if question := st.chat_input("Ask about the indexed documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    result = collection.query(query_embeddings=[embed([question])[0]], n_results=min(4, collection.count()), include=["documents"]) if collection.count() else {"documents": [[]]}
    context = "\n\n---\n\n".join(result["documents"][0]) or "No documents indexed."
    with st.chat_message("assistant"):
        with anthropic_client.messages.stream(model="claude-sonnet-4-5", max_tokens=1024, system=f"Answer only from this context:\n{context}", messages=st.session_state.messages) as stream:
            answer = st.write_stream(stream.text_stream)
    st.session_state.messages.append({"role": "assistant", "content": answer})
