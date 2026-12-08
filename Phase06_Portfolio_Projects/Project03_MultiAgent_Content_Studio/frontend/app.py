import json
import os
import requests
import streamlit as st

st.set_page_config(page_title="Content Studio", layout="wide")
st.title("Multi-Agent Content Studio")
backend = os.getenv("CONTENT_BACKEND_URL", "http://localhost:8000")
with st.sidebar:
    topic = st.text_input("Topic")
    keyword = st.text_input("Primary keyword")
    audience = st.selectbox("Audience", ["software developers", "data scientists", "business executives"])
    tone = st.selectbox("Tone", ["professional", "conversational", "technical", "educational"])
    words = st.slider("Target words", 400, 2000, 800, 100)
    generate = st.button("Generate Article", disabled=not(topic and keyword))
progress, article = st.columns([1, 2])
if generate:
    st.session_state.pop("article", None)
    try:
        response = requests.post(f"{backend}/jobs", json={"topic":topic,"primary_keyword":keyword,"audience":audience,"tone":tone,"target_words":words}, timeout=10); response.raise_for_status(); job_id=response.json()["job_id"]
        with requests.get(f"{backend}/jobs/{job_id}/stream", stream=True, timeout=600) as stream:
            for line in stream.iter_lines(decode_unicode=True):
                if line and line.startswith("data: "):
                    data=json.loads(line[6:])
                    if data["type"]=="progress": progress.info(data["message"])
                    elif data["type"]=="done": st.session_state.article = data["result"]; break
                    elif data["type"]=="error": article.error(data["message"]); break
    except requests.RequestException as exc: st.error(f"Backend error: {exc}")
if st.session_state.get("article"):
    article.markdown(st.session_state.article)
    article.download_button("Download Markdown", st.session_state.article, file_name="article.md", mime="text/markdown")
