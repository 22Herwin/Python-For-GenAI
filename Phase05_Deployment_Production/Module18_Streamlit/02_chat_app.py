"""Module 18.2 - Minimal streaming Anthropic chat. Run: streamlit run 02_chat_app.py"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="AI Chat", layout="centered")
st.title("AI Chat")

@st.cache_resource
def get_client():
    import anthropic
    return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    model = st.selectbox("Model", ["claude-sonnet-4-5", "claude-haiku-4-5"])
    system = st.text_area("System prompt", "You are a helpful, concise assistant.")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with get_client().messages.stream(model=model, max_tokens=1024, system=system, messages=st.session_state.messages) as stream:
            answer = st.write_stream(stream.text_stream)
    st.session_state.messages.append({"role": "assistant", "content": answer})
