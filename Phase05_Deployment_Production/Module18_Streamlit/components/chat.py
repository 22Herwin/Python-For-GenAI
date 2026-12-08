import streamlit as st

def init_session(key: str = "messages") -> None:
    if key not in st.session_state: st.session_state[key] = []

def render_messages(messages: list[dict]) -> None:
    for message in messages:
        with st.chat_message(message["role"]): st.markdown(message["content"])
