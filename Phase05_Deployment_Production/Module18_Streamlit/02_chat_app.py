"""Module 18.2 - Streaming Amanai chat. Web: streamlit run 02_chat_app.py"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def get_client():
    from openai import OpenAI

    return OpenAI(
        api_key=os.environ["AMANAI_API_KEY"],
        base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"),
    )


def stream_answer(prompt: str, system: str, model: str):
    stream = get_client().chat.completions.create(
        model=model,
        stream=True,
        max_tokens=200,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    for event in stream:
        token = event.choices[0].delta.content
        if token:
            yield token


def streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="AI Chat", layout="centered")
    st.title("AI Chat")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    with st.sidebar:
        model = st.selectbox("Model", [os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5"), os.getenv("AMANAI_GPT_MODEL", "amanai/gpt-5.6-sol")])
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
            answer = st.write_stream(stream_answer(prompt, system, model))
        st.session_state.messages.append({"role": "assistant", "content": answer})


def cli_demo() -> None:
    model = os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5")
    prompt = "Explain token streaming in one short sentence."
    print("=== Streaming Amanai Chat Demo ===")
    print(f"Model:  {model}")
    print(f"Prompt: {prompt}")
    print("Answer: ", end="", flush=True)
    answer = ""
    for token in stream_answer(prompt, "Be concise.", model):
        answer += token
        print(token.replace("’", "'").replace("‘", "'").replace("—", "-"), end="", flush=True)
    print(f"\nStream completed: {bool(answer.strip())}")


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True):
        streamlit_app()
    else:
        cli_demo()
