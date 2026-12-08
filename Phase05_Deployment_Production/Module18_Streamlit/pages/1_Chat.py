import streamlit as st
from components.chat import init_session, render_messages

st.title("Chat")
init_session()
render_messages(st.session_state.messages)
st.info("Connect this page to the cached client in utils/clients.py.")
