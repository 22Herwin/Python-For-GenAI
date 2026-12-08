import streamlit as st

@st.cache_resource
def get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

@st.cache_resource
def get_anthropic_client():
    import anthropic
    return anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
