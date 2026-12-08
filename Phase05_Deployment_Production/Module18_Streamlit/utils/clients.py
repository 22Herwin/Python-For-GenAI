import streamlit as st
import os

@st.cache_resource
def get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=os.getenv("AMANAI_API_KEY", st.secrets.get("AMANAI_API_KEY", "")), base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"))

@st.cache_resource
def get_anthropic_client():
    import anthropic
    return anthropic.Anthropic(api_key=st.secrets["ANTHROPIC_API_KEY"])
