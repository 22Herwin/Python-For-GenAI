import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError

load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def _secret(name: str, default: str = "") -> str:
    """Environment first; fall back to Streamlit secrets only when a secrets file exists."""
    value = os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name, default))
    except StreamlitSecretNotFoundError:
        return default


@st.cache_resource
def get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=_secret("AMANAI_API_KEY"), base_url=_secret("AMANAI_BASE_URL", "https://api.amanai.sh/v1"))

@st.cache_resource
def get_anthropic_client():
    import anthropic
    return anthropic.Anthropic(api_key=_secret("ANTHROPIC_API_KEY"))
