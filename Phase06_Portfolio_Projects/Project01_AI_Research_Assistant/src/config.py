"""Provider config: Amanai (OpenAI-compatible) first, original providers as fallback."""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parents[1] / ".env")


def use_amanai() -> bool:
    return bool(os.getenv("AMANAI_API_KEY"))


def openai_client() -> OpenAI:
    if use_amanai():
        return OpenAI(api_key=os.environ["AMANAI_API_KEY"], base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"))
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def embedding_model() -> str:
    return os.getenv("AMANAI_EMBEDDING_MODEL", "amanai/bge-m3") if use_amanai() else "text-embedding-3-small"


def chat_model() -> str:
    return os.getenv("AMANAI_CHAT_MODEL", "amanai/claude-sonnet-5.5") if use_amanai() else "claude-sonnet-4-5"
