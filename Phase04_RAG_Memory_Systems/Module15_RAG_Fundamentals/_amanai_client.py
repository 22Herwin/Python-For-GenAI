"""Shared Amanai/OpenAI-compatible clients for the Module 15 demos."""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ROOT_ENV)


def get_client() -> OpenAI:
    """Build an Amanai client, falling back to direct OpenAI configuration."""
    amanai_key = os.getenv("AMANAI_API_KEY")
    if amanai_key:
        return OpenAI(
            api_key=amanai_key,
            base_url=os.getenv("AMANAI_BASE_URL", "https://api.amanai.sh/v1"),
        )
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        return OpenAI(api_key=openai_key)
    raise RuntimeError("Set AMANAI_API_KEY or OPENAI_API_KEY in the root .env file")


def embedding_model() -> str:
    return os.getenv("AMANAI_EMBEDDING_MODEL", "text-embedding-3-small")


def chat_model() -> str:
    return os.getenv("AMANAI_CHAT_MODEL", "gpt-4o-mini")


def rerank_model() -> str:
    return os.getenv("AMANAI_RERANK_MODEL", "amanai/voyage-rerank-3-lite")


def generate_answer(system: str, user: str) -> str:
    response = get_client().chat.completions.create(
        model=chat_model(),
        temperature=0,
        max_tokens=300,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return response.choices[0].message.content or ""
