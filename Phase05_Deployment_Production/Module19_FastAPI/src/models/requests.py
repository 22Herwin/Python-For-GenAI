from typing import Literal
from pydantic import BaseModel, Field, field_validator

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10_000)

class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=100)
    model: str = "claude-sonnet-4-5"
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: str | None = Field(default=None, max_length=10_000)
    session_id: str | None = None

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        if value not in {"claude-sonnet-4-5", "claude-haiku-4-5"}:
            raise ValueError("Unsupported model")
        return value

class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)
    model: str = "text-embedding-3-small"
