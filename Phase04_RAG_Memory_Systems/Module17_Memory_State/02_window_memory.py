"""Module 17.2 - Rolling turn-pair memory."""

from dataclasses import dataclass, field
import time


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant")
        self.messages.append(Message(role, content))
        self.messages = self.messages[-self.max_turns * 2:]

    def get_messages(self, system_prompt: str | None = None) -> list[dict]:
        result = [{"role": "system", "content": system_prompt}] if system_prompt else []
        return result + [{"role": item.role, "content": item.content} for item in self.messages]

    def token_estimate(self, chars_per_token: float = 4.0) -> int:
        return int(sum(len(item.content) for item in self.messages) / chars_per_token)

    def clear(self) -> None:
        self.messages.clear()

    def __len__(self) -> int:
        return len(self.messages)
