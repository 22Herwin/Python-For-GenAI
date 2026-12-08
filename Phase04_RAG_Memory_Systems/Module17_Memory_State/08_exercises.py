"""Module 17 exercises - hybrid memory and multi-user routing."""

import json
from pathlib import Path


class HybridMemory:
    def __init__(self, window, vector):
        self.window, self.vector = window, vector

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)
        self.vector.add_turn(role, content)

    def context(self, query: str, k: int = 3) -> list[dict]:
        recent = self.window.get_messages()
        seen = {(item["role"], item["content"]) for item in recent}
        recalled = [{"role": item["role"], "content": item["content"]} for item in self.vector.recall(query, k=k) if (item["role"], item["content"]) not in seen]
        return recalled + recent


class MemoryManager:
    def __init__(self, session_factory, max_history: int = 100):
        self.session_factory, self.max_history, self.sessions = session_factory, max_history, {}

    def get(self, user_id: str):
        if user_id not in self.sessions:
            self.sessions[user_id] = self.session_factory(user_id)
        return self.sessions[user_id]

    def export_session(self, user_id: str, output: str | None = None) -> dict:
        data = self.get(user_id).export()
        if output:
            Path(output).write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
