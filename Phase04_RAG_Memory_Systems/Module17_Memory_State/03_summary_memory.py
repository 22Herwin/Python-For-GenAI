"""Module 17.3 - Recent window plus compressed older messages."""

from typing import Callable


class SummaryMemory:
    def __init__(self, summarizer: Callable[[str, str], str], max_recent_turns: int = 6):
        self.summarizer, self.max_recent = summarizer, max_recent_turns
        self.recent: list[dict] = []
        self.summary = ""

    def add(self, role: str, content: str) -> None:
        self.recent.append({"role": role, "content": content})
        if len(self.recent) > self.max_recent * 2:
            old, self.recent = self.recent[:self.max_recent], self.recent[self.max_recent:]
            formatted = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in old)
            self.summary = self.summarizer(self.summary, formatted)

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        system = system_prompt
        if self.summary:
            system += f"\n\nConversation summary:\n{self.summary}"
        return ([{"role": "system", "content": system.strip()}] if system.strip() else []) + list(self.recent)

    def stats(self) -> dict:
        return {"recent_messages": len(self.recent), "summary_chars": len(self.summary), "has_summary": bool(self.summary)}
