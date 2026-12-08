"""Module 20 exercises - hallucination sampling and cost attribution."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import random

@dataclass
class CostEvent:
    session_id: str
    model: str
    input_tokens: int
    output_tokens: int
    input_rate: float
    output_rate: float
    day: str = str(date.today())

    @property
    def cost(self) -> float:
        return self.input_tokens / 1_000_000 * self.input_rate + self.output_tokens / 1_000_000 * self.output_rate

class CostAttribution:
    def __init__(self): self.events: list[CostEvent] = []
    def record(self, event: CostEvent) -> None: self.events.append(event)
    def by_session(self, session_id: str) -> float: return round(sum(e.cost for e in self.events if e.session_id == session_id), 6)
    def daily(self) -> dict[str, float]:
        totals = defaultdict(float)
        for event in self.events: totals[event.day] += event.cost
        return {day: round(cost, 6) for day, cost in totals.items()}

def should_sample(rate: float = .1, rng: random.Random | None = None) -> bool:
    return (rng or random).random() < rate
