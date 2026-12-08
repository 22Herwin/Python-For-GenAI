"""Module 20.3 - In-process traces with parent-child spans."""

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

@dataclass
class Span:
    name: str
    trace_id: str
    parent_id: str | None = None
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    start: float = field(default_factory=time.perf_counter)
    end: float | None = None
    attributes: dict = field(default_factory=dict)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        return round(((self.end or time.perf_counter()) - self.start) * 1000, 2)

class Tracer:
    def __init__(self): self.spans = []

    @contextmanager
    def span(self, name: str, trace_id: str | None = None, parent_id: str | None = None, **attributes):
        span = Span(name, trace_id or str(uuid.uuid4())[:8], parent_id, attributes=attributes)
        try:
            yield span
        except Exception as exc:
            span.status, span.attributes["error"] = "error", str(exc)
            raise
        finally:
            span.end = time.perf_counter()
            self.spans.append(span)

    def get_trace(self, trace_id: str) -> list[Span]:
        return [span for span in self.spans if span.trace_id == trace_id]
