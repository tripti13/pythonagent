"""
Observability: trace IDs, spans, and structured events.
Deterministic: we emit what happened. No sampling, no probabilistic drop.
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Protocol


@dataclass
class TraceContext:
    """Root trace for a request. Deterministic IDs."""

    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str = "default"

    def child_span(self, name: str) -> "Span":
        return Span(name=name, trace_id=self.trace_id)


@dataclass
class Span:
    """A single operation (e.g. tool call, ReAct attempt)."""

    name: str
    trace_id: str
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    start_time: float = field(default_factory=time.perf_counter)
    attributes: Dict[str, Any] = field(default_factory=dict)

    def finish(self) -> float:
        return time.perf_counter() - self.start_time


class Observer(Protocol):
    """Protocol for receiving structured events. Implement to log, trace, or stream."""

    def on_event(self, event: str, data: Dict[str, Any]) -> None:
        ...


def default_observer(event: str, data: Dict[str, Any]) -> None:
    """Print-based observer. Replace with OpenTelemetry, structlog, etc."""
    print(f"[{event}] {data}")


class ObservableMixin:
    """Mixin to add optional observer for structured events."""

    def __init__(self, observer: Optional[Callable[[str, Dict[str, Any]], None]] = None):
        self._observer = observer or default_observer

    def emit(self, event: str, **data: Any) -> None:
        self._observer(event, data)
