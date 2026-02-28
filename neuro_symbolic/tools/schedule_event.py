"""
Schedule event tool: enforces ISO8601 date format. Persists to JSON file.
"""

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from pydantic import BaseModel, field_validator

INTENT_KEYWORDS = ["schedule meeting", "schedule event", "book meeting"]

# Persistence path: env var or default under project
_EVENTS_PATH = Path(
    os.environ.get("NEURO_SYMBOLIC_EVENTS_PATH", ".neuro_symbolic_cache/events.json")
)


def _load_events() -> list:
    """Load persisted events. Returns empty list if file missing or invalid."""
    if not _EVENTS_PATH.exists():
        return []
    try:
        data = json.loads(_EVENTS_PATH.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_events(events: list) -> None:
    """Persist events to JSON file."""
    _EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _EVENTS_PATH.write_text(json.dumps(events, indent=2))


class ScheduleEventSchema(BaseModel):
    """Pydantic schema: enforces ISO8601 date format."""

    title: str
    date: str

    @field_validator("date")
    @classmethod
    def date_must_be_iso8601(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
            return v
        except ValueError:
            raise ValueError("Date must be ISO8601 format (e.g., 2025-02-14T10:00:00)")


def schedule_event(title: str, date: str) -> Dict[str, Any]:
    """Schedule an event. Persists to file; returns confirmation with id."""
    event = {
        "id": str(uuid.uuid4())[:8],
        "scheduled": True,
        "title": title,
        "date": date,
    }
    events = _load_events()
    events.append(event)
    _save_events(events)
    return event


def register(box: "Toolbox") -> None:
    """Dynamic registration: add this tool to the toolbox."""
    box.register(
        "schedule_event",
        schedule_event,
        ScheduleEventSchema,
        description="Schedule an event with ISO8601 date",
    )
