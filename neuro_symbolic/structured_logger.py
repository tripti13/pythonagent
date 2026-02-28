"""
Structured JSON logging for observability.
Emit events as JSON lines (one JSON object per line) for log aggregators.
"""

import json
import os
import time
from typing import Any, Callable, Dict, Optional


def _json_serializer(obj: Any) -> Any:
    """JSON-serialize objects that aren't natively supported."""
    if hasattr(obj, "__dict__"):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def make_structured_observer(
    *,
    sink: Optional[Callable[[str], None]] = None,
    include_timestamp: bool = True,
    include_event: bool = True,
) -> Callable[[str, Dict[str, Any]], None]:
    """
    Create an observer that emits JSON lines.
    Use as: observer = make_structured_observer(); wrapper.execute_with_react(..., observer=observer)

    :param sink: Callable that receives the JSON line. Default: print to stdout.
    :param include_timestamp: Add ts_ms to each event.
    :param include_event: Add event name to each record.
    """
    def log_line(line: str) -> None:
        if sink:
            sink(line)
        else:
            print(line, flush=True)

    def observer(event: str, data: Dict[str, Any]) -> None:
        record = dict(data)
        if include_event:
            record["event"] = event
        if include_timestamp:
            record["ts_ms"] = int(time.time() * 1000)
        # Flatten nested dicts for log aggregators; keep key structure
        out = json.dumps(record, default=_json_serializer)
        log_line(out)

    return observer


def structured_logger_to_file(path: str) -> Callable[[str, Dict[str, Any]], None]:
    """Observer that appends JSON lines to a file. For production logging."""
    def sink(line: str) -> None:
        with open(path, "a") as f:
            f.write(line + "\n")

    return make_structured_observer(sink=sink)


# Env var to enable file logging
def get_default_observer() -> Callable[[str, Dict[str, Any]], None]:
    """Return observer: file if NEURO_SYMBOLIC_LOG_PATH set, else stdout."""
    path = os.environ.get("NEURO_SYMBOLIC_LOG_PATH")
    if path:
        return structured_logger_to_file(path)
    return make_structured_observer()
