"""
Session memory: multi-turn context for intelligent, evolving behavior.
Deterministic: append-only store. No ML. Exactly what happened.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Message:
    """Single message in conversation history."""

    role: str  # "user" | "assistant" | "tool"
    content: str | Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallRecord:
    """Record of a tool invocation for context."""

    tool_name: str
    intent: str
    args: Dict[str, Any]
    result: Dict[str, Any]
    attempt: int


class SessionMemory:
    """
    In-memory conversation and tool-call history.
    Enables multi-turn intelligence: next steps see prior context.
    Deterministic: stores exactly what occurred. No inference in storage.
    """

    def __init__(self, session_id: str = "default", max_messages: int = 100):
        self.session_id = session_id
        self.max_messages = max_messages
        self._messages: List[Message] = []
        self._tool_calls: List[ToolCallRecord] = []

    def add_message(self, role: str, content: str | Dict[str, Any], **metadata: Any) -> None:
        self._messages.append(Message(role=role, content=content, metadata=dict(metadata)))
        if len(self._messages) > self.max_messages:
            self._messages = self._messages[-self.max_messages :]

    def add_tool_call(self, tool_name: str, intent: str, args: Dict, result: Dict, attempt: int = 1) -> None:
        self._tool_calls.append(
            ToolCallRecord(tool_name=tool_name, intent=intent, args=args, result=result, attempt=attempt)
        )
        if len(self._tool_calls) > 50:
            self._tool_calls = self._tool_calls[-50 :]

    def get_messages(self) -> List[Message]:
        return list(self._messages)

    def get_tool_history(self) -> List[ToolCallRecord]:
        return list(self._tool_calls)

    def get_recent_context(self, last_n: int = 5) -> str:
        """Produce a text summary of recent context for LLM prompts."""
        if not self._tool_calls:
            return ""
        lines = []
        for r in self._tool_calls[-last_n:]:
            status = "OK" if r.result.get("status") == 200 else "FAILED"
            lines.append(f"- {r.tool_name}({r.intent}): {status}")
        return "Recent tool history:\n" + "\n".join(lines) if lines else ""

    def clear(self) -> None:
        self._messages.clear()
        self._tool_calls.clear()
