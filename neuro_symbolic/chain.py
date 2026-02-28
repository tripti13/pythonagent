"""
Tool chaining: sequential execution of multiple tools.
Deterministic: each step is validated and executed by our toolbox. No LLM-generated code.
"""

from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from .toolbox import Toolbox
from .memory import SessionMemory
from .observability import TraceContext


@dataclass
class ChainStep:
    """A single step in a chain: tool name + arguments."""

    tool_name: str
    arguments: Dict[str, Any]


async def execute_chain(
    toolbox: Toolbox,
    steps: List[ChainStep],
    *,
    memory: Optional[SessionMemory] = None,
    observer: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Execute tools in sequence. Output of step N can inform step N+1 (caller wires this).
    Deterministic: each step runs through Pydantic + Python. No ML in execution.
    """
    trace = TraceContext()
    results: List[Dict[str, Any]] = []

    def emit(event: str, **data: Any) -> None:
        if observer:
            observer(event, data)

    for i, step in enumerate(steps):
        span = trace.child_span(f"chain_step_{i}_{step.tool_name}")
        emit("chain_step_start", step=i, tool=step.tool_name, trace_id=trace.trace_id)

        result = await toolbox.execute_tool(step.tool_name, step.arguments)

        duration = span.finish()
        emit("chain_step_end", step=i, tool=step.tool_name, status=result.get("status"), duration_ms=duration * 1000)

        if memory:
            memory.add_tool_call(step.tool_name, "chain", step.arguments, result, attempt=i + 1)

        results.append(result)

        # Short-circuit on failure
        if result.get("status", 200) >= 400:
            emit("chain_aborted", step=i, error=result.get("data"))
            break

    return results


async def execute_chain_stream(
    toolbox: Toolbox,
    steps: List[ChainStep],
    *,
    memory: Optional[SessionMemory] = None,
) -> AsyncIterator[Dict[str, Any]]:
    """
    Execute chain and stream each step result as it completes.
    Enables responsive UIs: show progress before final answer.
    """
    for i, step in enumerate(steps):
        result = await toolbox.execute_tool(step.tool_name, step.arguments)
        if memory:
            memory.add_tool_call(step.tool_name, "chain", step.arguments, result, attempt=i + 1)
        yield {"step": i, "tool": step.tool_name, "result": result}
        if result.get("status", 200) >= 400:
            break
