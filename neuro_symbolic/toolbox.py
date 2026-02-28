"""
Toolbox: Symbolic tool registry and deterministic execution.
Determinism: Execution is always Python code + Pydantic validation. No compromise.
"""

import inspect
from typing import Any, Callable, Dict, Optional, get_type_hints

from pydantic import BaseModel


def tool(
    schema: type[BaseModel],
    *,
    name: Optional[str] = None,
    description: str = "",
    toolbox: Optional["Toolbox"] = None,
):
    """
    Decorator to register a function as a tool. Schema is the single source of truth.

    :param schema: Pydantic model for input validation. Must match function parameters.
    :param name: Tool name (default: function name)
    :param description: For documentation/routing
    :param toolbox: If provided, registers immediately. Otherwise use register_later().

    Determinism: The decorated function runs only after Pydantic validation. No ML in execution.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or fn.__name__
        # Validate schema fields match function signature at decoration time
        sig = inspect.signature(fn)
        fn_params = set(sig.parameters.keys())
        schema_fields = set(schema.model_fields.keys())
        missing_in_fn = schema_fields - fn_params
        if missing_in_fn:
            raise TypeError(
                f"Tool {tool_name}: schema has fields {missing_in_fn} not in function signature"
            )

        if toolbox is not None:
            toolbox.register(tool_name, fn, schema, description)
        else:
            # Store for later registration
            fn._tool_def = (tool_name, fn, schema, description or (fn.__doc__ or "").strip())
        return fn

    return decorator


class ToolDefinition:
    """Registry entry for a single tool."""

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        schema: type[BaseModel],
        description: str = "",
    ):
        self.name = name
        self.fn = fn
        self.schema = schema
        self.description = description


class Toolbox:
    """Registry and executor for symbolic tools."""

    def __init__(self):
        self._tools: Dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        fn: Callable[..., Any],
        schema: type[BaseModel],
        description: str = "",
    ) -> None:
        self._tools[name] = ToolDefinition(name=name, fn=fn, schema=schema, description=description)

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def register_from(self, fn: Callable[..., Any], *, name: Optional[str] = None) -> None:
        """Register a function decorated with @tool that was not given a toolbox."""
        if not hasattr(fn, "_tool_def"):
            raise ValueError(f"Function {fn.__name__} has no _tool_def; use @tool(schema) decorator")
        tool_name, tool_fn, schema, desc = fn._tool_def
        self.register(name or tool_name, tool_fn, schema, desc)

    def to_openai_schema(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Export tool as OpenAI function-calling schema. Read-only; no determinism impact."""
        t = self.get_tool(tool_name)
        if not t:
            return None
        js = t.schema.model_json_schema()
        return {
            "type": "function",
            "name": tool_name,
            "description": t.description or js.get("description", ""),
            "parameters": {
                "type": "object",
                "properties": js.get("properties", {}),
                "required": js.get("required", []),
            },
        }

    async def execute_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Execute a tool with validated arguments.
        Returns dict with 'status' (HTTP-like) and 'data' keys for ReAct evaluation.
        """
        tool = self.get_tool(tool_name)
        if not tool:
            return {"status": 404, "data": f"Unknown tool: {tool_name}"}

        try:
            # Validate via Pydantic (the Bouncer)
            validated = tool.schema(**arguments)
            result = tool.fn(**validated.model_dump())
            return {"status": 200, "data": result}
        except Exception as e:
            # Pydantic ValidationError, InsufficientSourcesError, etc. → 422 (triggers ReAct)
            return {"status": 422, "data": str(e)}
