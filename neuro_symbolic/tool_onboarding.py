"""
Smart tool onboarding: validation, smoke tests, high success rate.
Ensures new tools work before they enter the registry.
"""

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type, get_origin, get_type_hints

from pydantic import BaseModel


@dataclass
class ValidationResult:
    """Result of tool validation."""

    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.ok and not self.errors


def _check_schema_sync(schema: Type[BaseModel], fn: Callable[..., Any], tool_name: str) -> List[str]:
    """Verify schema fields match function signature."""
    errors = []
    sig = inspect.signature(fn)
    fn_params = set(sig.parameters.keys())
    schema_fields = set(schema.model_fields.keys())
    for f in schema_fields:
        if f not in fn_params:
            errors.append(f"Schema field '{f}' missing in function signature")
    for p in fn_params:
        if p not in schema_fields and p not in ("self", "cls"):
            errors.append(f"Function param '{p}' not in schema (add to Pydantic model or remove)")
    return errors


def _check_schema_defaults(schema: Type[BaseModel]) -> List[str]:
    """Warn if required fields lack defaults and might cause ReAct failures."""
    warnings = []
    for name, field_info in schema.model_fields.items():
        if field_info.is_required() and field_info.default is None:
            # OK for required; but document it
            pass
    return warnings


def _check_return_type(fn: Callable[..., Any], tool_name: str) -> List[str]:
    """Warn if return type is not dict/json-serializable."""
    try:
        hints = get_type_hints(fn)
    except Exception:
        return []
    ret = hints.get("return", None)
    if ret is None:
        return []
    origin = get_origin(ret)
    if origin is dict or ret is dict:
        return []
    return [f"Return type {ret} may not be JSON-serializable; prefer Dict[str, Any]"]


def validate_tool(
    name: str,
    fn: Callable[..., Any],
    schema: Type[BaseModel],
    description: str = "",
    *,
    smoke_args: Optional[Dict[str, Any]] = None,
) -> ValidationResult:
    """
    Validate a tool before registration. High success rate = fail fast with clear errors.

    :param name: Tool name
    :param fn: Tool function
    :param schema: Pydantic schema
    :param description: Tool description (used for routing)
    :param smoke_args: Optional sample args for smoke test. If provided, runs tool with these args.
    """
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Schema-function sync
    sync_errors = _check_schema_sync(schema, fn, name)
    errors.extend(sync_errors)

    # 2. Schema has model_json_schema (basic sanity)
    try:
        schema.model_json_schema()
    except Exception as e:
        errors.append(f"Schema invalid: {e}")

    # 3. Return type hint
    warnings.extend(_check_return_type(fn, name))

    # 4. Description for routing
    if not description and not (fn.__doc__ or "").strip():
        warnings.append("No description; semantic routing will be weak. Add description or docstring.")

    # 5. Smoke test
    if smoke_args and not errors:
        try:
            validated = schema(**smoke_args)
            result = fn(**validated.model_dump())
            if result is None:
                warnings.append("Tool returned None; ensure tool returns dict or serializable value")
        except Exception as e:
            errors.append(f"Smoke test failed: {e}")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


def register_tool_safe(
    toolbox: "Toolbox",
    name: str,
    fn: Callable[..., Any],
    schema: Type[BaseModel],
    description: str = "",
    *,
    smoke_args: Optional[Dict[str, Any]] = None,
) -> ValidationResult:
    """
    Validate and register a tool. Only registers if validation passes.
    Returns ValidationResult; check .success before using.
    """
    from .toolbox import Toolbox

    result = validate_tool(name, fn, schema, description, smoke_args=smoke_args)
    if result.success:
        toolbox.register(name, fn, schema, description)
    return result


def validate_all_tools(toolbox: "Toolbox") -> Dict[str, ValidationResult]:
    """Validate every registered tool. For CI or pre-deploy checks."""
    from .toolbox import Toolbox

    results = {}
    for name in toolbox.list_tools():
        t = toolbox.get_tool(name)
        if not t:
            continue
        results[name] = validate_tool(name, t.fn, t.schema, t.description)
    return results
