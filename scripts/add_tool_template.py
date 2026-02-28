#!/usr/bin/env python3
"""
Template for adding a new tool with high success rate.
Copy, fill in, validate, then register in tool_registry.
"""

from typing import Any, Dict

from pydantic import BaseModel, Field

from neuro_symbolic import Toolbox, register_tool_safe, validate_tool


# 1. Define Pydantic schema (single source of truth)
class MyToolSchema(BaseModel):
    """Args for my_tool. Field descriptions help routing."""

    query: str = Field(description="Search or filter query")
    limit: int = Field(default=10, ge=1, le=100, description="Max results")


# 2. Implement function (signature must match schema)
def my_tool(query: str, limit: int = 10) -> Dict[str, Any]:
    """Do something useful. Docstring + description = better routing."""
    return {"results": [], "query": query, "limit": limit}


# 3. Validate before registering
if __name__ == "__main__":
    result = validate_tool(
        "my_tool",
        my_tool,
        MyToolSchema,
        description="Search or filter something by query",
        smoke_args={"query": "test", "limit": 5},
    )
    print(f"Validation: {'PASS' if result.success else 'FAIL'}")
    for e in result.errors:
        print(f"  ERROR: {e}")
    for w in result.warnings:
        print(f"  WARN: {w}")

    if result.success:
        toolbox = Toolbox()
        r2 = register_tool_safe(
            toolbox,
            "my_tool",
            my_tool,
            MyToolSchema,
            description="Search or filter something by query",
            smoke_args={"query": "test", "limit": 5},
        )
        print(f"Registered: {r2.success}")
        print(f"Toolbox tools: {toolbox.list_tools()}")
