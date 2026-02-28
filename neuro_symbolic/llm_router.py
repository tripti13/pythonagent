"""
LLM-based intent router: uses Ollama for tool selection.
Temperature=0 for deterministic routing.
"""

import re
from typing import Dict, List, Optional

from .toolbox import Toolbox


async def _ollama_route(
    intent: str,
    tools: List[tuple],
    *,
    model: str = "rnj-1",
    host: str = "http://localhost:11434",
    temperature: float = 0.0,
) -> str:
    """Call Ollama to select tool. Returns tool name."""
    tool_list = "\n".join(f"- {name}: {desc or '(no description)'}" for name, desc in tools)
    prompt = f"""Select the single best tool for this user intent. Reply with ONLY the tool name, nothing else.

User intent: "{intent}"

Available tools:
{tool_list}

Tool name:"""

    from ollama import AsyncClient

    client = AsyncClient(host=host)
    response = await client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": temperature},
    )
    content = (response.get("message", {}).get("content") or "").strip()
    # Extract tool name: take first word/token that matches a tool
    content_lower = content.lower()
    # Try to find tool name in response (may be wrapped in markdown, etc.)
    for name, _ in tools:
        if name.lower() in content_lower or content_lower.startswith(name.lower()):
            return name
    # Fallback: first line, strip punctuation
    match = re.search(r"[\w_]+", content)
    if match:
        candidate = match.group(0).lower()
        for name, _ in tools:
            if name.lower() == candidate:
                return name
    return tools[0][0] if tools else ""


class LLMIntentRouter:
    """
    Intent router that uses Ollama for tool selection.
    Temperature=0 for deterministic routing.
    """

    def __init__(
        self,
        toolbox: Toolbox,
        intent_aliases: Optional[Dict[str, str]] = None,
        *,
        model: str = "rnj-1",
        host: str = "http://localhost:11434",
        temperature: float = 0.0,
        strict: bool = False,
    ):
        self.toolbox = toolbox
        self.model = model
        self.host = host
        self.temperature = temperature
        self.strict = strict
        self._tools: List[tuple] = []
        self._build_tools()
        self._aliases = {k.strip().lower(): v for k, v in (intent_aliases or {}).items()}

    def _build_tools(self) -> None:
        self._tools = []
        for name in self.toolbox.list_tools():
            t = self.toolbox.get_tool(name)
            if t:
                self._tools.append((name, t.description or ""))

    def route(self, intent: str) -> str:
        """Sync wrapper - runs async route. For use when wrapper expects sync route."""
        import asyncio

        return asyncio.run(self.route_async(intent))

    async def route_async(self, intent: str) -> str:
        """Map intent to tool via Ollama (temperature=0)."""
        intent_stripped = (intent or "").strip().lower()
        if not intent_stripped:
            tools = self.toolbox.list_tools()
            return tools[0] if tools else ""

        # Quick exact alias check (no LLM call)
        if intent_stripped in self._aliases:
            tool = self._aliases[intent_stripped]
            if self.toolbox.get_tool(tool):
                return tool

        if not self._tools:
            return ""

        return await _ollama_route(
            intent,
            self._tools,
            model=self.model,
            host=self.host,
            temperature=self.temperature,
        )

    def rebuild_index(self, intent_aliases: Optional[Dict[str, str]] = None) -> None:
        """Refresh tool list and aliases."""
        self._build_tools()
        if intent_aliases:
            self._aliases.update(intent_aliases)


# Sync adapter for wrapper (wrapper calls route() synchronously)
class LLMIntentRouterSync:
    """Wraps async LLM router for sync use. Requires running in async context."""

    def __init__(self, router: LLMIntentRouter):
        self._router = router

    def route(self, intent: str) -> str:
        import asyncio

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        return loop.run_until_complete(self._router.route_async(intent))
