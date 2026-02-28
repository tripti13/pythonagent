"""
Hybrid intent router: semantic first, LLM fallback when confidence below threshold.
Uses SemanticIntentRouter.route_with_confidence; falls back to LLMIntentRouter when needed.
"""

from typing import Optional, Tuple

# Default: fall back to LLM when semantic confidence < 0.80
DEFAULT_CONFIDENCE_THRESHOLD = 0.80


class HybridIntentRouter:
    """
    Semantic-first routing with LLM fallback for low-confidence intents.
    Exposes last_route_info for observability (tool, confidence, used_llm).
    """

    def __init__(
        self,
        semantic_router,  # SemanticIntentRouter
        llm_router,       # LLMIntentRouter
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        self.semantic_router = semantic_router
        self.llm_router = llm_router
        self.confidence_threshold = confidence_threshold
        self._last_tool: Optional[str] = None
        self._last_confidence: Optional[float] = None
        self._last_used_llm: bool = False

    def route(self, intent: str) -> str:
        """Sync route. Uses semantic first; LLM fallback if confidence low."""
        result = self.semantic_router.route_with_confidence(intent)
        if result:
            tool_name, confidence = result
            if confidence >= self.confidence_threshold:
                self._last_tool = tool_name
                self._last_confidence = float(confidence)
                self._last_used_llm = False
                return tool_name
        # Fallback to LLM (sync via run)
        import asyncio
        tool_name = asyncio.run(self.llm_router.route_async(intent))
        self._last_tool = tool_name
        self._last_confidence = None
        self._last_used_llm = True
        return tool_name

    async def route_async(self, intent: str) -> str:
        """Async route. Semantic first; LLM fallback when confidence < threshold."""
        result = self.semantic_router.route_with_confidence(intent)
        if result:
            tool_name, confidence = result
            if confidence >= self.confidence_threshold:
                self._last_tool = tool_name
                self._last_confidence = float(confidence)
                self._last_used_llm = False
                return tool_name
        tool_name = await self.llm_router.route_async(intent)
        self._last_tool = tool_name
        self._last_confidence = None
        self._last_used_llm = True
        return tool_name

    def last_route_info(self) -> Optional[Tuple[str, Optional[float], bool]]:
        """Return (tool_name, confidence, used_llm) from last route call."""
        if self._last_tool is None:
            return None
        return (self._last_tool, self._last_confidence, self._last_used_llm)

    @property
    def using_semantic(self) -> bool:
        return self.semantic_router.using_semantic
