"""
Performant intent router: O(1) exact match + fast semantic fallback.
No LLM calls. Precomputed index. Sub-millisecond typical latency.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .toolbox import Toolbox


def _tokenize(text: str) -> frozenset:
    """Extract word tokens. Fast, no external deps."""
    return frozenset(re.findall(r"\w+", text.lower()))


def _jaccard(a: frozenset, b: frozenset) -> float:
    """Jaccard similarity. 0-1."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _cosine_overlap(a: frozenset, b: frozenset) -> float:
    """Token overlap as proxy for cosine. Fast."""
    if not a or not b:
        return 0.0
    return len(a & b) / (len(a) ** 0.5 * len(b) ** 0.5)


@dataclass
class RouterIndex:
    """Precomputed index for fast tool lookup."""

    exact_map: Dict[str, str] = field(default_factory=dict)
    tool_tokens: List[Tuple[str, frozenset]] = field(default_factory=list)
    intent_aliases: List[Tuple[str, str]] = field(default_factory=list)  # (intent_phrase, tool_name)

    def build(self, toolbox: Toolbox, intent_aliases: Optional[Dict[str, str]] = None) -> None:
        """Build index from toolbox. Call once after tools are registered."""
        self.exact_map.clear()
        self.tool_tokens.clear()
        self.intent_aliases.clear()

        if intent_aliases:
            for intent, tool in intent_aliases.items():
                if toolbox.get_tool(tool):
                    self.exact_map[intent.strip().lower()] = tool
                    self.intent_aliases.append((intent, tool))

        for name in toolbox.list_tools():
            t = toolbox.get_tool(name)
            if not t:
                continue
            # Index: tool name + description for semantic match
            text = f"{name} {t.description}".strip()
            tokens = _tokenize(text)
            if tokens:
                self.tool_tokens.append((name, tokens))
                # Also add exact match for tool name
                if name not in self.exact_map.values():
                    self.exact_map[name.lower()] = name

    def get(self, intent: str) -> Optional[Tuple[str, float]]:
        """
        Return (tool_name, confidence) or None. Confidence 1.0 = exact, <1.0 = semantic.
        """
        intent_lower = intent.strip().lower()
        if not intent_lower:
            return None

        # Tier 1: Exact match (O(1))
        if intent_lower in self.exact_map:
            return (self.exact_map[intent_lower], 1.0)

        # Tier 2: Token overlap on aliases
        intent_tokens = _tokenize(intent)
        if intent_tokens:
            best_score = 0.0
            best_tool: Optional[str] = None
            for alias, tool in self.intent_aliases:
                alias_tokens = _tokenize(alias)
                score = _jaccard(intent_tokens, alias_tokens)
                if score > best_score and score >= 0.3:
                    best_score = score
                    best_tool = tool
            if best_tool:
                return (best_tool, best_score)

        # Tier 3: Semantic match on tool names + descriptions
        best_score = 0.0
        best_tool: Optional[str] = None
        for tool_name, tool_tokens in self.tool_tokens:
            score = _jaccard(intent_tokens, tool_tokens)
            if score > best_score:
                best_score = score
                best_tool = tool_name
        if best_tool and best_score >= 0.08:
            return (best_tool, best_score)

        return None


class IntentRouter:
    """
    High-performance tool selection. No LLM. Precomputed. Sub-ms typical.
    """

    def __init__(
        self,
        toolbox: Toolbox,
        intent_aliases: Optional[Dict[str, str]] = None,
        min_confidence: float = 0.08,
        strict: bool = False,
    ):
        self.toolbox = toolbox
        self.min_confidence = min_confidence
        self.strict = strict
        self._index = RouterIndex()
        self._index.build(toolbox, intent_aliases)

    def route(self, intent: str) -> str:
        """
        Map natural language intent to tool name. Fast.
        Raises ValueError if strict and no match above min_confidence.
        """
        result = self._index.get(intent)
        if result:
            tool_name, confidence = result
            if confidence >= self.min_confidence and self.toolbox.get_tool(tool_name):
                return tool_name
        if self.strict:
            raise ValueError(
                f"No tool matched intent '{intent}' (min_confidence={self.min_confidence}). "
                f"Register intent aliases or add a more descriptive tool."
            )
        tools = self.toolbox.list_tools()
        return tools[0] if tools else ""

    def rebuild_index(self, intent_aliases: Optional[Dict[str, str]] = None) -> None:
        """Rebuild index after adding tools."""
        self._index.build(self.toolbox, intent_aliases)
