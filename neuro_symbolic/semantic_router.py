"""
Semantic intent router: embedding-based matching for stronger tool selection.
Uses FastEmbed when available; falls back to token-based (Jaccard) otherwise.

Deterministic: same intent → same embedding → same tool.
Install: pip install fastembed
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .toolbox import Toolbox

_EMBEDDING_MODEL = None


def _get_embedding_model():
    """Lazy-load FastEmbed. Returns None if not installed."""
    global _EMBEDDING_MODEL
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL
    try:
        from fastembed import TextEmbedding

        _EMBEDDING_MODEL = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        return _EMBEDDING_MODEL
    except ImportError:
        return None


def _embed(text: str, model) -> List[float]:
    """Embed single text. Returns list of floats."""
    if not text or not model:
        return []
    embeddings = list(model.embed([text.strip()]))
    return list(embeddings[0]) if embeddings else []


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two vectors. 0-1 range when vectors are non-negative."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    sim = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, (sim + 1) / 2))  # map [-1,1] to [0,1] for interpretability


@dataclass
class SemanticRouterIndex:
    """Index with embedding-based semantic matching."""

    exact_map: Dict[str, str] = field(default_factory=dict)
    tool_texts: List[Tuple[str, str]] = field(default_factory=list)  # (tool_name, text_for_embedding)
    tool_embeddings: List[Tuple[str, List[float]]] = field(default_factory=list)  # (tool_name, vector)
    intent_aliases: List[Tuple[str, str]] = field(default_factory=list)
    use_semantic: bool = False

    def build(
        self,
        toolbox: Toolbox,
        intent_aliases: Optional[Dict[str, str]] = None,
        use_semantic: bool = True,
    ) -> None:
        """Build index. When use_semantic=True, loads FastEmbed and embeds tool texts."""
        self.exact_map.clear()
        self.tool_texts.clear()
        self.tool_embeddings.clear()
        self.intent_aliases.clear()
        self.use_semantic = use_semantic

        # Build alias→tool and tool texts
        alias_to_tool: Dict[str, str] = {}
        tool_docs: Dict[str, List[str]] = {}

        if intent_aliases:
            for intent, tool in intent_aliases.items():
                if toolbox.get_tool(tool):
                    key = intent.strip().lower()
                    self.exact_map[key] = tool
                    self.intent_aliases.append((intent, tool))
                    alias_to_tool[key] = tool
                    if tool not in tool_docs:
                        tool_docs[tool] = []
                    tool_docs[tool].append(intent)

        for name in toolbox.list_tools():
            t = toolbox.get_tool(name)
            if not t:
                continue
            parts = [name, t.description or ""]
            if name in tool_docs:
                parts.extend(tool_docs[name])
            text = " ".join(p for p in parts if p).strip()
            self.tool_texts.append((name, text))
            if name not in self.exact_map.values():
                self.exact_map[name.lower()] = name

        # Embed if available
        if use_semantic:
            model = _get_embedding_model()
            if model:
                for tool_name, text in self.tool_texts:
                    if text:
                        vec = _embed(text, model)
                        if vec:
                            self.tool_embeddings.append((tool_name, vec))
            else:
                self.use_semantic = False

    def get(
        self,
        intent: str,
        *,
        min_semantic_confidence: float = 0.35,
    ) -> Optional[Tuple[str, float]]:
        """Return (tool_name, confidence). Uses embedding similarity when available."""
        intent_lower = intent.strip().lower()
        if not intent_lower:
            return None

        # Tier 1: Exact match
        if intent_lower in self.exact_map:
            return (self.exact_map[intent_lower], 1.0)

        # Tier 2: Semantic (embedding) match
        if self.use_semantic and self.tool_embeddings:
            model = _get_embedding_model()
            if model:
                qvec = _embed(intent, model)
                if qvec:
                    best_score = 0.0
                    best_tool: Optional[str] = None
                    for tool_name, tvec in self.tool_embeddings:
                        sim = _cosine_similarity(qvec, tvec)
                        if sim > best_score and sim >= min_semantic_confidence:
                            best_score = sim
                            best_tool = tool_name
                    if best_tool:
                        return (best_tool, best_score)

        # Tier 3: Token overlap fallback (no embeddings)
        import re

        def _tokenize(s: str):
            return frozenset(re.findall(r"\w+", s.lower()))

        def _jaccard(a, b):
            if not a or not b:
                return 0.0
            return len(a & b) / len(a | b)

        intent_tokens = _tokenize(intent)
        if intent_tokens:
            for alias, tool in self.intent_aliases:
                score = _jaccard(intent_tokens, _tokenize(alias))
                if score >= 0.3:
                    return (tool, score)
            for tool_name, text in self.tool_texts:
                score = _jaccard(intent_tokens, _tokenize(text))
                if score >= 0.08:
                    return (tool_name, score)

        return None


class SemanticIntentRouter:
    """
    Intent router with semantic matching. Guarantees stronger tool selection
    when FastEmbed is installed.
    """

    def __init__(
        self,
        toolbox: Toolbox,
        intent_aliases: Optional[Dict[str, str]] = None,
        min_confidence: float = 0.35,
        strict: bool = False,
        use_semantic: bool = True,
    ):
        self.toolbox = toolbox
        self.min_confidence = min_confidence
        self.strict = strict
        self._index = SemanticRouterIndex()
        self._index.build(toolbox, intent_aliases, use_semantic=use_semantic)

    def route_with_confidence(self, intent: str) -> Optional[Tuple[str, float]]:
        """Return (tool_name, confidence) or None. Use for hybrid fallback logic."""
        result = self._index.get(intent, min_semantic_confidence=self.min_confidence)
        if result:
            tool_name, confidence = result
            if confidence >= self.min_confidence and self.toolbox.get_tool(tool_name):
                return (tool_name, confidence)
        return None

    def route(self, intent: str) -> str:
        """Map intent to tool. Uses semantic matching when available."""
        result = self.route_with_confidence(intent)
        if result:
            tool_name, _ = result
            return tool_name
        if self.strict:
            raise ValueError(
                f"No tool matched intent '{intent}' (min_confidence={self.min_confidence}). "
                f"Register intent aliases or add a more descriptive tool."
            )
        tools = self.toolbox.list_tools()
        return tools[0] if tools else ""

    def rebuild_index(self, intent_aliases: Optional[Dict[str, str]] = None) -> None:
        """Rebuild index (e.g. after adding tools)."""
        self._index.build(self.toolbox, intent_aliases, use_semantic=self._index.use_semantic)

    @property
    def using_semantic(self) -> bool:
        """True if embedding-based matching is active."""
        return self._index.use_semantic
