"""
Dynamic tool registry. Tools discovered from manifest + convention. Aliases from config.
Rebuild via rebuild_registry() to pick up new tools/aliases without restart.
"""

import importlib
import json
from pathlib import Path
from typing import Dict, List, Optional

from .correction_cache import CorrectionCache
from .hybrid_router import HybridIntentRouter
from .llm_router import LLMIntentRouter
from .semantic_router import SemanticIntentRouter
from .toolbox import Toolbox

# Singleton state
_registry: Toolbox | None = None
_router: SemanticIntentRouter | None = None
_cache: CorrectionCache | None = None
_cached_aliases: Dict[str, str] = {}

# Fallback aliases if no manifest
_FALLBACK_ALIASES = {
    "schedule meeting": "schedule_event",
    "schedule event": "schedule_event",
    "book meeting": "schedule_event",
    "collect sources": "collect_sources",
    "find sources": "collect_sources",
    "research": "collect_sources",
    "search sources": "collect_sources",
    "collect papers": "collect_sources",
    "gather sources": "collect_sources",
}

# Search paths for manifest (first found wins)
def _manifest_search_paths() -> List[Path]:
    root = Path(__file__).resolve().parent.parent
    return [
        Path.cwd() / "config" / "tools_manifest.json",
        root / "config" / "tools_manifest.json",
    ]


def _load_manifest() -> tuple[List[str], Dict[str, str]]:
    """Load tools list and aliases from manifest. Returns (tools, aliases)."""
    for p in _manifest_search_paths():
        if p.exists():
            try:
                data = json.loads(p.read_text())
                tools = data.get("tools", [])
                aliases = dict(data.get("aliases", {}))
                return (tools, aliases)
            except Exception:
                pass
    return ([], dict(_FALLBACK_ALIASES))


def _discover_tools(box: Toolbox, tool_names: List[str]) -> Dict[str, str]:
    """
    Import each tool module and call register(box). Merge INTENT_KEYWORDS into aliases.
    Returns merged aliases (manifest + per-tool keywords).
    """
    _, manifest_aliases = _load_manifest()
    aliases = dict(manifest_aliases)

    tools_pkg = "neuro_symbolic.tools"
    for name in tool_names:
        try:
            mod = importlib.import_module(f".{name}", tools_pkg)
            if hasattr(mod, "register"):
                mod.register(box)
                # Add per-tool keywords: each keyword -> tool name (from box's last registered)
                for tname in box.list_tools():
                    pass  # we need the name this module registered
                # Simpler: get INTENT_KEYWORDS and map each to this module's tool
                # The module registers with a specific name - we get it from the tool
                # Actually we don't know the name from register(). Convention: module name = tool name.
                keywords = getattr(mod, "INTENT_KEYWORDS", [])
                for kw in keywords:
                    if isinstance(kw, str) and kw not in aliases:
                        aliases[kw.lower().strip()] = name
        except Exception as e:
            raise RuntimeError(f"Failed to load tool '{name}': {e}") from e

    return aliases


def _build_registry(force: bool = False) -> None:
    """Build or rebuild toolbox, router, cache. Called on first access or rebuild."""
    global _registry, _router, _cache

    if _registry is not None and not force:
        return

    tools_list, manifest_aliases = _load_manifest()

    # If manifest has no tools list, discover by scanning tools/*.py
    if not tools_list:
        tools_dir = Path(__file__).resolve().parent / "tools"
        if tools_dir.exists():
            tools_list = [
                p.stem for p in tools_dir.glob("*.py")
                if p.name != "__init__.py" and not p.name.startswith("_")
            ]
    if not tools_list:
        tools_list = ["schedule_event", "source_collector"]  # hard fallback

    _registry = Toolbox()
    aliases = _discover_tools(_registry, tools_list)
    aliases.update(manifest_aliases)  # manifest overrides per-tool
    _cached_aliases.clear()
    _cached_aliases.update(aliases)

    _router = SemanticIntentRouter(_registry, intent_aliases=aliases, strict=False, use_semantic=True)
    _cache = CorrectionCache(_registry, persist_path=".neuro_symbolic_cache/corrections.json")


def get_toolbox() -> Toolbox:
    """Return the central toolbox. Dynamically built from manifest on first call."""
    _build_registry()
    return _registry


def get_router(*, intent_aliases: Optional[Dict[str, str]] = None, strict: bool = False) -> SemanticIntentRouter:
    """Return the IntentRouter. Rebuilt on rebuild_registry()."""
    _build_registry()
    if intent_aliases:
        _router.rebuild_index(intent_aliases)
    return _router


def get_correction_cache(*, persist_path: Optional[str] = None) -> CorrectionCache:
    """Return the CorrectionCache. Bound to toolbox."""
    _build_registry()
    return _cache


def rebuild_registry() -> None:
    """Reload manifest and tools. Next get_toolbox/get_router will use fresh state."""
    global _registry, _router, _cache
    _registry = None
    _router = None
    _cache = None
    _build_registry(force=True)


def reset_registry() -> None:
    """For tests: clear registry so it can be rebuilt."""
    global _registry, _router, _cache, _cached_aliases
    _registry = None
    _router = None
    _cache = None
    _cached_aliases.clear()


def get_manifest_path() -> Optional[Path]:
    """Return the path to the active manifest file, or None."""
    for p in _manifest_search_paths():
        if p.exists():
            return p
    return None


def list_registered_tools() -> List[str]:
    """Return tool names in the current registry."""
    _build_registry()
    return _registry.list_tools()


def get_llm_router(
    *,
    model: str = "rnj-1",
    temperature: float = 0.0,
    intent_aliases: Optional[Dict[str, str]] = None,
) -> LLMIntentRouter:
    """Return an LLM-based router for tool selection. Uses rnj-1, temperature=0 by default."""
    _build_registry()
    aliases = intent_aliases if intent_aliases is not None else dict(_cached_aliases)
    return LLMIntentRouter(
        _registry,
        intent_aliases=aliases,
        model=model,
        temperature=temperature,
    )


def get_hybrid_router(
    *,
    confidence_threshold: float = 0.80,
    model: str = "rnj-1",
) -> HybridIntentRouter:
    """Return hybrid router: semantic first, LLM fallback when confidence < threshold."""
    _build_registry()
    sem = get_router()
    llm = get_llm_router(model=model)
    return HybridIntentRouter(sem, llm, confidence_threshold=confidence_threshold)
