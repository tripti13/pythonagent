"""
Evolving correction cache: learn from successful corrections, reduce LLM cost.
Per-tool isolation. Grows with use. Invalidates when tool schemas change.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from .toolbox import Toolbox


def _normalize_error(error: str) -> str:
    """Extract stable signature from error (strip line numbers, paths)."""
    # Remove Pydantic URLs, line refs, etc.
    s = re.sub(r"https?://[^\s]+", "", error)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:500]  # Cap for key size


def _args_hash(args: Dict[str, Any]) -> str:
    """Deterministic hash of args for cache key."""
    canonical = json.dumps(args, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def _schema_fingerprint(toolbox: Toolbox, tool_name: str) -> str:
    """Hash of tool schema. Changes when schema changes → cache invalidated for that tool."""
    t = toolbox.get_tool(tool_name)
    if not t:
        return ""
    js = t.schema.model_json_schema()
    canonical = json.dumps(js, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


class CorrectionCache:
    """
    Cache of (tool, error, args) → corrected_args. Evolves as corrections succeed.
    Per-tool. Invalidates when tool schema changes. Optional persistence.
    """

    def __init__(
        self,
        toolbox: Toolbox,
        *,
        persist_path: Optional[Path | str] = None,
        max_entries_per_tool: int = 200,
    ):
        self.toolbox = toolbox
        self.persist_path = Path(persist_path) if persist_path else None
        self.max_entries_per_tool = max_entries_per_tool
        # key: (tool_name, schema_fp, error_sig, args_hash) -> corrected_args
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _key(self, tool_name: str, error: str, args: Dict[str, Any]) -> str:
        fp = _schema_fingerprint(self.toolbox, tool_name)
        sig = _normalize_error(error)
        ah = _args_hash(args)
        return f"{tool_name}:{fp}:{hashlib.sha256(sig.encode()).hexdigest()[:12]}:{ah}"

    def get(self, tool_name: str, error: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return cached correction if available. None if miss."""
        k = self._key(tool_name, error, args)
        return self._cache.get(k)

    def add(self, tool_name: str, error: str, args: Dict[str, Any], corrected: Dict[str, Any]) -> None:
        """Store successful correction. Evicts oldest if over capacity."""
        k = self._key(tool_name, error, args)
        self._cache[k] = corrected
        # Evict by tool if needed (FIFO within tool)
        prefix = f"{tool_name}:"
        tool_keys = [x for x in self._cache if x.startswith(prefix)]
        if len(tool_keys) > self.max_entries_per_tool:
            self._cache.pop(tool_keys[0], None)
        self._save()

    def _load(self) -> None:
        if self.persist_path and self.persist_path.exists():
            try:
                data = json.loads(self.persist_path.read_text())
                self._cache = {k: v for k, v in data.items()}
            except Exception:
                pass

    def _save(self) -> None:
        if self.persist_path:
            try:
                self.persist_path.parent.mkdir(parents=True, exist_ok=True)
                self.persist_path.write_text(json.dumps(self._cache, indent=0))
            except Exception:
                pass

    def invalidate_tool(self, tool_name: str) -> int:
        """Remove all entries for a tool. Call when tool is replaced. Returns count removed."""
        prefix = f"{tool_name}:"
        to_remove = [k for k in self._cache if k.startswith(prefix)]
        for k in to_remove:
            del self._cache[k]
        self._save()
        return len(to_remove)

    def stats(self) -> Dict[str, Any]:
        """Return cache stats for observability."""
        by_tool: Dict[str, int] = {}
        for k in self._cache:
            tool = k.split(":")[0]
            by_tool[tool] = by_tool.get(tool, 0) + 1
        return {"total": len(self._cache), "by_tool": by_tool}
