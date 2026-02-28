"""
Save topic and optional sources for later reference.
Persists to JSON (index) and Markdown (human-readable, system-readable).
"""

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


INTENT_KEYWORDS = [
    "save topic",
    "save",
    "bookmark topic",
    "store topic",
]


_TOPICS_PATH = Path(
    os.environ.get("NEURO_SYMBOLIC_TOPICS_PATH", ".neuro_symbolic_cache/topics.json")
)
_TOPICS_MD_DIR = Path(
    os.environ.get("NEURO_SYMBOLIC_TOPICS_MD_DIR", ".neuro_symbolic_cache/topics")
)


def _slug(s: str) -> str:
    """Safe filename slug from topic string."""
    s = re.sub(r"[^\w\s-]", "", s.lower())
    return re.sub(r"[-\s]+", "-", s).strip("-")[:80] or "topic"


def _load_topics() -> list:
    if not _TOPICS_PATH.exists():
        return []
    try:
        data = json.loads(_TOPICS_PATH.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_topics(topics: list) -> None:
    _TOPICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _TOPICS_PATH.write_text(json.dumps(topics, indent=2))


def _write_md(record: Dict[str, Any], summary: str = "") -> Path:
    """Write topic as Markdown to local filesystem. Returns path."""
    _TOPICS_MD_DIR.mkdir(parents=True, exist_ok=True)
    topic = record["topic"]
    rid = record["id"]
    slug = _slug(topic)
    md_path = _TOPICS_MD_DIR / f"{rid}-{slug}.md"

    lines = [
        f"# {topic}",
        "",
        f"**ID:** {rid}",
        f"**Saved:** {record['saved_at']}",
        f"**Sources:** {record['source_count']}",
        "",
        "## Summary",
        "",
        summary.strip() if summary else "(no summary)",
        "",
        "## Sources",
        "",
    ]
    for i, s in enumerate(record.get("sources", [])[:20], 1):
        title = (s.get("title") or "Untitled")[:60]
        url = s.get("url", "")
        domain = s.get("domain", "")
        lines.append(f"{i}. [{title}]({url}) — {domain}")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


class SaveTopicSchema(BaseModel):
    """Arguments for saving a topic."""

    topic: str = Field(description="The topic to save")
    sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Optional sources from collect_sources",
    )
    summary: Optional[str] = Field(
        default=None,
        description="Optional summary for Markdown output",
    )
    persist: bool = Field(
        default=True,
        description="If True, write to JSON + MD. If False, no persistence.",
    )


def _topic_overlap(a: str, b: str) -> bool:
    """True if topics overlap (shared tokens after normalizing hyphens/underscores to spaces)."""
    def tokens(s: str) -> set:
        s = re.sub(r"[_\-\–]", " ", s.lower())
        return set(w for w in re.split(r"\W+", s) if len(w) > 1)
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return False
    return len(ta & tb) >= max(2, min(len(ta), len(tb)) * 0.5)


def find_saved_overlap(topic: str) -> List[Dict[str, Any]]:
    """Return saved topics that overlap with the given topic. Used when collecting."""
    topics = _load_topics()
    topic = (topic or "").strip()
    if not topic:
        return []
    return [t for t in topics if _topic_overlap(t.get("topic", ""), topic)]


def save_topic(
    topic: str,
    sources: List[Dict[str, Any]],
    summary: Optional[str] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    """Save topic. If persist=True, writes JSON + Markdown. Returns confirmation."""
    if not persist:
        return {
            "saved": False,
            "topic": topic.strip(),
            "source_count": len(sources),
            "message": "Persistence disabled. Enable 'Persist to file' to save for later use.",
        }
    record = {
        "id": str(uuid.uuid4())[:8],
        "topic": topic.strip(),
        "saved_at": datetime.utcnow().isoformat() + "Z",
        "source_count": len(sources),
        "sources": sources[:20] if sources else [],
        "summary": (summary or "").strip(),
    }
    topics = _load_topics()
    topics.append(record)
    _save_topics(topics)

    md_path = _write_md(record, summary or "")
    record["md_path"] = str(md_path)

    return {
        "saved": True,
        "id": record["id"],
        "topic": record["topic"],
        "source_count": record["source_count"],
        "md_path": str(md_path),
    }


def register(box: "Toolbox") -> None:
    box.register(
        "save_topic",
        save_topic,
        SaveTopicSchema,
        description="Save a topic and optional sources for later reference",
    )
