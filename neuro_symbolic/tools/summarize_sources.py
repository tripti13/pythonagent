"""
Summarize collected sources into a brief overview.
Basic extraction (titles + snippets); no LLM required.
"""

from typing import Any, Dict, List

from pydantic import BaseModel, Field


INTENT_KEYWORDS = [
    "summarize sources",
    "summarize",
    "summary",
    "digest sources",
]


class SummarizeSourcesSchema(BaseModel):
    """Arguments for summarizing sources."""

    topic: str = Field(description="The research topic these sources cover")
    sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of source dicts from collect_sources (url, title, snippet, domain)",
    )


def summarize_sources(topic: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Produce a brief summary from collected sources.
    Extracts key points from titles and snippets; no LLM.
    """
    if not sources:
        return {
            "topic": topic,
            "summary": f"No sources to summarize for topic: {topic}",
            "source_count": 0,
        }

    lines = [f"## Summary: {topic}", ""]
    for i, s in enumerate(sources[:10], 1):
        title = s.get("title", "Untitled")
        snippet = (s.get("snippet") or s.get("body", ""))[:200]
        domain = s.get("domain", "")
        lines.append(f"**{i}. {title}** [{domain}]")
        if snippet:
            lines.append(f"   {snippet}...")
        lines.append("")

    summary = "\n".join(lines).strip()
    return {
        "topic": topic,
        "summary": summary,
        "source_count": len(sources),
    }


def register(box: "Toolbox") -> None:
    box.register(
        "summarize_sources",
        summarize_sources,
        SummarizeSourcesSchema,
        description="Summarize collected sources into a brief overview",
    )
