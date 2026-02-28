#!/usr/bin/env python3
"""
End-to-end system validation. Run: python scripts/validate_e2e.py
Exit 0 = all pass; 1 = any fail.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main():
    failed = []

    # 1. Registry and tools
    print("1. Registry...", end=" ")
    try:
        from neuro_symbolic.tool_registry import get_toolbox, get_router, rebuild_registry
        rebuild_registry()
        tb = get_toolbox()
        r = get_router()
        tools = tb.list_tools()
        assert "collect_sources" in tools, "collect_sources missing"
        assert "schedule_event" in tools, "schedule_event missing"
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Registry", str(e)))
        return 1

    # 2. Direct collect_sources
    print("2. collect_sources (direct)...", end=" ")
    try:
        from neuro_symbolic.tools.source_collector import collect_sources
        r = collect_sources(task="AI", query="", max_results=5, min_quality_score=0.4, min_sources=2)
        assert "sources" in r, "no sources key"
        assert len(r["sources"]) >= 2, f"expected >=2 sources, got {len(r['sources'])}"
        print(f"OK ({len(r['sources'])} sources)")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("collect_sources", str(e)))

    # 3. Toolbox execute
    print("3. Toolbox execute_tool...", end=" ")
    try:
        tb = get_toolbox()
        r = await tb.execute_tool("collect_sources", {"task": "AI", "query": "", "max_results": 5, "min_quality_score": 0.4, "min_sources": 2})
        assert r.get("status") == 200, r
        assert len(r.get("data", {}).get("sources", [])) >= 2
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Toolbox execute", str(e)))

    # 4. Wrapper + ReAct
    print("4. Wrapper (ReAct)...", end=" ")
    try:
        from neuro_symbolic import NeuroSymbolicWrapper
        from app import _mock_source_refinement
        wrapper = NeuroSymbolicWrapper(toolbox=tb, router=get_router())
        r = await wrapper.execute_with_react(
            natural_language_intent="collect sources",
            raw_arguments={"task": "AI", "query": "", "max_results": 5, "min_quality_score": 0.4, "min_sources": 2},
            llm_correction_callable=_mock_source_refinement,
            max_retries=3,
            correction_cache=None,
        )
        assert r.get("status") == 200, r
        assert len(r.get("data", {}).get("sources", [])) >= 2
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Wrapper ReAct", str(e)))

    # 5. UI collect flow (simulated)
    print("5. UI collect flow...", end=" ")
    try:
        from app import _collect_for_topic_impl
        src, summary, state = await _collect_for_topic_impl("AI", {}, False, "mistral")
        assert len(src) > 50, "sources output too short"
        assert len(summary) > 20, "summary too short"
        assert len(state.get("sources", [])) >= 2, "state missing sources"
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("UI collect flow", str(e)))

    # 6. Schedule
    print("6. schedule_event...", end=" ")
    try:
        r = await tb.execute_tool("schedule_event", {"title": "Test", "date": "2025-02-16T10:00:00"})
        assert r.get("status") == 200
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("schedule_event", str(e)))

    # 7. Summarize
    print("7. summarize_sources...", end=" ")
    try:
        sources = [{"title": "T", "snippet": "S", "domain": "d"}]
        r = await tb.execute_tool("summarize_sources", {"topic": "AI", "sources": sources})
        assert r.get("status") == 200
        assert "summary" in r.get("data", {})
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("summarize_sources", str(e)))

    print("-" * 40)
    if failed:
        print("FAILED:", failed)
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
