#!/usr/bin/env python3
"""
UI flow validation: exercises each tab's logic without launching the Gradio server.
Run: python scripts/validate_ui.py
Exit 0 = all pass; 1 = any fail.
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main():
    failed = []

    # 0. Setup
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_hybrid_router, get_llm_router, get_correction_cache, rebuild_registry
    from neuro_symbolic import NeuroSymbolicWrapper, make_adaptive_ollama_correction
    from app import run_source_collection, mock_llm_correction, _mock_source_refinement, _derive_args_from_intent

    rebuild_registry()
    toolbox = get_toolbox()
    router = get_router()

    # --- Tab 1: Topic & Actions ---
    print("1. Topic tab: Collect flow...", end=" ")
    try:
        from app import _collect_for_topic_impl
        src, summary, state = await _collect_for_topic_impl("AI", {}, False, "mistral", False, "react")
        assert "sources" in src.lower() or "Found" in src, f"unexpected src: {src[:80]}"
        assert len(summary) > 10, f"summary too short: {summary[:50]}"
        assert state.get("sources"), "state missing sources"
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Topic collect", str(e)))

    print("2. Topic tab: Schedule action...", end=" ")
    try:
        # Simulate schedule with state
        res = await toolbox.execute_tool("schedule_event", {"title": "Review: AI", "date": "2025-02-16T10:00:00"})
        assert res.get("status") == 200
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Topic schedule", str(e)))

    # --- Run Task: derive args from intent ---
    print("3. Run Task: derive args from intent...", end=" ")
    try:
        tool = router.route("research neuro-symbolic AI")
        assert tool == "collect_sources", f"expected collect_sources, got {tool}"
        args = _derive_args_from_intent("research neuro-symbolic AI", tool)
        assert args.get("task") == "research neuro-symbolic AI"
        assert "query" in args
        wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
        r = await wrapper.execute_with_react(
            "research neuro-symbolic AI", args,
            llm_correction_callable=_mock_source_refinement,
            max_retries=3, correction_cache=None,
        )
        assert r.get("status") == 200
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Run Task derive", str(e)))

    # --- Tab 2: Source Collection ---
    print("4. Source Collection tab...", end=" ")
    try:
        out, raw = await run_source_collection("AI", "", 2, 0.4, False, "auto", use_cache=False)
        assert "sources" in out.lower()
        assert "Summary" in out or "summary" in out.lower()
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Source Collection", str(e)))

    # --- Tab 4: Run Intent ---
    print("5. Run Intent: schedule...", end=" ")
    try:
        wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
        r = await wrapper.execute_with_react(
            natural_language_intent="schedule meeting",
            raw_arguments={"title": "Sync", "date": "Feb 14, 2025"},
            llm_correction_callable=mock_llm_correction,
            max_retries=3,
            correction_cache=None,
        )
        assert r.get("status") == 200
        assert r.get("data", {}).get("title")
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Run Intent schedule", str(e)))

    print("6. Run Intent: collect + summary...", end=" ")
    try:
        wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
        r = await wrapper.execute_with_react(
            natural_language_intent="collect sources",
            raw_arguments={"task": "AI", "query": "", "max_results": 5, "min_quality_score": 0.4, "min_sources": 2},
            llm_correction_callable=_mock_source_refinement,
            max_retries=3,
            correction_cache=None,
        )
        assert r.get("status") == 200
        sources = r.get("data", {}).get("sources", [])
        assert len(sources) >= 2
        # Simulate Run Intent tab's summary step
        sum_res = await toolbox.execute_tool("summarize_sources", {"topic": "AI", "sources": sources})
        assert sum_res.get("status") == 200
        assert "summary" in sum_res.get("data", {})
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Run Intent collect", str(e)))

    # --- Tab 5: Settings ---
    print("7. Settings tab: cache stats...", end=" ")
    try:
        cache = get_correction_cache()
        s = cache.stats()
        assert "total" in s
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Settings cache", str(e)))

    # --- Routing modes ---
    print("8. Hybrid routing...", end=" ")
    try:
        h = get_hybrid_router()
        t = h.route("schedule a meeting")
        assert t == "schedule_event"
        t2 = h.route("research climate policy")
        assert t2 == "collect_sources"
        print("OK")
    except Exception as e:
        print("FAIL:", e)
        failed.append(("Hybrid routing", str(e)))

    print("-" * 40)
    if failed:
        print("FAILED:", failed)
        return 1
    print("All UI flows OK.")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
