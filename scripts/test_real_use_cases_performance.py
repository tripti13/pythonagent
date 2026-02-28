#!/usr/bin/env python3
"""
Test 5-10 real use cases and report performance.
Covers: topic workflow, routing, ReAct, full pipeline.
"""

import asyncio
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Real use cases: (name, type, payload)
# type: "collect" | "full_workflow" | "intent_schedule" | "intent_collect" | "summarize_save"
USE_CASES = [
    ("collect neuro-symbolic AI", "collect", {"topic": "neuro-symbolic AI"}),
    ("collect climate policy", "collect", {"topic": "climate policy 2024"}),
    ("full workflow: quantum computing", "full_workflow", {"topic": "quantum computing applications"}),
    ("full workflow: LLM agents", "full_workflow", {"topic": "LLM agent architectures"}),
    ("intent: schedule meeting (bad date)", "intent_schedule", {"intent": "schedule meeting", "args": {"title": "Sync", "date": "Feb 14, 2025"}}),
    ("intent: find research on AI", "intent_collect", {"intent": "find research papers on AI", "args": {"task": "AI research", "query": "machine learning"}}),
    ("summarize & save: renewable energy", "summarize_save", {"topic": "renewable energy", "collect_first": True}),
    ("schedule review (direct)", "direct_schedule", {"title": "Review machine learning", "date": None}),
    ("collect then summarize: interpretability", "collect_summarize", {"topic": "machine learning interpretability"}),
]


async def _mock_refinement(prompt):
    import re
    task = re.search(r'"task":\s*"([^"]*)"', prompt)
    query = re.search(r'"query":\s*"([^"]*)"', prompt)
    return {
        "task": task.group(1) if task else "research",
        "query": (query.group(1) if query else "research") + " OR academic",
        "max_results": 10,
        "min_quality_score": 0.4,
        "min_sources": 2,
    }


async def run_use_cases():
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.tool_registry import (
        get_toolbox,
        get_router,
        get_correction_cache,
    )
    from app import _mock_source_refinement

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    cache = get_correction_cache()

    results = []
    print("=" * 75)
    print("REAL USE CASE PERFORMANCE TEST")
    print("=" * 75)
    print(f"{'Use Case':<45} {'Status':<10} {'Latency':<12} {'Details'}")
    print("-" * 75)

    for name, case_type, payload in USE_CASES:
        t0 = time.perf_counter()
        ok = False
        detail = ""

        try:
            if case_type == "collect":
                topic = payload["topic"]
                r = await wrapper.execute_with_react(
                    natural_language_intent="collect sources",
                    raw_arguments={"task": topic, "query": "", "max_results": 10, "min_quality_score": 0.5, "min_sources": 3},
                    llm_correction_callable=_mock_source_refinement,
                    max_retries=3,
                    correction_cache=cache,
                )
                if r.get("status") == 200:
                    n = len(r.get("data", {}).get("sources", []))
                    ok = True
                    detail = f"{n} sources"

            elif case_type == "full_workflow":
                topic = payload["topic"]
                # Collect
                r = await wrapper.execute_with_react(
                    natural_language_intent="collect sources",
                    raw_arguments={"task": topic, "query": "", "max_results": 10, "min_quality_score": 0.5, "min_sources": 3},
                    llm_correction_callable=_mock_source_refinement,
                    max_retries=3,
                    correction_cache=cache,
                )
                if r.get("status") != 200:
                    detail = "collect failed"
                else:
                    sources = r.get("data", {}).get("sources", [])
                    # Summarize
                    rs = await toolbox.execute_tool("summarize_sources", {"topic": topic, "sources": sources})
                    # Save
                    rv = await toolbox.execute_tool("save_topic", {"topic": topic, "sources": sources})
                    ok = rs.get("status") == 200 and rv.get("status") == 200
                    detail = f"{len(sources)} src, saved"

            elif case_type == "intent_schedule":
                intent = payload["intent"]
                args = payload["args"]
                from app import mock_llm_correction
                r = await wrapper.execute_with_react(
                    natural_language_intent=intent,
                    raw_arguments=args,
                    llm_correction_callable=mock_llm_correction,
                    max_retries=3,
                    correction_cache=cache,
                )
                ok = r.get("status") == 200
                detail = "ReAct recovery" if ok else str(r.get("error", r.get("data", "")))[:30]

            elif case_type == "intent_collect":
                intent = payload["intent"]
                args = payload["args"]
                r = await wrapper.execute_with_react(
                    natural_language_intent=intent,
                    raw_arguments=args,
                    llm_correction_callable=_mock_source_refinement,
                    max_retries=3,
                    correction_cache=cache,
                )
                if r.get("status") == 200:
                    n = len(r.get("data", {}).get("sources", []))
                    ok = True
                    detail = f"{n} sources"

            elif case_type == "summarize_save":
                topic = payload["topic"]
                if payload.get("collect_first"):
                    r = await wrapper.execute_with_react(
                        natural_language_intent="collect sources",
                        raw_arguments={"task": topic, "query": "", "max_results": 8, "min_quality_score": 0.5, "min_sources": 2},
                        llm_correction_callable=_mock_source_refinement,
                        max_retries=3,
                        correction_cache=cache,
                    )
                    sources = r.get("data", {}).get("sources", []) if r.get("status") == 200 else []
                else:
                    sources = []
                rs = await toolbox.execute_tool("summarize_sources", {"topic": topic, "sources": sources})
                rv = await toolbox.execute_tool("save_topic", {"topic": topic, "sources": sources})
                ok = rs.get("status") == 200 and rv.get("status") == 200
                detail = f"{len(sources)} src"

            elif case_type == "direct_schedule":
                title = payload["title"]
                dt = payload.get("date") or (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT10:00:00")
                r = await toolbox.execute_tool("schedule_event", {"title": title, "date": dt})
                ok = r.get("status") == 200
                detail = r.get("data", {}).get("id", "scheduled") if ok else ""

            elif case_type == "collect_summarize":
                topic = payload["topic"]
                r = await wrapper.execute_with_react(
                    natural_language_intent="collect sources",
                    raw_arguments={"task": topic, "query": "", "max_results": 8, "min_quality_score": 0.5, "min_sources": 2},
                    llm_correction_callable=_mock_source_refinement,
                    max_retries=3,
                    correction_cache=cache,
                )
                sources = r.get("data", {}).get("sources", []) if r.get("status") == 200 else []
                rs = await toolbox.execute_tool("summarize_sources", {"topic": topic, "sources": sources})
                ok = r.get("status") == 200 and rs.get("status") == 200
                detail = f"{len(sources)} src, summarized"

        except Exception as e:
            detail = str(e)[:40]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        status = "✓" if ok else "✗"
        results.append({
            "name": name,
            "type": case_type,
            "ok": ok,
            "ms": round(elapsed_ms, 1),
            "detail": detail,
        })
        name_short = name[:43] + ".." if len(name) > 45 else name
        print(f"{name_short:<45} {status:<10} {elapsed_ms/1000:.2f}s      {detail}")

    # Summary
    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    total_ms = sum(r["ms"] for r in results)
    print("-" * 75)
    print(f"\nResults: {passed}/{total} passed ({100*passed/total:.1f}%)")
    print(f"Total time: {total_ms/1000:.2f}s")
    print(f"Avg per case: {total_ms/total/1000:.2f}s")
    print("=" * 75)

    report = {
        "summary": {"total": total, "passed": passed, "pct": round(100 * passed / total, 1), "total_ms": round(total_ms, 1), "avg_ms": round(total_ms / total, 1)},
        "results": results,
    }
    out = Path(__file__).parent.parent / "docs" / "REAL_USE_CASES_PERFORMANCE.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nReport: {out}")
    return report


if __name__ == "__main__":
    asyncio.run(run_use_cases())
