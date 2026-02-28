#!/usr/bin/env python3
"""
Test complex use cases and produce a report.
Covers: ReAct recovery, cache hits, source collection, model selection, Ollama visibility.
"""

import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@dataclass
class TestResult:
    name: str
    passed: bool
    details: str = ""
    model_used: str | None = None
    cache_hit: bool = False
    attempts: int = 0
    duration_ms: float = 0.0


# --- Test 1: ReAct recovery (schedule_event, bad date) ---
async def test_react_date_recovery() -> TestResult:
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.tool_registry import get_toolbox, get_router

    async def mock_llm(prompt: str):
        if "ISO8601" in prompt or "validation" in prompt.lower():
            return {"title": "Sync", "date": "2025-02-14T10:00:00"}
        return {"title": "Event", "date": "2025-02-14T09:00:00"}

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    attempts = 0

    def capture(event, data):
        nonlocal attempts
        if event == "react_attempt":
            attempts = data.get("attempt", 0)

    result = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "Sync", "date": "Feb 14, 2025"},
        llm_correction_callable=mock_llm,
        max_retries=3,
        observer=capture,
    )

    passed = result.get("status") == 200 and result.get("data", {}).get("scheduled")
    return TestResult(
        name="ReAct date recovery",
        passed=passed,
        details=f"status={result.get('status')}, attempts={attempts}",
        attempts=attempts,
    )


# --- Test 2: Correction cache (2nd run skips LLM) ---
async def test_cache_hit() -> TestResult:
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_correction_cache, rebuild_registry

    rebuild_registry()
    cache = get_correction_cache()

    async def mock_llm(prompt: str):
        return {"title": "Cached", "date": "2025-02-14T12:00:00"}

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)

    cache_hit = False

    def capture(event, data):
        nonlocal cache_hit
        if event == "react_cache_hit":
            cache_hit = True

    # Run 1: will fail, LLM corrects, cache stores
    r1 = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "Cached", "date": "invalid"},
        llm_correction_callable=mock_llm,
        correction_cache=cache,
        observer=capture,
    )

    cache_hit = False

    # Run 2: same args, should hit cache
    r2 = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "Cached", "date": "invalid"},
        llm_correction_callable=mock_llm,
        correction_cache=cache,
        observer=capture,
    )

    passed = r2.get("status") == 200 and cache_hit
    return TestResult(
        name="Correction cache hit",
        passed=passed,
        details=f"run2_status={r2.get('status')}, cache_hit={cache_hit}",
        cache_hit=cache_hit,
    )


# --- Test 3: Source collection (InsufficientSources → ReAct) ---
async def test_source_collection_react() -> TestResult:
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.tool_registry import get_toolbox, get_router

    async def mock_refine(prompt: str):
        import re
        task = re.search(r'"task":\s*"([^"]*)"', prompt)
        query = re.search(r'"query":\s*"([^"]*)"', prompt)
        return {
            "task": task.group(1) if task else "research",
            "query": (query.group(1) if query else "obscure") + " OR general",
            "max_results": 10,
            "min_quality_score": 0.3,
            "min_sources": 1,
        }

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    attempts = 0

    def capture(event, data):
        nonlocal attempts
        if event == "react_attempt":
            attempts = data.get("attempt", 0)

    # Query that might trigger InsufficientSources depending on DuckDuckGo
    result = await wrapper.execute_with_react(
        natural_language_intent="collect sources",
        raw_arguments={
            "task": "neuro-symbolic AI",
            "query": "neuro-symbolic AI",
            "max_results": 5,
            "min_quality_score": 0.5,
            "min_sources": 3,
        },
        llm_correction_callable=mock_refine,
        max_retries=3,
        observer=capture,
    )

    passed = result.get("status") == 200
    sources = result.get("data", {}).get("sources", [])
    return TestResult(
        name="Source collection + ReAct",
        passed=passed,
        details=f"sources={len(sources)}, attempts={attempts}",
        attempts=attempts,
    )


# --- Test 4: Model selection (adaptive) ---
def test_model_selection() -> TestResult:
    from neuro_symbolic.model_selector import select_model, list_ollama_models, TaskContext

    models = list_ollama_models()
    available = ", ".join(models) if models else "none (Ollama not running)"

    # Simple validation → llama3
    ctx1 = TaskContext(intent="schedule meeting", tool_name="schedule_event", error_message="Date must be ISO8601")
    m1 = select_model(ctx1, available_models=models or None)
    # Research → mistral
    ctx2 = TaskContext(intent="research", tool_name="collect_sources", error_message="Insufficient sources")
    m2 = select_model(ctx2, available_models=models or None)

    # When no Ollama, returns default
    passed = m1 and m2
    return TestResult(
        name="Model selection",
        passed=passed,
        details=f"simple→{m1}, research→{m2}. Available: {available}",
        model_used=m2,
    )


# --- Test 5: Ollama models visibility & usage tracking ---
def test_ollama_visibility() -> TestResult:
    from neuro_symbolic.model_selector import list_ollama_models, select_model, TaskContext

    models = list_ollama_models()
    if not models:
        return TestResult(
            name="Ollama visibility",
            passed=False,
            details="Ollama not running or no models. We do NOT track which model was used per request.",
        )

    # Check if new models (e.g. llama3.2, qwen2.5) would be used
    # select_model uses fallback_order and available list
    # New models: only used if they match rules (codellama, mistral, llama3, etc.) or are first in available
    norm = {m.split(":")[0].lower(): m for m in models}
    used_by_rules = set()
    for ctx in [
        TaskContext(intent="schedule meeting", error_message="Date must be ISO8601"),
        TaskContext(intent="research", error_message="Insufficient sources"),
    ]:
        m = select_model(ctx, available_models=models)
        used_by_rules.add(m)

    unused = [m for m in models if m not in used_by_rules]
    return TestResult(
        name="Ollama visibility",
        passed=True,
        details=f"Models: {len(models)}. Used by rules: {list(used_by_rules)}. NOT used (no rule match): {unused[:5]}...",
    )


# --- Test 6: Intent routing (dynamic) ---
def test_intent_routing() -> TestResult:
    from neuro_symbolic.tool_registry import get_router

    router = get_router()
    r1 = router.route("schedule meeting")
    r2 = router.route("research")
    r3 = router.route("find sources for AI papers")

    passed = r1 == "schedule_event" and r2 == "collect_sources" and r3 == "collect_sources"
    return TestResult(
        name="Intent routing",
        passed=passed,
        details=f"schedule→{r1}, research→{r2}, find sources→{r3}",
    )


# --- Run all & report ---
async def main():
    results: list[TestResult] = []
    results.append(await test_react_date_recovery())
    results.append(await test_cache_hit())
    results.append(await test_source_collection_react())
    results.append(test_model_selection())
    results.append(test_ollama_visibility())
    results.append(test_intent_routing())

    report = {
        "summary": {
            "total": len(results),
            "passed": sum(1 for r in results if r.passed),
            "failed": sum(1 for r in results if not r.passed),
        },
        "tests": [
            {
                "name": r.name,
                "passed": r.passed,
                "details": r.details,
                "model_used": r.model_used,
                "cache_hit": r.cache_hit,
                "attempts": r.attempts,
            }
            for r in results
        ],
        "gaps": [
            "No per-request model usage tracking (which model corrected which error)",
            "New Ollama models (qwen2.5, llama3.2, etc.) only used if they match hardcoded rules or are first in list",
            "No A/B or value metric (success rate by model)",
        ],
    }

    print("=" * 70)
    print("COMPLEX USE CASE TEST REPORT")
    print("=" * 70)
    for r in results:
        status = "✅" if r.passed else "❌"
        print(f"{status} {r.name}: {r.details}")
    print()
    print(f"Summary: {report['summary']['passed']}/{report['summary']['total']} passed")
    print()
    print("Identified gaps:")
    for g in report["gaps"]:
        print(f"  • {g}")
    print("=" * 70)

    out_path = Path(__file__).parent.parent / "docs" / "TEST_REPORT_USE_CASES.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nFull report: {out_path}")

    return 0 if report["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
