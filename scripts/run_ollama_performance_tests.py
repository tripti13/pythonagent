#!/usr/bin/env python3
"""
Run complex use cases with real Ollama and report performance.

Usage:
  python scripts/run_ollama_performance_tests.py
  python scripts/run_ollama_performance_tests.py --model mistral
  python scripts/run_ollama_performance_tests.py --model auto --iterations 2

Requires: Ollama running locally with at least llama3 or mistral.
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


async def run_test(name: str, coro, **kwargs) -> dict:
    """Run async test, capture timing and result."""
    start = time.perf_counter()
    try:
        result = await coro(**kwargs)
        elapsed = _elapsed_ms(start)
        return {"name": name, "ok": True, "result": result, "elapsed_ms": elapsed}
    except Exception as e:
        elapsed = _elapsed_ms(start)
        return {"name": name, "ok": False, "error": str(e), "elapsed_ms": elapsed}


# --- Test 1: ReAct date recovery with Ollama ---
async def test_react_ollama(model: str, use_adaptive: bool) -> dict:
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.model_selector import make_adaptive_ollama_correction
    from neuro_symbolic.ollama_correction import ollama_llm_correction
    from neuro_symbolic.tool_registry import get_toolbox, get_router
    from functools import partial

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    llm_fn = make_adaptive_ollama_correction() if use_adaptive else partial(ollama_llm_correction, model=model)

    attempts = []

    def capture(event, data):
        if event == "react_attempt":
            attempts.append(data.get("attempt", 0))

    result = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "Team sync", "date": "Feb 14, 2025"},
        llm_correction_callable=llm_fn,
        max_retries=3,
        observer=capture,
    )

    passed = result.get("status") == 200 and result.get("data", {}).get("scheduled")
    return {
        "passed": passed,
        "attempts": max(attempts) if attempts else 0,
        "status": result.get("status"),
        "result": result,
    }


# --- Test 2: Cache hit (run 1 = LLM, run 2 = cache) ---
async def test_cache_performance(model: str, use_adaptive: bool, cache_path: Path | None) -> dict:
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.model_selector import make_adaptive_ollama_correction
    from neuro_symbolic.ollama_correction import ollama_llm_correction
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_correction_cache, rebuild_registry
    from functools import partial

    # Clear cache for clean test
    if cache_path and cache_path.exists():
        cache_path.unlink()
    rebuild_registry()
    cache = get_correction_cache()

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    llm_fn = make_adaptive_ollama_correction() if use_adaptive else partial(ollama_llm_correction, model=model)

    t1_start = time.perf_counter()
    r1 = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "CacheTest", "date": "invalid-date-format"},
        llm_correction_callable=llm_fn,
        correction_cache=cache,
        max_retries=3,
    )
    t1_ms = _elapsed_ms(t1_start)

    cache_hit = False

    def on_cache_hit(event, data):
        nonlocal cache_hit
        if event == "react_cache_hit":
            cache_hit = True

    t2_start = time.perf_counter()
    r2 = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "CacheTest", "date": "invalid-date-format"},
        llm_correction_callable=llm_fn,
        correction_cache=cache,
        observer=on_cache_hit,
        max_retries=3,
    )
    t2_ms = _elapsed_ms(t2_start)

    passed = r2.get("status") == 200 and cache_hit
    speedup = round(t1_ms / t2_ms, 1) if t2_ms > 0 else 0
    return {
        "passed": passed,
        "run1_ms": t1_ms,
        "run2_ms": t2_ms,
        "cache_hit": cache_hit,
        "speedup": f"{speedup}x",
        "r1_status": r1.get("status"),
        "r2_status": r2.get("status"),
    }


# --- Test 3: Source collection with Ollama (may trigger ReAct) ---
async def test_source_collection_ollama(model: str) -> dict:
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.model_selector import make_adaptive_ollama_correction
    from neuro_symbolic.ollama_correction import ollama_llm_correction
    from neuro_symbolic.tool_registry import get_toolbox, get_router
    from functools import partial

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    llm_fn = make_adaptive_ollama_correction() if model == "auto" else partial(ollama_llm_correction, model=model)

    attempts = []

    def capture(event, data):
        if event == "react_attempt":
            attempts.append(data.get("attempt", 0))

    result = await wrapper.execute_with_react(
        natural_language_intent="collect sources",
        raw_arguments={
            "task": "ReAct agent frameworks",
            "query": "ReAct agent frameworks",
            "max_results": 5,
            "min_quality_score": 0.5,
            "min_sources": 2,
        },
        llm_correction_callable=llm_fn,
        max_retries=3,
        observer=capture,
    )

    sources = result.get("data", {}).get("sources", [])
    passed = result.get("status") == 200
    return {
        "passed": passed,
        "sources_count": len(sources),
        "attempts": max(attempts) if attempts else 1,
        "status": result.get("status"),
    }


# --- Test 4: Multi-model comparison (llama3 vs mistral) ---
async def test_model_comparison(models: list[str]) -> dict:
    results = {}
    for m in models:
        try:
            r = await test_react_ollama(m, use_adaptive=False)
            results[m] = {"passed": r["passed"], "attempts": r["attempts"], "status": r["status"]}
        except Exception as e:
            results[m] = {"passed": False, "error": str(e)}
    return results


async def main(args):
    model = args.model
    use_adaptive = model == "auto"
    cache_path = Path(".neuro_symbolic_cache/corrections.json")

    print("=" * 70)
    print("OLLAMA PERFORMANCE TESTS")
    print("=" * 70)
    print(f"Model: {model} (adaptive={use_adaptive})")
    print(f"Cache path: {cache_path}")
    print()

    report = {"model": model, "use_adaptive": use_adaptive, "tests": [], "summary": {}}
    all_passed = True

    # Test 1: ReAct date recovery
    print("[1/4] ReAct date recovery (Ollama correction)...")
    t0 = time.perf_counter()
    r1 = await test_react_ollama(model, use_adaptive)
    t1 = _elapsed_ms(t0)
    passed = r1["passed"]
    all_passed = all_passed and passed
    report["tests"].append({
        "name": "ReAct date recovery",
        "passed": passed,
        "elapsed_ms": t1,
        "attempts": r1["attempts"],
        "status": r1["status"],
    })
    print(f"      {'✅' if passed else '❌'} {t1}ms, attempts={r1['attempts']}, status={r1['status']}")
    print()

    # Test 2: Cache performance
    print("[2/4] Cache hit performance (run1=LLM, run2=cache)...")
    t0 = time.perf_counter()
    r2 = await test_cache_performance(model, use_adaptive, cache_path)
    t2 = _elapsed_ms(t0)
    passed = r2["passed"]
    all_passed = all_passed and passed
    report["tests"].append({
        "name": "Cache hit",
        "passed": passed,
        "run1_ms": r2["run1_ms"],
        "run2_ms": r2["run2_ms"],
        "speedup": r2["speedup"],
        "cache_hit": r2["cache_hit"],
    })
    print(f"      {'✅' if passed else '❌'} Run1: {r2['run1_ms']}ms, Run2: {r2['run2_ms']}ms, Speedup: {r2['speedup']}, cache_hit={r2['cache_hit']}")
    print()

    # Test 3: Source collection
    print("[3/4] Source collection (Ollama refinement if needed)...")
    t0 = time.perf_counter()
    r3 = await test_source_collection_ollama(model)
    t3 = _elapsed_ms(t0)
    passed = r3["passed"]
    all_passed = all_passed and passed
    report["tests"].append({
        "name": "Source collection",
        "passed": passed,
        "elapsed_ms": t3,
        "sources_count": r3["sources_count"],
        "attempts": r3["attempts"],
    })
    print(f"      {'✅' if passed else '❌'} {t3}ms, sources={r3['sources_count']}, attempts={r3['attempts']}")
    print()

    # Test 4: Model comparison (optional)
    if args.compare_models:
        print("[4/4] Model comparison (llama3 vs mistral)...")
        cmp = await test_model_comparison(["llama3", "mistral"])
        report["tests"].append({"name": "Model comparison", "results": cmp})
        for m, v in cmp.items():
            print(f"      {m}: {'✅' if v.get('passed') else '❌'} attempts={v.get('attempts', 'N/A')}")
    else:
        print("[4/4] Skipped (use --compare-models to run)")

    # Summary
    report["summary"] = {
        "all_passed": all_passed,
        "total_tests": len(report["tests"]),
        "passed": sum(1 for t in report["tests"] if t.get("passed", False)),
    }

    print()
    print("=" * 70)
    print(f"SUMMARY: {'✅ All passed' if all_passed else '❌ Some failed'} ({report['summary']['passed']}/{report['summary']['total_tests']})")
    print("=" * 70)

    out_path = Path(__file__).parent.parent / "docs" / "OLLAMA_PERFORMANCE_REPORT.json"
    out_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nReport: {out_path}")

    return 0 if all_passed else 1


def parse_args():
    p = argparse.ArgumentParser(description="Run Ollama performance tests")
    p.add_argument("--model", default="llama3", help="Model: llama3, mistral, auto")
    p.add_argument("--compare-models", action="store_true", help="Compare llama3 vs mistral")
    return p.parse_args()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(parse_args())))
