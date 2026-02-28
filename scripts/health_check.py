#!/usr/bin/env python3
"""
Health check script for production monitoring.
Runs: ReAct demo (mock), correction cache test, optional Ollama ping.
Exit 0 = all pass; 1 = any fail.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def _run_react_demo() -> bool:
    """Run ReAct demo with mock LLM. Expect success."""
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_correction_cache

    async def mock_correction(_prompt: str):
        return {"title": "Health check", "date": "2025-02-14T10:00:00"}

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    cache = get_correction_cache()
    result = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "Test", "date": "Feb 14, 2025"},
        llm_correction_callable=mock_correction,
        max_retries=3,
        correction_cache=cache,
    )
    ok = result.get("status") == 200 and result.get("data", {}).get("scheduled")
    return bool(ok)


async def _run_cache_test() -> bool:
    """Second run with same error should hit cache (no LLM call)."""
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_correction_cache

    call_count = [0]

    async def counting_mock(_prompt: str):
        call_count[0] += 1
        return {"title": "Cached", "date": "2025-02-14T11:00:00"}

    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    cache = get_correction_cache()
    # First run: will fail, LLM corrects, cache stores
    await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "CacheTest", "date": "invalid"},
        llm_correction_callable=counting_mock,
        max_retries=2,
        correction_cache=cache,
    )
    # Second run: same args pattern → cache hit, no LLM call
    await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "CacheTest", "date": "invalid"},
        llm_correction_callable=counting_mock,
        max_retries=2,
        correction_cache=cache,
    )
    return call_count[0] <= 1  # At most one LLM call (first run)


def _ping_ollama() -> bool:
    """Ping Ollama. Optional; skip if not running."""
    try:
        from ollama import Client
        r = Client().list()
        return bool(r)
    except Exception:
        return False


async def main():
    print("Health check: ReAct demo, cache, Ollama")
    print("-" * 40)

    ok_react = await _run_react_demo()
    print(f"  ReAct demo:    {'✅ pass' if ok_react else '❌ fail'}")

    ok_cache = await _run_cache_test()
    print(f"  Correction cache: {'✅ pass' if ok_cache else '❌ fail'}")

    ok_ollama = _ping_ollama()
    print(f"  Ollama ping:   {'✅ ok' if ok_ollama else '⏭ skip'}")

    print("-" * 40)
    if ok_react and ok_cache:
        print("Result: PASS")
        return 0
    print("Result: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
