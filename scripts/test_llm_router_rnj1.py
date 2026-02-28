#!/usr/bin/env python3
"""
Test LLM-based tool selection with rnj-1, temperature=0.

Usage:
  python scripts/test_llm_router_rnj1.py

Requires: Ollama running with rnj-1 pulled (ollama pull rnj-1)
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main():
    from neuro_symbolic import NeuroSymbolicWrapper
    from neuro_symbolic.llm_router import LLMIntentRouter
    from neuro_symbolic.tool_registry import get_toolbox, get_correction_cache
    from neuro_symbolic.tools import collect_sources, CollectSourcesSchema

    toolbox = get_toolbox()
    cache = get_correction_cache()

    # LLM router with rnj-1, temperature=0
    router = LLMIntentRouter(
        toolbox,
        intent_aliases={
            "schedule meeting": "schedule_event",
            "research": "collect_sources",
        },
        model="rnj-1",
        temperature=0.0,
    )

    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)

    test_intents = [
        "schedule meeting",
        "book a meeting",
        "find research papers",
        "gather sources for AI",
        "collect sources",
    ]

    print("=" * 60)
    print("LLM Router Test: rnj-1, temperature=0")
    print("=" * 60)

    for intent in test_intents:
        tool = await router.route_async(intent)
        print(f"  \"{intent}\" -> {tool}")

    # Run a quick ReAct flow with LLM routing
    print("\nReAct flow (schedule meeting, bad date)...")
    from neuro_symbolic.ollama_correction import ollama_llm_correction

    result = await wrapper.execute_with_react(
        natural_language_intent="schedule meeting",
        raw_arguments={"title": "Test", "date": "Feb 14, 2025"},
        llm_correction_callable=lambda p: ollama_llm_correction(p, model="llama3"),
        correction_cache=cache,
        max_retries=3,
    )

    print(f"\nResult: status={result.get('status')}, data={result.get('data', {})}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
