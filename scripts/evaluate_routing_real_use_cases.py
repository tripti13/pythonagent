#!/usr/bin/env python3
"""
Evaluate semantic vs LLM routing on real use cases.

Compares:
- SemanticIntentRouter (embedding-based)
- LLMIntentRouter (rnj-1, temp=0)

Metrics: correctness (vs ground truth), latency, agreement.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# Ground truth: intent -> expected tool
# Real use cases covering schedule_event and collect_sources
REAL_USE_CASES = [
    # --- schedule_event ---
    ("schedule meeting", "schedule_event"),
    ("schedule a team sync", "schedule_event"),
    ("book a meeting for tomorrow", "schedule_event"),
    ("add event to calendar", "schedule_event"),
    ("set up a call with the client", "schedule_event"),
    ("I need to block time for the review", "schedule_event"),
    ("schedule event", "schedule_event"),
    ("put a reminder on my calendar", "schedule_event"),
    ("create a meeting invite", "schedule_event"),
    # --- collect_sources ---
    ("collect sources", "collect_sources"),
    ("find research papers on AI", "collect_sources"),
    ("gather sources for my essay", "collect_sources"),
    ("search for academic articles", "collect_sources"),
    ("I need to research this topic", "collect_sources"),
    ("get me high-quality sources on climate", "collect_sources"),
    ("find papers about machine learning", "collect_sources"),
    ("look up references for neuro-symbolic AI", "collect_sources"),
    ("gather citations for my paper", "collect_sources"),
]


async def run_evaluation():
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_llm_router

    toolbox = get_toolbox()
    sem_router = get_router()
    llm_router = get_llm_router(model="rnj-1", temperature=0.0)

    results = []
    sem_correct = 0
    llm_correct = 0
    sem_times = []
    llm_times = []

    print("=" * 70)
    print("ROUTING EVALUATION: Real Use Cases")
    print("=" * 70)
    print(f"{'Intent':<45} {'Expected':<18} {'Semantic':<18} {'LLM':<18} {'Match'}")
    print("-" * 70)

    for intent, expected in REAL_USE_CASES:
        # Semantic (sync)
        t0 = time.perf_counter()
        sem_tool = sem_router.route(intent)
        sem_ms = (time.perf_counter() - t0) * 1000
        sem_times.append(sem_ms)
        sem_ok = sem_tool == expected
        if sem_ok:
            sem_correct += 1

        # LLM (async)
        t0 = time.perf_counter()
        llm_tool = await llm_router.route_async(intent)
        llm_ms = (time.perf_counter() - t0) * 1000
        llm_times.append(llm_ms)
        llm_ok = llm_tool == expected
        if llm_ok:
            llm_correct += 1

        match = "✓" if sem_tool == llm_tool else "≠"
        sem_s = f"{sem_tool} ({sem_ms:.0f}ms)" if sem_ok else f"{sem_tool} ✗"
        llm_s = f"{llm_tool} ({llm_ms/1000:.1f}s)" if llm_ok else f"{llm_tool} ✗"

        results.append({
            "intent": intent,
            "expected": expected,
            "semantic": sem_tool,
            "llm": llm_tool,
            "sem_correct": sem_ok,
            "llm_correct": llm_ok,
            "sem_ms": round(sem_ms, 1),
            "llm_ms": round(llm_ms, 1),
        })

        intent_short = intent[:43] + ".." if len(intent) > 45 else intent
        print(f"{intent_short:<45} {expected:<18} {sem_s:<18} {llm_s:<18} {match}")

    n = len(REAL_USE_CASES)
    sem_acc = 100 * sem_correct / n
    llm_acc = 100 * llm_correct / n
    sem_avg = sum(sem_times) / n
    llm_avg = sum(llm_times) / n

    print("-" * 70)
    print(f"\nResults:")
    print(f"  Semantic: {sem_correct}/{n} correct ({sem_acc:.1f}%), avg {sem_avg:.1f}ms")
    print(f"  LLM:      {llm_correct}/{n} correct ({llm_acc:.1f}%), avg {llm_avg/1000:.2f}s")
    print(f"  Speedup (semantic): {llm_avg/sem_avg:.0f}x faster")
    print("=" * 70)

    report = {
        "summary": {
            "total": n,
            "semantic_correct": sem_correct,
            "llm_correct": llm_correct,
            "semantic_accuracy_pct": round(sem_acc, 1),
            "llm_accuracy_pct": round(llm_acc, 1),
            "semantic_avg_ms": round(sem_avg, 1),
            "llm_avg_ms": round(llm_avg, 1),
        },
        "results": results,
    }

    out = Path(__file__).parent.parent / "docs" / "ROUTING_EVALUATION_REPORT.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nReport: {out}")

    return report


if __name__ == "__main__":
    asyncio.run(run_evaluation())
