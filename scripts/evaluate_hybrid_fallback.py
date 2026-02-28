#!/usr/bin/env python3
"""
Evaluate hybrid routing: semantic first, LLM fallback when confidence below threshold.

Tests the recommendation: use semantic as default, LLM only when semantic fails or
has low confidence. Measures when fallback triggers and whether it improves accuracy.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Ground truth: intent -> expected tool
# Includes original + challenge intents (colloquial/ambiguous phrasing)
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
    # Challenge: colloquial
    ("block my afternoon", "schedule_event"),
    ("pencil something in for Tuesday", "schedule_event"),
    ("carve out time for the review", "schedule_event"),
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
    # Challenge: colloquial
    ("dig up some papers on quantum computing", "collect_sources"),
    ("round up citations for my thesis", "collect_sources"),
    ("pull together references on NLP", "collect_sources"),
]

# Confidence threshold: below this, we fall back to LLM.
# 0.80 = conservative: triggers fallback on borderline semantic matches (e.g. "pencil something in").
CONFIDENCE_THRESHOLD = 0.80


async def run_evaluation():
    from neuro_symbolic.tool_registry import get_toolbox, get_router, get_llm_router

    toolbox = get_toolbox()
    sem_router = get_router()
    llm_router = get_llm_router(model="rnj-1", temperature=0.0)

    results = []
    hybrid_correct = 0
    semantic_only_correct = 0
    fallback_count = 0
    fallback_saved = 0  # semantic was wrong, LLM fixed it
    fallback_hurt = 0    # semantic was right, LLM broke it
    hybrid_times = []

    print("=" * 80)
    print("HYBRID FALLBACK EVALUATION: Semantic first, LLM when confidence < {:.2f}".format(CONFIDENCE_THRESHOLD))
    print("=" * 80)
    print(f"{'Intent':<45} {'Expected':<18} {'Hybrid':<25} {'Route':<8} {'Match'}")
    print("-" * 80)

    for intent, expected in REAL_USE_CASES:
        # Step 1: Semantic with confidence
        t0 = time.perf_counter()
        sem_result = sem_router.route_with_confidence(intent)
        sem_elapsed = time.perf_counter() - t0

        use_llm = False
        if sem_result:
            tool_name, confidence = sem_result
            if confidence >= CONFIDENCE_THRESHOLD:
                hybrid_tool = tool_name
            else:
                use_llm = True
        else:
            use_llm = True

        if use_llm:
            fallback_count += 1
            llm_tool = await llm_router.route_async(intent)
            hybrid_tool = llm_tool
        else:
            hybrid_tool = sem_result[0]

        total_ms = (time.perf_counter() - t0) * 1000
        hybrid_times.append(total_ms)

        hybrid_ok = hybrid_tool == expected
        if hybrid_ok:
            hybrid_correct += 1

        # Semantic-only outcome (for comparison: what semantic router would return)
        sem_tool = sem_result[0] if sem_result else (toolbox.list_tools()[0] if toolbox.list_tools() else "")
        sem_ok = sem_tool == expected
        if sem_ok:
            semantic_only_correct += 1

        # Fallback impact
        if use_llm:
            if not sem_ok and hybrid_ok:
                fallback_saved += 1
            elif sem_ok and not hybrid_ok:
                fallback_hurt += 1

        route_src = "LLM" if use_llm else f"sem({sem_result[1]:.2f})" if sem_result else "none"
        match = "✓" if hybrid_ok else "✗"
        hybrid_s = f"{hybrid_tool} ({total_ms:.0f}ms)" if hybrid_ok else f"{hybrid_tool} ✗"

        results.append({
            "intent": intent,
            "expected": expected,
            "hybrid": hybrid_tool,
            "route": route_src,
            "hybrid_correct": hybrid_ok,
            "semantic_tool": sem_tool if sem_result else None,
            "semantic_conf": round(float(sem_result[1]), 3) if sem_result else None,
            "used_llm_fallback": use_llm,
            "ms": round(total_ms, 1),
        })

        intent_short = intent[:43] + ".." if len(intent) > 45 else intent
        print(f"{intent_short:<45} {expected:<18} {hybrid_s:<25} {route_src:<8} {match}")

    n = len(REAL_USE_CASES)
    hybrid_acc = 100 * hybrid_correct / n
    sem_acc = 100 * semantic_only_correct / n
    avg_ms = sum(hybrid_times) / n

    print("-" * 80)
    print(f"\nResults:")
    print(f"  Hybrid (sem→LLM fallback): {hybrid_correct}/{n} correct ({hybrid_acc:.1f}%)")
    print(f"  Semantic-only would be:    {semantic_only_correct}/{n} correct ({sem_acc:.1f}%)")
    print(f"  Fallbacks triggered:       {fallback_count}/{n}")
    print(f"  Fallback saved (wrong→right): {fallback_saved}")
    print(f"  Fallback hurt (right→wrong):  {fallback_hurt}")
    print(f"  Avg latency:               {avg_ms:.1f}ms")
    print("=" * 80)

    report = {
        "summary": {
            "total": n,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "hybrid_correct": hybrid_correct,
            "hybrid_accuracy_pct": round(hybrid_acc, 1),
            "semantic_only_correct": semantic_only_correct,
            "semantic_only_accuracy_pct": round(sem_acc, 1),
            "fallback_count": fallback_count,
            "fallback_saved": fallback_saved,
            "fallback_hurt": fallback_hurt,
            "avg_ms": round(avg_ms, 1),
        },
        "results": results,
    }

    out = Path(__file__).parent.parent / "docs" / "HYBRID_FALLBACK_REPORT.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nReport: {out}")

    return report


if __name__ == "__main__":
    asyncio.run(run_evaluation())
