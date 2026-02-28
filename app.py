"""
Gradio UI for the Neuro-Symbolic ReAct Agent.
Uses dynamic registry: tools and aliases from config/tools_manifest.json.
"""

import asyncio
import subprocess
import time
from functools import partial
from typing import Any, Dict, List

import gradio as gr

import json
from neuro_symbolic import NeuroSymbolicWrapper, make_adaptive_ollama_correction, ollama_llm_correction, ollama_plan
from neuro_symbolic.tools.save_topic import find_saved_overlap
from neuro_symbolic.tool_registry import (
    get_toolbox,
    get_router,
    get_llm_router,
    get_hybrid_router,
    get_correction_cache,
    list_registered_tools,
    rebuild_registry,
)


async def _no_correction(prompt: str) -> Dict[str, Any]:
    """Raise when Ollama is required but not enabled. No mocks."""
    raise RuntimeError(
        "Ollama required for ReAct correction. Enable 'Use Ollama' in Options to run the self-correction demo."
    )


async def mock_llm_correction(prompt: str):
    import re
    title = "Event"
    m = re.search(r'"title":\s*"([^"]*)"', prompt)
    if m:
        title = m.group(1)
    if "Date must be ISO8601" in prompt or "validation error" in prompt.lower():
        return {"title": title, "date": "2025-02-14T10:00:00"}
    return {"title": title, "date": "2025-02-14T09:00:00"}


async def _mock_source_refinement(prompt: str) -> Dict[str, Any]:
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


# Session cache for collect: topic -> (sources, timestamp). TTL 120s.
_collect_cache: Dict[str, tuple] = {}
_COLLECT_CACHE_TTL = 120


def _get_cached_sources(topic: str) -> List[Dict] | None:
    key = topic.strip().lower()
    if key not in _collect_cache:
        return None
    sources, ts = _collect_cache[key]
    if time.time() - ts > _COLLECT_CACHE_TTL:
        del _collect_cache[key]
        return None
    return sources


def _set_cached_sources(topic: str, sources: List[Dict]) -> None:
    _collect_cache[topic.strip().lower()] = (sources, time.time())


async def _ollama_summarize(topic: str, sources: List[Dict[str, Any]], model: str = "mistral") -> str:
    """Synthesize a summary via Ollama. Falls back to empty on error."""
    if not sources:
        return f"No sources to summarize for: {topic}"
    texts = []
    for i, s in enumerate(sources[:8], 1):
        texts.append(f"[{i}] {s.get('title','')}\n{s.get('snippet','')[:150]}")
    prompt = f"""Synthesize a concise research summary (3-5 key points) from these sources about "{topic}".

Sources:
{chr(10).join(texts)}

Summary (bullet points, no preamble):"""
    try:
        from ollama import AsyncClient
        client = AsyncClient()
        r = await client.chat(model=model, messages=[{"role": "user", "content": prompt}])
        return (r.get("message", {}).get("content") or "").strip()
    except Exception:
        return ""


def _derive_args_from_intent(intent: str, tool: str) -> Dict[str, Any]:
    """Derive minimal args when user leaves JSON empty. Routing picks tool; we infer defaults."""
    intent = (intent or "").strip() or "research"
    if tool == "collect_sources":
        return {"task": intent, "query": "", "max_results": 10, "min_quality_score": 0.5, "min_sources": 3}
    if tool == "schedule_event":
        return {"title": "Event", "date": "2025-02-14T10:00:00"}
    if tool == "summarize_sources":
        return {"topic": intent, "sources": []}
    if tool == "save_topic":
        return {"topic": intent, "sources": [], "persist": False}
    return {"task": intent}


DEFAULT_OLLAMA_MODELS = ["mistral", "llama3", "llama2"]


def _list_ollama_models() -> List[str]:
    """Return locally available Ollama model names via `ollama list`."""
    try:
        proc = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=True,
            timeout=4,
        )
    except Exception:
        return []

    models: List[str] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("NAME"):
            continue
        name = line.split()[0]
        if name and name not in models:
            models.append(name)
    return models


def _build_model_choices(include_auto: bool = False) -> List[str]:
    models = _list_ollama_models() or DEFAULT_OLLAMA_MODELS[:]
    if include_auto and "auto" not in models:
        return ["auto", *models]
    return models


def _default_model(choices: List[str], preferred: str = "mistral") -> str:
    if preferred in choices:
        return preferred
    return choices[0] if choices else preferred


async def run_source_collection(
    task: str,
    query: str,
    min_sources: int,
    min_quality: float,
    use_ollama: bool,
    model: str,
    use_cache: bool = False,
    paradigm: str = "react",
) -> tuple[str, str]:
    """Run source collection with quality filtering. Uses central registry."""
    toolbox = get_toolbox()
    router = get_router()
    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
    if use_ollama:
        llm_fn = make_adaptive_ollama_correction() if model == "auto" else partial(ollama_llm_correction, model=model)
    else:
        llm_fn = _mock_source_refinement

    raw_args = {
        "task": task,
        "query": query or task,
        "max_results": 10,
        "min_quality_score": min_quality,
        "min_sources": min_sources,
    }

    cache = get_correction_cache() if use_cache else None

    if paradigm == "direct":
        result = await wrapper.execute_direct("collect sources", raw_args)
    elif paradigm == "plan":
        async def _plan(i, a):
            if use_ollama:
                from neuro_symbolic import ollama_plan
                return await ollama_plan(i, a, model=model if model != "auto" else "mistral", tools=toolbox.list_tools())
            return [{"tool": "collect_sources", "args": a}]
        result = await wrapper.execute_with_plan("collect sources", raw_args, plan_callable=_plan, llm_correction_callable=llm_fn if use_ollama else None, per_step_react=use_ollama, correction_cache=cache)
    else:
        result = await wrapper.execute_with_react(
            natural_language_intent="collect sources",
            raw_arguments=raw_args,
            llm_correction_callable=llm_fn,
            max_retries=3,
            correction_cache=cache,
        )

    if result.get("status") == 200:
        data = result.get("data", {})
        sources = data.get("sources", [])
        lines = [f"### Found {len(sources)} high-quality sources\n"]
        for i, s in enumerate(sources, 1):
            lines.append(f"{i}. **[{s['domain']}]** [{s['title'][:50]}...]({s['url']})")
            lines.append(f"   Score: {s['quality_score']} ({', '.join(s.get('quality_reasons', []))})")
        # Add summary
        try:
            sum_res = await toolbox.execute_tool("summarize_sources", {"topic": task or "research", "sources": sources})
            if sum_res.get("status") == 200:
                lines.append("\n---\n### Summary\n\n" + sum_res.get("data", {}).get("summary", ""))
            else:
                lines.append("\n---\n### Summary\n\n*(summary failed)*")
        except Exception as e:
            lines.append(f"\n---\n### Summary\n\n*(error: {e})*")
        out = "\n".join(lines)
    else:
        out = f"❌ **Failed**\n\n`{result.get('error', result)}`"
    return out, str(result)


# --- Gradio UI ---

CUSTOM_CSS = """
/* Keep styling minimal to avoid fighting Gradio theme internals */
.gradio-container { 
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important; 
}
/* Primary buttons */
.gradio-container button[class*="primary"] { font-weight: 600 !important; }
"""

MODEL_CHOICES = _build_model_choices(include_auto=False)
MODEL_CHOICES_WITH_AUTO = _build_model_choices(include_auto=True)

with gr.Blocks(title="Neuro-Symbolic ReAct Agent") as app:
    gr.Markdown("""
    # Neuro-Symbolic ReAct Agent

    **Topic & Actions** → collect sources → run actions. **Run Task** → type any task, routing picks the tool automatically.
    """)

    with gr.Tabs():
        # --- Tab 1: Topic & Actions (primary workflow) ---
        with gr.TabItem("📋 Topic & Actions"):
            gr.Markdown("Enter a **topic**, collect sources (auto-summarizes). **Full workflow** does collect → summarize → save in one click.")
            topic_state = gr.State(value={"topic": "", "sources": []})

            with gr.Row():
                topic_in = gr.Textbox(
                    label="Topic",
                    placeholder="e.g. neuro-symbolic AI, climate policy, quantum computing",
                    scale=3,
                )
                collect_btn = gr.Button("Collect sources", variant="primary", scale=1)
                full_workflow_btn = gr.Button("⚡ Full workflow", variant="primary", scale=1)
            gr.Examples(
                examples=[["neuro-symbolic AI"], ["climate policy"], ["STORM LLM Wikipedia"], ["quantum computing"]],
                inputs=[topic_in],
                label="Examples",
            )
            topic_sources_out = gr.Markdown(label="Sources", value="*Collect sources to see results*")
            topic_summary_out = gr.Markdown(label="Summary", value="*Summary appears here after collecting*")

            with gr.Accordion("Options", open=False):
                with gr.Row():
                    use_ollama_topic = gr.Checkbox(label="Use Ollama (local LLM)", value=False)
                    model_topic = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value=_default_model(MODEL_CHOICES),
                        label="Model",
                    )
                    persist_topic = gr.Checkbox(label="Persist to file", value=False)
                    paradigm_topic = gr.Radio(choices=["react", "direct", "plan"], value="react", label="Execution")
            gr.Markdown("**Actions** (run after collecting):")
            with gr.Row():
                schedule_review_btn = gr.Button("📅 Schedule review")
                summarize_btn = gr.Button("📝 Summarize")
                summarize_save_btn = gr.Button("📝💾 Summarize & Save")
                save_topic_btn = gr.Button("💾 Save topic")
            topic_action_out = gr.Markdown(label="Action result", value="")

            async def _collect_for_topic_impl(topic: str, state: dict, use_ollama: bool, model: str, persist: bool, paradigm: str):
                topic = (topic or "").strip()
                if not topic:
                    return "Enter a topic first.", "", state
                prior_block = ""
                overlap = find_saved_overlap(topic)
                if overlap:
                    rec = overlap[-1]
                    prior_block = f"### Prior research (saved)\n\n{rec.get('summary', '(no summary)')}\n\n---\n\n"
                cached = _get_cached_sources(topic)
                if cached is not None:
                    sources = cached
                    lines = [f"### Found {len(cached)} sources *(cached)*\n"]
                else:
                    toolbox = get_toolbox()
                    router = get_router()
                    wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
                    raw_args = {"task": topic, "query": "", "max_results": 12, "min_quality_score": 0.5, "min_sources": 3}
                    llm_fn = make_adaptive_ollama_correction() if use_ollama and model == "auto" else partial(ollama_llm_correction, model=model) if use_ollama else _mock_source_refinement
                    if paradigm == "direct":
                        result = await wrapper.execute_direct("collect sources", raw_args)
                    elif paradigm == "plan":
                        async def _plan(i, a):
                            if use_ollama:
                                return await ollama_plan(i, a, model=model if model != "auto" else "mistral", tools=toolbox.list_tools())
                            return [{"tool": "collect_sources", "args": a}]
                        result = await wrapper.execute_with_plan("collect sources", raw_args, plan_callable=_plan, llm_correction_callable=llm_fn if use_ollama else None, per_step_react=use_ollama)
                    else:
                        result = await wrapper.execute_with_react("collect sources", raw_args, llm_correction_callable=llm_fn, max_retries=3, correction_cache=None)
                    if result.get("status") != 200:
                        return f"❌ {result.get('error', result.get('data', result))}", "", state
                    data = result.get("data", {})
                    sources = data.get("sources", [])
                    _set_cached_sources(topic, sources)
                    lines = [f"### Found {len(sources)} sources\n"]
                for i, s in enumerate(sources[:8], 1):
                    lines.append(f"{i}. **[{s.get('domain','')}]** [{s.get('title','')[:50]}...]({s.get('url','')})")
                sources_display = prior_block + "\n".join(lines)
                # Auto-summarize in separate component
                if use_ollama and sources:
                    summary = await _ollama_summarize(topic, sources, model)
                    summary_display = summary or "(no summary)"
                else:
                    res = await get_toolbox().execute_tool("summarize_sources", {"topic": topic, "sources": sources})
                    summary_display = res.get("data", {}).get("summary", "(no summary)") if res.get("status") == 200 else "(no summary)"
                new_state = {"topic": topic, "sources": sources}
                return sources_display, summary_display, new_state

            async def _collect_for_topic(topic: str, state: dict, use_ollama: bool, model: str, persist: bool, paradigm: str):
                return await _collect_for_topic_impl(topic, state, use_ollama, model, persist, paradigm)

            async def _full_workflow_impl(topic: str, state: dict, use_ollama: bool, model: str, persist: bool, paradigm: str):
                topic = (topic or "").strip()
                if not topic:
                    return "Enter a topic first.", "", state, ""
                # 1. Collect (with auto-summary, uses prior saved if overlap)
                src_disp, sum_disp, new_state = await _collect_for_topic_impl(topic, state, use_ollama, model, persist, paradigm)
                sources = new_state.get("sources", [])
                if not sources:
                    return "❌ No sources collected.", "", state, ""
                # 2. Save only if persist opted-in
                if not persist:
                    action_out = "✅ Done. Enable 'Persist to file' to save for later use."
                else:
                    res = await get_toolbox().execute_tool("save_topic", {"topic": topic, "sources": sources, "summary": sum_disp, "persist": True})
                    d = res.get("data", {}) if res.get("status") == 200 else {}
                    action_out = f"✅ Saved (id: {d.get('id')})\n*MD:* `{d.get('md_path', '')}`" if res.get("status") == 200 else f"❌ {res.get('data')}"
                return src_disp, sum_disp, new_state, action_out

            async def _full_workflow(topic: str, state: dict, use_ollama: bool, model: str, persist: bool, paradigm: str):
                return await _full_workflow_impl(topic, state, use_ollama, model, persist, paradigm)

            async def _run_action_impl(action: str, state: dict, use_ollama: bool, model: str, persist: bool):
                topic = (state or {}).get("topic", "")
                sources = (state or {}).get("sources", [])
                if not topic and action != "schedule":
                    return "Collect sources first, or enter a topic above."
                toolbox = get_toolbox()
                if action == "schedule":
                    from datetime import datetime, timedelta
                    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%dT10:00:00")
                    res = await toolbox.execute_tool(
                        "schedule_event",
                        {"title": f"Review: {topic}" if topic else "Review topic", "date": tomorrow}
                    )
                    if res.get("status") == 200:
                        d = res.get("data", {})
                        return f"✅ Scheduled: **{d.get('title')}** at `{d.get('date')}`"
                    return f"❌ {res.get('data', res)}"
                if action == "summarize":
                    if use_ollama and sources:
                        summary = await _ollama_summarize(topic or "Research", sources, model)
                        return f"### Summary (Ollama)\n\n{summary or '(no summary)'}"
                    res = await toolbox.execute_tool(
                        "summarize_sources",
                        {"topic": topic or "Research", "sources": sources}
                    )
                    if res.get("status") == 200:
                        return f"### Summary\n\n{res.get('data', {}).get('summary', '')}"
                    return f"❌ {res.get('data', res)}"
                if action == "summarize_save":
                    lines = []
                    summary_text = ""
                    if use_ollama and sources:
                        summary_text = await _ollama_summarize(topic or "Research", sources, model)
                        lines.append(f"### Summary (Ollama)\n\n{summary_text or '(no summary)'}")
                    else:
                        res = await toolbox.execute_tool("summarize_sources", {"topic": topic or "Research", "sources": sources})
                        summary_text = res.get("data", {}).get("summary", "") if res.get("status") == 200 else ""
                        lines.append(summary_text)
                    if persist:
                        res = await toolbox.execute_tool("save_topic", {"topic": topic or "Research", "sources": sources, "summary": summary_text, "persist": True})
                        if res.get("status") == 200:
                            d = res.get("data", {})
                            lines.append(f"\n✅ Saved **{d.get('topic')}** (id: {d.get('id')})")
                            if d.get("md_path"):
                                lines.append(f"*MD:* `{d.get('md_path')}`")
                    else:
                        lines.append("\n*Enable 'Persist to file' to save for later use.*")
                    return "\n\n".join(lines) if lines else "Done."
                if action == "save":
                    if not persist:
                        return "Enable 'Persist to file' to save topics for later use."
                    res = await toolbox.execute_tool(
                        "save_topic",
                        {"topic": topic or "Research", "sources": sources, "persist": True}
                    )
                    if res.get("status") == 200:
                        d = res.get("data", {})
                        out = f"✅ Saved topic **{d.get('topic')}** (id: {d.get('id')}, {d.get('source_count')} sources)"
                        if d.get("md_path"):
                            out += f"\n*MD:* `{d.get('md_path')}`"
                        return out
                    return f"❌ {res.get('data', res)}"
                return ""

            async def _run_action(action: str, state: dict, use_ollama: bool, model: str, persist: bool):
                return await _run_action_impl(action, state, use_ollama, model, persist)

            async def _schedule_action(state: dict, use_ollama: bool, model: str, persist: bool):
                return await _run_action("schedule", state, use_ollama, model, persist)

            async def _summarize_action(state: dict, use_ollama: bool, model: str, persist: bool):
                return await _run_action("summarize", state, use_ollama, model, persist)

            async def _summarize_save_action(state: dict, use_ollama: bool, model: str, persist: bool):
                return await _run_action("summarize_save", state, use_ollama, model, persist)

            async def _save_action(state: dict, use_ollama: bool, model: str, persist: bool):
                return await _run_action("save", state, use_ollama, model, persist)

            collect_btn.click(
                fn=_collect_for_topic,
                inputs=[topic_in, topic_state, use_ollama_topic, model_topic, persist_topic, paradigm_topic],
                outputs=[topic_sources_out, topic_summary_out, topic_state],
                show_progress="full",
            )
            full_workflow_btn.click(
                fn=_full_workflow,
                inputs=[topic_in, topic_state, use_ollama_topic, model_topic, persist_topic, paradigm_topic],
                outputs=[topic_sources_out, topic_summary_out, topic_state, topic_action_out],
                show_progress="full",
            )
            schedule_review_btn.click(
                fn=_schedule_action,
                inputs=[topic_state, use_ollama_topic, model_topic, persist_topic],
                outputs=[topic_action_out],
                show_progress="full",
            )
            summarize_btn.click(
                fn=_summarize_action,
                inputs=[topic_state, use_ollama_topic, model_topic, persist_topic],
                outputs=[topic_summary_out],
                show_progress="full",
            )
            summarize_save_btn.click(
                fn=_summarize_save_action,
                inputs=[topic_state, use_ollama_topic, model_topic, persist_topic],
                outputs=[topic_action_out],
                show_progress="full",
            )
            save_topic_btn.click(
                fn=_save_action,
                inputs=[topic_state, use_ollama_topic, model_topic, persist_topic],
                outputs=[topic_action_out],
                show_progress="full",
            )

        # --- Tab 2: Source Collection ---
        with gr.TabItem("📚 Source Collection"):
            gr.Markdown("Collect **high-quality sources** for a research task. Uses heuristic quality scoring (.gov, .edu, arxiv, etc.). ReAct refines the query if too few pass.")
            with gr.Row():
                with gr.Column(scale=2):
                    task_in = gr.Textbox(
                        label="Research task",
                        placeholder="e.g. neuro-symbolic AI architectures",
                    )
                    query_in = gr.Textbox(
                        label="Search query (optional)",
                        placeholder="Leave empty to use task",
                    )
                with gr.Column(scale=1):
                    min_sources = gr.Slider(1, 10, value=3, step=1, label="Min sources")
                    min_quality = gr.Slider(0.0, 1.0, value=0.5, step=0.1, label="Min quality score")
            with gr.Accordion("Options", open=False):
                with gr.Row():
                    use_ollama_src = gr.Checkbox(label="Use Ollama (local LLM)", value=False)
                    use_cache_src = gr.Checkbox(label="Use correction cache", value=False)
                    paradigm_src = gr.Radio(choices=["react", "direct", "plan"], value="react", label="Execution")
                    model_src = gr.Dropdown(
                        choices=MODEL_CHOICES_WITH_AUTO,
                        value="auto" if "auto" in MODEL_CHOICES_WITH_AUTO else _default_model(MODEL_CHOICES_WITH_AUTO),
                        label="Model",
                    )
            run_src_btn = gr.Button("Collect Sources", variant="primary")
            gr.Examples(
                examples=[
                    ["neuro-symbolic AI architectures", ""],
                    ["STORM LLM Wikipedia writing", ""],
                    ["climate policy renewable energy", ""],
                ],
                inputs=[task_in, query_in],
                label="Examples",
            )
            src_out = gr.Markdown(label="Sources")
            with gr.Accordion("Raw response (click to expand)", open=False):
                src_json = gr.Code(label="Raw", language="json")

            async def _run_sources(task, query, ms, mq, ollama, model, cache, paradigm):
                return await run_source_collection(
                    task or "research",
                    query,
                    int(ms),
                    float(mq),
                    ollama,
                    model,
                    use_cache=cache,
                    paradigm=paradigm,
                )

            run_src_btn.click(
                fn=_run_sources,
                inputs=[task_in, query_in, min_sources, min_quality, use_ollama_src, model_src, use_cache_src, paradigm_src],
                outputs=[src_out, src_json],
                show_progress="full",
            )

        # --- Tab 3: Run Task (dynamic routing + ReAct) ---
        with gr.TabItem("🎯 Run Task"):
            gr.Markdown(
                "**Task-based routing.** Type any task → router picks the tool automatically. "
                "Empty args? We infer from task (e.g. `research X` → collect_sources). **ReAct** self-corrects on failure (Ollama required)."
            )
            with gr.Row():
                intent_in = gr.Textbox(
                    label="Task or intent",
                    placeholder="e.g. research neuro-symbolic AI, schedule meeting, collect sources",
                    value="research neuro-symbolic AI",
                )
                args_in = gr.Textbox(
                    label="Arguments (JSON, optional)",
                    placeholder='Empty → inferred from task. Schedule: {"title": "Sync", "date": "2025-02-14T10:00:00"}',
                    value="",
                    lines=3,
                )
            with gr.Accordion("Options", open=False):
                with gr.Row():
                    use_ollama_intent = gr.Checkbox(label="Use Ollama (required for ReAct correction)", value=True)
                    routing_mode = gr.Radio(choices=["semantic", "hybrid", "llm"], value="semantic", label="Routing")
                    paradigm_intent = gr.Radio(choices=["react", "direct", "plan"], value="react", label="Execution")
                    use_cache_intent = gr.Checkbox(label="Use correction cache", value=False)
                    model_intent = gr.Dropdown(
                        choices=MODEL_CHOICES_WITH_AUTO,
                        value="auto" if "auto" in MODEL_CHOICES_WITH_AUTO else _default_model(MODEL_CHOICES_WITH_AUTO),
                        label="Model",
                    )
                    reload_btn = gr.Button("🔄 Reload tools", variant="secondary")
            run_intent_btn = gr.Button("Run", variant="primary")
            gr.Examples(
                examples=[
                    ["research neuro-symbolic AI", ""],
                    ["schedule meeting", '{"title": "Team sync", "date": "Feb 14, 2025"}'],
                    ["collect sources for climate policy", '{"task": "climate policy", "query": "renewable energy"}'],
                ],
                inputs=[intent_in, args_in],
                label="Examples",
            )
            intent_out = gr.Markdown(label="Result")
            with gr.Accordion("Raw response (click to expand)", open=False):
                intent_json = gr.Code(label="Raw", language="json")
            def _tools_status():
                tools = list_registered_tools()
                router = get_router()
                semantic = "✅ Semantic" if getattr(router, "using_semantic", False) else "Jaccard fallback"
                return f"**{semantic}** · Tools: {', '.join(tools)}"
            tools_list = gr.Markdown(label="Router", value=_tools_status())

            def _get_router(mode: str):
                if mode == "llm":
                    return get_llm_router()
                if mode == "hybrid":
                    return get_hybrid_router()
                return get_router()

            async def _run_intent(intent, args_json, ollama, routing_mode, model, cache, paradigm):
                json_warning = ""
                try:
                    raw_args = json.loads(args_json) if args_json.strip() else {}
                except json.JSONDecodeError as e:
                    raw_args = {}
                    json_warning = f"⚠️ **Invalid JSON** ({e}); inferring from task.\n\n"
                # No mocks: use Ollama for correction or _no_correction (raises with clear message)
                if ollama:
                    llm_fn = make_adaptive_ollama_correction() if model == "auto" else partial(ollama_llm_correction, model=model)
                else:
                    llm_fn = _no_correction
                # Infer args from intent when empty
                if not raw_args:
                    router = _get_router(routing_mode)
                    tool = router.route(intent or "research")
                    raw_args = _derive_args_from_intent(intent or "research", tool)
                return await _execute_intent(intent, raw_args, llm_fn, cache, routing_mode, json_warning, paradigm, ollama, model)

            async def _simple_plan(intent: str, raw_args: dict) -> list:
                """Single-step plan when Ollama not used: route intent to one tool."""
                router = _get_router("semantic")
                tool = router.route(intent or "schedule meeting")
                return [{"tool": tool, "args": raw_args or {}}]

            async def _execute_intent(intent: str, raw_args: dict, llm_fn, use_cache: bool, routing_mode: str, json_warning: str, paradigm: str, use_ollama: bool, model: str):
                toolbox = get_toolbox()
                router = _get_router(routing_mode)
                wrapper = NeuroSymbolicWrapper(toolbox=toolbox, router=router)
                cache = get_correction_cache() if use_cache else None
                nl_intent = intent or "research"
                if not raw_args:
                    tool = router.route(nl_intent)
                    raw_args = _derive_args_from_intent(nl_intent, tool)

                if paradigm == "direct":
                    result = await wrapper.execute_direct(nl_intent, raw_args)
                elif paradigm == "plan":
                    async def plan_fn(i, a):
                        if use_ollama:
                            return await ollama_plan(i, a, model=model if model != "auto" else "mistral", tools=toolbox.list_tools())
                        return await _simple_plan(i, a)
                    result = await wrapper.execute_with_plan(
                        nl_intent, raw_args,
                        plan_callable=plan_fn,
                        llm_correction_callable=llm_fn if use_ollama else None,
                        per_step_react=use_ollama,
                        correction_cache=cache,
                    )
                else:
                    result = await wrapper.execute_with_react(
                        natural_language_intent=nl_intent,
                        raw_arguments=raw_args,
                        llm_correction_callable=llm_fn,
                        max_retries=3,
                        correction_cache=cache,
                    )
                routed_tool = result.get("routed_tool", "")
                route_src = result.get("route_source", "semantic")
                route_conf = result.get("route_confidence")
                parad = result.get("paradigm", "")
                route_line = f"\n\n*Routed to `{routed_tool}`*" if routed_tool else ""
                if route_conf is not None:
                    route_line += f" (confidence {route_conf:.2f}, {route_src})"
                elif route_src and route_src != "semantic":
                    route_line += f" ({route_src})"
                if result.get("status") == 200:
                    data = result.get("data", {})
                    if parad:
                        route_line = (route_line or "\n\n") + f" *[{parad}]*"
                    if "sources" in data:
                        sources = data["sources"]
                        lines = [f"### {len(sources)} sources\n"]
                        for s in sources[:5]:
                            lines.append(f"- [{s['domain']}] {s['title'][:50]}...")
                        # Add summary for collect intent
                        try:
                            sum_res = await toolbox.execute_tool("summarize_sources", {"topic": raw_args.get("task", "research"), "sources": sources})
                            if sum_res.get("status") == 200:
                                lines.append("\n---\n### Summary\n\n" + sum_res.get("data", {}).get("summary", ""))
                        except Exception:
                            pass
                        return json_warning + "\n".join(lines) + route_line, str(result)
                    if "summary" in data:
                        return json_warning + f"### Summary\n\n{data.get('summary', '')}" + route_line, str(result)
                    return json_warning + f"✅ **{data.get('title', data)}**" + route_line, str(result)
                return json_warning + f"❌ {result.get('error', result)}" + route_line, str(result)

            def _reload():
                rebuild_registry()
                return _tools_status()

            run_intent_btn.click(
                fn=_run_intent,
                inputs=[intent_in, args_in, use_ollama_intent, routing_mode, model_intent, use_cache_intent, paradigm_intent],
                outputs=[intent_out, intent_json],
                show_progress="full",
            )
            reload_btn.click(fn=_reload, outputs=[tools_list])

        # --- Tab 4: Help ---
        with gr.TabItem("❓ Help"):
            gr.Markdown("""
            ## Quick Start
            - **Topic & Actions**: Enter a topic → Collect sources → Run actions (Schedule, Summarize, Save).
            - **Full workflow**: One-click collect + summarize + save.
            - **Run Task**: Type any task; routing **automatically picks the tool**. Empty args → inferred from task.
            - **ReAct** self-correction on failure (Ollama required).

            ## Adding New Tools
            - Add module in `neuro_symbolic/tools/<name>.py` with `register(box)`.
            - Add to `config/tools_manifest.json` in `tools` array and `aliases`.

            ## Routing
            - **Semantic**: Fast, intent → tool mapping.
            - **Hybrid**: Semantic first, LLM fallback when confidence < 0.80.
            - **LLM**: Always use Ollama for routing.

            ## Tips
            - Sources are cached 2 min. Collect same topic again to use cache.
            - Use `Correction cache` to skip LLM on repeated errors.
            - Raw responses are in collapsible panels.
            """)
            gr.Markdown("*Docs: README.md, docs/ASSESSMENT_UI_UX_HEURISTICS.md*")

        # --- Tab 5: Settings ---
        with gr.TabItem("⚙️ Settings"):
            gr.Markdown("Cache stats and observability.")

            def _cache_stats():
                cache = get_correction_cache()
                s = cache.stats()
                lines = [f"**Total entries:** {s['total']}", f"**By tool:** {s.get('by_tool', {})}"]
                return "\n".join(lines)

            cache_stats_out = gr.Markdown(label="Correction cache", value=_cache_stats())
            refresh_btn = gr.Button("🔄 Refresh stats", variant="secondary")
            refresh_btn.click(fn=_cache_stats, outputs=[cache_stats_out])

    gr.Markdown("---\n*Dynamic registry · Tools from manifest · ReAct recovery*")


if __name__ == "__main__":
    import os
    server = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    app.queue()
    app.launch(
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="slate",
            neutral_hue="slate",
            text_size="lg",
            spacing_size="lg",
            radius_size="md",
            font=gr.themes.GoogleFont("Inter"),
        ),
        css=CUSTOM_CSS,
        server_name=server,
    )
