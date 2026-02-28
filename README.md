# Neuro-Symbolic ReAct Agent

A local-first neuro-symbolic app that combines deterministic tools with optional LLM-assisted recovery.

It includes:
- Tool routing (`semantic`, `hybrid`, `llm`)
- Pydantic-backed argument validation
- ReAct-style retry/correction loop
- Source collection + summarization workflows
- Gradio UI for running tasks and actions

## Project Structure

```text
p2p_v4/
├── app.py                      # Main Gradio UI entrypoint
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Container image definition
├── config/
│   └── tools_manifest.json     # Dynamic tool registration + aliases
├── neuro_symbolic/             # Core framework and runtime modules
│   ├── wrapper.py              # Main execution orchestration
│   ├── tool_registry.py        # Toolbox + router wiring helpers
│   ├── toolbox.py              # Tool registration and execution
│   ├── router.py               # Base symbolic router
│   ├── semantic_router.py      # Semantic route selection
│   ├── hybrid_router.py        # Semantic + LLM fallback routing
│   ├── llm_router.py           # LLM-based routing
│   ├── ollama_correction.py    # Ollama correction/planning helpers
│   ├── correction_cache.py     # ReAct correction caching
│   ├── memory.py               # Memory primitives
│   ├── observability.py        # Event hooks and tracing utilities
│   └── tools/                  # Concrete tools (collect/summarize/save/schedule)
└── scripts/                    # Validation, health-check, and evaluation scripts
```

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the App

```bash
python app.py
```

Open: `http://127.0.0.1:7860`

## How To Use

### 1) Topic & Actions
- Enter a topic
- Click **Collect sources**
- Use actions like **Summarize**, **Save topic**, or **Schedule review**

### 2) Source Collection
- Provide task/query + quality thresholds
- Choose execution mode: `react`, `direct`, or `plan`
- Inspect raw response in the expandable panel

### 3) Run Task
- Enter free-form intent (e.g. "research neuro-symbolic AI")
- Optionally pass JSON args
- Let router choose the tool and execute

## Ollama Integration

- Ollama is optional but recommended for ReAct self-correction and plan generation.
- Model dropdowns load dynamically from local models (`ollama list`) on app startup.
- If Ollama is unavailable, the app falls back to default model names for UI compatibility.

## Key Scripts

- `scripts/health_check.py` - quick service/runtime checks
- `scripts/validate_ui.py` - UI validation helpers
- `scripts/validate_e2e.py` - end-to-end validation flow
- `scripts/validate_tools.py` - tool registration and behavior checks

## Design Principle

Keep changes aligned with **benefit vs complexity**:
- Prefer simple explicit solutions
- Avoid adding complexity without clear user/operator value
