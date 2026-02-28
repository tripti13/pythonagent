"""
Smart model selection: choose the best Ollama model for the task.
Deterministic, rule-based. No LLM calls to select the model.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

# Task-type signals for model selection
SIMPLE_VALIDATION = ("date", "format", "iso8601", "required", "field required", "type error")
REASONING_HEAVY = ("schema", "mapping", "userId", "username", "correct the arguments", "constraints")
CODE_RELATED = ("syntax", "code", "filetype", "script", "function")
SOURCE_RESEARCH = ("collect_sources", "find sources", "research", "query", "min_sources")


@dataclass
class TaskContext:
    """Context available when selecting a model."""

    intent: str = ""
    tool_name: str = ""
    error_message: str = ""
    attempt: int = 1


def list_ollama_models(host: str = "http://localhost:11434") -> List[str]:
    """List models available in Ollama. Returns model names (excludes embed models)."""
    try:
        from ollama import Client
        resp = Client(host=host).list()
        models = getattr(resp, "models", resp.get("models", []) if isinstance(resp, dict) else [])
        names = []
        for m in models:
            name = getattr(m, "model", m.get("model", m.get("name", "")))
            if name and "embed" not in name.lower():
                names.append(name)
        return names
    except Exception:
        return []


def _normalize_model_name(name: str) -> str:
    """ollama list returns 'llama3:latest'; we may want 'llama3' for matching."""
    return name.split(":")[0].lower()


def select_model(
    context: TaskContext,
    available_models: Optional[List[str]] = None,
    *,
    default: str = "llama3",
    host: str = "http://localhost:11434",
    fallback_order: tuple[str, ...] = ("mistral", "llama3", "llama2", "codellama"),
) -> str:
    """
    Select the best model for the task. Deterministic, rule-based.

    :param context: Intent, tool, error message
    :param available_models: If None, fetches from Ollama
    :param default: Model when no specific rule matches
    :param fallback_order: Try these if preferred model not available
    """
    available = available_models or list_ollama_models(host)
    norm_available = {_normalize_model_name(m): m for m in available}
    err_lower = context.error_message.lower()
    intent_lower = context.intent.lower()
    tool_lower = context.tool_name.lower()
    combined = f"{err_lower} {intent_lower} {tool_lower}"

    # Rule 1: Code-related errors → codellama
    if any(p in combined for p in CODE_RELATED):
        for candidate in ("codellama", "deepseek-coder"):
            if _normalize_model_name(candidate) in norm_available:
                return norm_available[_normalize_model_name(candidate)]
        # codellama has :7b etc.; normalize strips tag
        for name in available:
            if "codellama" in name.lower() or "coder" in name.lower():
                return name

    # Rule 2: Source/research tool → mistral (better reasoning for query refinement)
    if any(p in combined for p in SOURCE_RESEARCH):
        for candidate in ("mistral", "llama3", "qwen"):
            key = _normalize_model_name(candidate)
            if key in norm_available:
                return norm_available[key]
        for name in available:
            if "mistral" in name.lower():
                return name

    # Rule 3: Complex schema/reasoning → mistral
    if any(p in combined for p in REASONING_HEAVY):
        for candidate in ("mistral", "llama3"):
            key = _normalize_model_name(candidate)
            if key in norm_available:
                return norm_available[key]

    # Rule 4: Simple validation → small/fast model (llama3, llama2)
    if any(p in combined for p in SIMPLE_VALIDATION):
        for candidate in ("llama3", "llama2", "mistral"):
            key = _normalize_model_name(candidate)
            if key in norm_available:
                return norm_available[key]

    # Rule 5: Retry with larger model on 2nd+ attempt
    if context.attempt >= 2:
        for candidate in ("mistral", "llama3"):
            key = _normalize_model_name(candidate)
            if key in norm_available:
                return norm_available[key]

    # Default: first available from fallback_order, or explicit default
    for candidate in fallback_order:
        key = _normalize_model_name(candidate)
        if key in norm_available:
            return norm_available[key]
    if available:
        return available[0]
    return default


def make_adaptive_ollama_correction(
    *,
    host: str = "http://localhost:11434",
):
    """
    Create an adaptive llm_correction_callable that auto-selects the best Ollama model.
    Parses intent and error from the reflection prompt; selects model by rules.
    """

    from .ollama_correction import ollama_llm_correction

    async def adaptive(prompt: str) -> dict:
        intent = ""
        error_msg = prompt
        m = re.search(r"intent: '([^']*)'", prompt)
        if m:
            intent = m.group(1)
        err_match = re.search(
            r"The execution failed with the following error:\s*(.+?)(?:\n\n|$)",
            prompt,
            re.DOTALL,
        )
        if err_match:
            error_msg = err_match.group(1).strip()
        ctx = TaskContext(intent=intent, error_message=error_msg)
        model = select_model(ctx, host=host)
        return await ollama_llm_correction(prompt, model=model, host=host)

    return adaptive
