"""
Ollama-backed LLM correction for the ReAct recovery loop.
Uses your local Ollama instance for semantic error analysis and argument correction.
Also provides ollama_plan for plan-first paradigm.
"""

import json
import re
from typing import Any, Dict, List

from .wrapper import extract_json_from_llm_output


def _extract_plan_steps(text: str) -> List[Dict[str, Any]]:
    """Extract JSON array of plan steps from LLM output."""
    # Try markdown block first
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            parsed = json.loads(match.group(1).strip())
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            pass
    # Try raw JSON array
    match = re.search(r"\[\s*\{[\s\S]*\}\s*\]", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return []


async def ollama_plan(
    intent: str,
    raw_args: Dict[str, Any],
    *,
    model: str = "mistral",
    tools: List[str] | None = None,
    host: str = "http://localhost:11434",
) -> List[Dict[str, Any]]:
    """
    Ask Ollama to plan steps for the given intent. Returns list of {tool, args}.
    """
    from ollama import AsyncClient

    tool_list = tools or ["schedule_event", "collect_sources", "summarize_sources", "save_topic"]
    prompt = f"""Given the user intent and arguments, output a JSON array of execution steps.
Each step: {{"tool": "<tool_name>", "args": {{...}}}}.

Intent: {intent}
Arguments: {json.dumps(raw_args)}
Available tools: {", ".join(tool_list)}

Output ONLY a JSON array. Example:
[{{"tool": "collect_sources", "args": {{"task": "AI", "query": ""}}}}, {{"tool": "summarize_sources", "args": {{"topic": "AI", "sources": []}}}}]

Steps:"""

    client = AsyncClient(host=host)
    response = await client.chat(model=model, messages=[{"role": "user", "content": prompt}])
    content = (response.get("message", {}).get("content") or "").strip()
    steps = _extract_plan_steps(content)
    return steps if isinstance(steps, list) else []


async def ollama_llm_correction(
    reflection_prompt: str,
    *,
    model: str = "llama3",
    host: str = "http://localhost:11434",
) -> Dict[str, Any]:
    """
    Call Ollama with the reflection prompt; extract corrected JSON from the response.

    :param reflection_prompt: The error analysis prompt (from ReAct loop)
    :param model: Ollama model name (e.g. llama3.2, mistral, qwen2.5:7b)
    :param host: Ollama API base URL
    :returns: Corrected arguments as a dict
    """
    from ollama import AsyncClient

    client = AsyncClient(host=host)
    response = await client.chat(
        model=model,
        messages=[{"role": "user", "content": reflection_prompt}],
    )
    content = response["message"]["content"].strip()
    return extract_json_from_llm_output(content)
