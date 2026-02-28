"""
NeuroSymbolicWrapper: Routing, coercion, and multiple execution paradigms.
Paradigms: ReAct (retry + LLM correction), Direct (no retry), Plan (LLM plans multi-step first).
"""

import json
import re
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from .correction_cache import CorrectionCache
    from .memory import SessionMemory

from .toolbox import Toolbox

if TYPE_CHECKING:
    from .router import IntentRouter

ExecutionParadigm = Literal["react", "direct", "plan"]
PlanStep = Dict[str, Any]  # {"tool": str, "args": dict}
LLMPlanCallable = Callable[[str, Dict[str, Any]], Awaitable[List[PlanStep]]]


class FailureEvaluator(Protocol):
    """Protocol for custom success/failure evaluation of tool results."""

    def __call__(self, result: Dict[str, Any]) -> bool:
        """Return True if result indicates failure."""
        ...


def default_failure_evaluator(result: Dict[str, Any]) -> bool:
    """Treat HTTP-like status >= 400 as failure."""
    status = result.get("status", 200)
    return status >= 400


def extract_json_from_llm_output(text: str) -> Dict[str, Any]:
    """
    Extract JSON from LLM output that may be wrapped in markdown or prose.
    """
    # Try markdown code block first
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try raw JSON object
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract valid JSON from LLM output: {text[:200]}...")


LLMCorrectionCallable = Callable[[str], Awaitable[Dict[str, Any]]]


# Patterns that indicate non-recoverable errors (LLM cannot fix via argument correction)
NON_RECOVERABLE_PATTERNS = (
    "401", "unauthorized",
    "403", "forbidden",
    "429", "too many requests", "rate limit",
)


def _is_non_recoverable(error_str: str) -> bool:
    """Deterministic check: if True, skip ReAct retry."""
    lower = error_str.lower()
    return any(p in lower for p in NON_RECOVERABLE_PATTERNS)


class NeuroSymbolicWrapper:
    """
    Neuro-Symbolic orchestration: ML routing + semantic coercion + symbolic execution + ReAct recovery.
    Determinism: Execution path is deterministic. LLM only proposes corrected arguments on validation failure.
    """

    def __init__(
        self,
        toolbox: Toolbox,
        intent_to_tool_map: Optional[Dict[str, str]] = None,
        failure_evaluator: Optional[FailureEvaluator] = None,
        strict_routing: bool = True,
        router: Optional["IntentRouter"] = None,
    ):
        self.toolbox = toolbox
        self.intent_to_tool_map = intent_to_tool_map or {}
        self.failure_evaluator = failure_evaluator or default_failure_evaluator
        self.strict_routing = strict_routing
        self.router = router

    def route_intent(self, natural_language_intent: str) -> str:
        """
        Map natural language intent to tool name (sync).
        Uses IntentRouter if provided (fast, semantic); else intent_to_tool_map.
        """
        if self.router is not None:
            return self.router.route(natural_language_intent)
        tool = self.intent_to_tool_map.get(natural_language_intent)
        if tool and self.toolbox.get_tool(tool):
            return tool
        if self.strict_routing:
            raise ValueError(
                f"No tool mapped for intent '{natural_language_intent}'. "
                f"Known intents: {list(self.intent_to_tool_map.keys())}"
            )
        tools = self.toolbox.list_tools()
        return tools[0] if tools else ""

    async def _route_intent_async(self, natural_language_intent: str) -> str:
        """Async routing: uses route_async if router supports it, else sync route."""
        if self.router is not None and hasattr(self.router, "route_async"):
            return await self.router.route_async(natural_language_intent)
        return self.route_intent(natural_language_intent)

    def coerce_arguments(self, tool_name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
        """
        Step 2: Semantic coercion. Converts raw arguments toward schema compliance.
        In production, an LLM could parse natural language into structured args.
        """
        tool = self.toolbox.get_tool(tool_name)
        if not tool:
            return raw_args

        coerced = {}
        for key, value in raw_args.items():
            if key in tool.schema.model_fields:
                coerced[key] = value
        return coerced

    async def execute_with_react(
        self,
        natural_language_intent: str,
        raw_arguments: Dict[str, Any],
        llm_correction_callable: LLMCorrectionCallable,
        max_retries: int = 3,
        memory: Optional["SessionMemory"] = None,
        observer: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        correction_cache: Optional["CorrectionCache"] = None,
    ) -> Dict[str, Any]:
        """
        Step 4: The ReAct Loop. Intercepts symbolic failures and uses an LLM to self-correct.

        :param natural_language_intent: User intent (e.g., "schedule meeting")
        :param raw_arguments: Initial arguments from upstream (e.g., NL parser)
        :param llm_correction_callable: Async function that calls the LLM with a reflection prompt
                                        and returns corrected JSON arguments
        :param max_retries: Hard limit to prevent runaway inference
        :param memory: Optional session memory for multi-turn context
        :param observer: Optional callback(event, data) for observability.
                         Use neuro_symbolic.structured_logger.get_default_observer() for JSON lines.
        :param correction_cache: Optional cache to avoid LLM when we've seen (tool, error, args) before
        """
        current_args = dict(raw_arguments)
        last_llm_correction: Optional[tuple[str, str, Dict, Dict]] = None  # (tool, error, failed_args, corrected)

        def emit(event: str, **data: Any) -> None:
            if observer:
                observer(event, data)

        for attempt in range(1, max_retries + 1):
            try:
                emit("react_attempt", attempt=attempt, max_retries=max_retries, intent=natural_language_intent)
                print(f"\n🔄 [ReAct] Attempt {attempt}/{max_retries} for intent: '{natural_language_intent}'")

                # 1. ML Routing & Semantic Coercion
                target_tool = await self._route_intent_async(natural_language_intent)
                clean_arguments = self.coerce_arguments(target_tool, current_args)

                # 2. Symbolic Execution
                result = await self.toolbox.execute_tool(target_tool, clean_arguments)

                # 3. Evaluate Environmental Feedback (configurable)
                if self.failure_evaluator(result):
                    error_msg = result.get("data", "Unknown API Error")
                    raise ValueError(f"API Error {result.get('status')}: {error_msg}")

                emit("react_success", attempt=attempt, tool=target_tool)
                print(f"✅ [ReAct] Execution successful on attempt {attempt}.")
                if memory:
                    memory.add_tool_call(target_tool, natural_language_intent, clean_arguments, result, attempt)
                if correction_cache and last_llm_correction:
                    tool, err, failed_args, corrected = last_llm_correction
                    correction_cache.add(tool, err, failed_args, corrected)
                # Add routing metadata for observability
                out = dict(result)
                out["routed_tool"] = target_tool
                if self.router and hasattr(self.router, "last_route_info") and self.router.last_route_info():
                    tool_name, conf, used_llm = self.router.last_route_info()
                    out["route_confidence"] = conf
                    out["route_source"] = "llm" if used_llm else "semantic"
                return out

            except Exception as e:
                print(f"❌ [ReAct] Execution failed: {str(e)}")

                if attempt == max_retries:
                    print("🛑 [ReAct] Max retries reached. Halting execution.")
                    fail = {"status": "failed", "error": str(e)}
                    if self.router and hasattr(self.router, "last_route_info") and self.router.last_route_info():
                        tn, conf, used_llm = self.router.last_route_info()
                        fail["routed_tool"] = tn
                        fail["route_source"] = "llm" if used_llm else "semantic"
                    return fail

                # Short-circuit: non-recoverable errors (auth, rate limit) cannot be fixed by arg correction
                if _is_non_recoverable(str(e)):
                    print("🛑 [ReAct] Non-recoverable error; skipping retry.")
                    fail = {"status": "failed", "error": str(e)}
                    if self.router and hasattr(self.router, "last_route_info") and self.router.last_route_info():
                        tn, conf, used_llm = self.router.last_route_info()
                        fail["routed_tool"] = tn
                    return fail

                # 4. Neural Self-Correction (check cache first, then LLM)
                target_tool = await self._route_intent_async(natural_language_intent)
                cached = correction_cache.get(target_tool, str(e), current_args) if correction_cache else None
                if cached is not None:
                    current_args = cached
                    emit("react_cache_hit", tool=target_tool)
                    print("📦 [ReAct] Cache hit; using cached correction.")
                    continue

                print("🧠 [ReAct] Initiating Neural Self-Correction...")

                reflection_prompt = f"""
You previously attempted to execute the tool for intent: '{natural_language_intent}'.
The arguments you provided were: {json.dumps(current_args)}

The execution failed with the following error:
{str(e)}

Analyze the error, correct the arguments to satisfy the constraints, and output ONLY the corrected JSON arguments (no prose, no explanation).
"""
                if memory:
                    context = memory.get_recent_context()
                    if context:
                        reflection_prompt = f"{context}\n\n{reflection_prompt}"

                emit("react_correction_start")
                failed_args = dict(current_args)
                try:
                    llm_response = await llm_correction_callable(reflection_prompt)
                    if isinstance(llm_response, str):
                        current_args = extract_json_from_llm_output(llm_response)
                    elif isinstance(llm_response, dict):
                        current_args = llm_response
                    else:
                        raise ValueError(f"LLM returned unexpected type: {type(llm_response)}")
                    last_llm_correction = (target_tool, str(e), failed_args, dict(current_args))
                    emit("react_correction_applied", corrected_args=current_args)
                except Exception as llm_e:
                    emit("react_correction_failed", error=str(llm_e))
                    print(f"⚠️ [ReAct] LLM Correction failed: {llm_e}")
                    return {"status": "failed", "error": str(e), "llm_error": str(llm_e)}

        # Fallback (should not reach here with correct loop logic)
        return {"status": "failed", "error": "Max retries exhausted"}

    async def execute_direct(
        self,
        natural_language_intent: str,
        raw_arguments: Dict[str, Any],
        observer: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Direct execution: single attempt, no retry. Fail fast on validation error.
        Use when args are trusted or when retry/correction is not desired.
        """
        def emit(event: str, **data: Any) -> None:
            if observer:
                observer(event, data)

        emit("direct_attempt", intent=natural_language_intent)
        target_tool = await self._route_intent_async(natural_language_intent)
        clean_arguments = self.coerce_arguments(target_tool, raw_arguments)
        result = await self.toolbox.execute_tool(target_tool, clean_arguments)

        out = dict(result)
        out["routed_tool"] = target_tool
        out["paradigm"] = "direct"
        if self.router and hasattr(self.router, "last_route_info") and self.router.last_route_info():
            tn, conf, used_llm = self.router.last_route_info()
            out["route_confidence"] = conf
            out["route_source"] = "llm" if used_llm else "semantic"
        return out

    async def execute_with_plan(
        self,
        natural_language_intent: str,
        raw_arguments: Dict[str, Any],
        plan_callable: LLMPlanCallable,
        llm_correction_callable: Optional[LLMCorrectionCallable] = None,
        per_step_react: bool = True,
        correction_cache: Optional["CorrectionCache"] = None,
        observer: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Plan-first execution: LLM plans steps, then we execute each.
        Per-step execution uses ReAct by default (or Direct if per_step_react=False).
        """
        def emit(event: str, **data: Any) -> None:
            if observer:
                observer(event, data)

        emit("plan_start", intent=natural_language_intent)
        steps = await plan_callable(natural_language_intent, raw_arguments)
        if not steps or not isinstance(steps, list):
            return {"status": "failed", "error": "Plan returned no steps", "paradigm": "plan"}

        results: List[Dict[str, Any]] = []
        last_result: Dict[str, Any] = {}
        tools = [t for t in self.toolbox.list_tools()]

        for i, step in enumerate(steps):
            tool = step.get("tool", "").strip()
            args = step.get("args", step.get("arguments", {}))
            if not tool or tool not in tools:
                return {
                    "status": "failed",
                    "error": f"Unknown tool '{tool}' in plan step {i+1}",
                    "paradigm": "plan",
                    "steps_completed": i,
                    "results": results,
                }
            emit("plan_step_start", step=i, tool=tool)
            if per_step_react and llm_correction_callable:
                last_result = await self.execute_with_react(
                    natural_language_intent=tool,
                    raw_arguments=args,
                    llm_correction_callable=llm_correction_callable,
                    max_retries=2,
                    correction_cache=correction_cache,
                    observer=observer,
                )
            else:
                last_result = await self.execute_direct(
                    natural_language_intent=tool,
                    raw_arguments=args,
                    observer=observer,
                )
            results.append(last_result)
            if self.failure_evaluator(last_result):
                return {
                    "status": "failed",
                    "error": last_result.get("error", last_result.get("data", "Step failed")),
                    "paradigm": "plan",
                    "steps_completed": i + 1,
                    "results": results,
                }

        out = dict(last_result)
        out["paradigm"] = "plan"
        out["plan_results"] = results
        out["steps_completed"] = len(results)
        return out

    async def execute(
        self,
        natural_language_intent: str,
        raw_arguments: Dict[str, Any],
        paradigm: ExecutionParadigm = "react",
        *,
        llm_correction_callable: Optional[LLMCorrectionCallable] = None,
        plan_callable: Optional[LLMPlanCallable] = None,
        max_retries: int = 3,
        per_step_react: bool = True,
        memory: Optional["SessionMemory"] = None,
        correction_cache: Optional["CorrectionCache"] = None,
        observer: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """
        Unified execute: dispatches to ReAct, Direct, or Plan based on paradigm.
        """
        if paradigm == "direct":
            return await self.execute_direct(
                natural_language_intent,
                raw_arguments,
                observer=observer,
            )
        if paradigm == "plan":
            if not plan_callable:
                return {"status": "failed", "error": "plan_callable required for plan paradigm"}
            return await self.execute_with_plan(
                natural_language_intent,
                raw_arguments,
                plan_callable=plan_callable,
                llm_correction_callable=llm_correction_callable,
                per_step_react=per_step_react,
                correction_cache=correction_cache,
                observer=observer,
            )
        # react (default)
        if not llm_correction_callable:
            return {"status": "failed", "error": "llm_correction_callable required for react paradigm"}
        return await self.execute_with_react(
            natural_language_intent=natural_language_intent,
            raw_arguments=raw_arguments,
            llm_correction_callable=llm_correction_callable,
            max_retries=max_retries,
            memory=memory,
            observer=observer,
            correction_cache=correction_cache,
        )
