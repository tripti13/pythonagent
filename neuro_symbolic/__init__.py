"""
Neuro-Symbolic Agent Framework
Steps 1-4: Converter, Executor, Bouncer, and ReAct Autonomous Recovery Loop
+ Memory, Chaining, Streaming, Observability
"""

from .chain import ChainStep, execute_chain, execute_chain_stream
from .correction_cache import CorrectionCache
from .memory import Message, SessionMemory, ToolCallRecord
from .observability import ObservableMixin, Span, TraceContext
from .model_selector import TaskContext, list_ollama_models, make_adaptive_ollama_correction, select_model
from .ollama_correction import ollama_llm_correction, ollama_plan
from .router import IntentRouter, RouterIndex
from .semantic_router import SemanticIntentRouter
from .toolbox import Toolbox
from .tool_onboarding import ValidationResult, register_tool_safe, validate_all_tools, validate_tool
from .wrapper import NeuroSymbolicWrapper

__all__ = [
    "ChainStep",
    "CorrectionCache",
    "Message",
    "ObservableMixin",
    "SessionMemory",
    "Span",
    "ToolCallRecord",
    "Toolbox",
    "IntentRouter",
    "RouterIndex",
    "SemanticIntentRouter",
    "ValidationResult",
    "register_tool_safe",
    "validate_all_tools",
    "validate_tool",
    "TraceContext",
    "NeuroSymbolicWrapper",
    "execute_chain",
    "execute_chain_stream",
    "ollama_llm_correction",
    "ollama_plan",
    "TaskContext",
    "list_ollama_models",
    "make_adaptive_ollama_correction",
    "select_model",
]
