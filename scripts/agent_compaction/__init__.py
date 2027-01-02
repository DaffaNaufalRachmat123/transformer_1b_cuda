"""3-Layer Deterministic Compaction Engine for Agentic SLM (TS/TSX, Go, Python).

Shared between post-training dataset builders and the runtime agent harness so
training prompts and inference prompts have exact v10 token and schema parity.
"""
from .ast_outline import SymbolSpan, extract_symbols, outline_file, read_window
from .obs_compactor import compact_edit_result, compact_search, compact_test_error
from .session_store import (
    LogCorruptionError,
    ReconciliationError,
    RecoveredSession,
    SessionStore,
    append_event,
)
from .state_renderer import (
    BUDGET_1024,
    BUDGET_2048,
    SYSTEM_TOOL_PROMPT,
    TOOL_NAMES,
    WorkingState,
    compute_vocab_hashes,
    extract_requirements,
    get_token_counter,
    parse_tool_call,
    render_step_prompt,
    render_step_prompt_with_meta,
)

__all__ = [
    "BUDGET_1024",
    "BUDGET_2048",
    "SYSTEM_TOOL_PROMPT",
    "TOOL_NAMES",
    "LogCorruptionError",
    "ReconciliationError",
    "RecoveredSession",
    "SessionStore",
    "SymbolSpan",
    "WorkingState",
    "append_event",
    "compact_edit_result",
    "compact_search",
    "compact_test_error",
    "compute_vocab_hashes",
    "extract_requirements",
    "extract_symbols",
    "get_token_counter",
    "outline_file",
    "parse_tool_call",
    "read_window",
    "render_step_prompt",
    "render_step_prompt_with_meta",
]
