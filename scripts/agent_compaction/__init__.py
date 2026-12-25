"""3-Layer Deterministic Compaction Engine for 500M Agentic SLM (TS/TSX, Go, Python).

Shared between post-training dataset builders and the runtime agent harness so
training prompts and inference prompts have zero format drift.
"""
from .ast_outline import SymbolSpan, extract_symbols, outline_file, read_window
from .obs_compactor import compact_edit_result, compact_search, compact_test_error
from .state_renderer import (
    BUDGET_1024,
    BUDGET_2048,
    SYSTEM_TOOL_PROMPT,
    TOOL_NAMES,
    WorkingState,
    extract_requirements,
    get_token_counter,
    parse_tool_call,
    render_step_prompt,
)

__all__ = [
    "BUDGET_1024",
    "BUDGET_2048",
    "SYSTEM_TOOL_PROMPT",
    "TOOL_NAMES",
    "SymbolSpan",
    "WorkingState",
    "compact_edit_result",
    "compact_search",
    "compact_test_error",
    "extract_requirements",
    "extract_symbols",
    "get_token_counter",
    "outline_file",
    "parse_tool_call",
    "read_window",
    "render_step_prompt",
]
