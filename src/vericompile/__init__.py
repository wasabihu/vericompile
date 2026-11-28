"""VeriCompile: Zero-dependency neuro-symbolic verification compiler & deterministic executor."""
from __future__ import annotations

from typing import Any

from .prompt import (
    SYSTEM_PROMPT,
    build_retry_note,
    build_user_prompt,
    focus_wide_tables_for_prompt,
    prune_long_tables_for_prompt,
)
from .verifier import (
    execute_program,
    extract_json_program,
    format_decimal,
    normalize_1to1,
    parse_number_from_verified_span,
    resolve_span,
    verify_multi_docs,
)

__version__ = "0.1.0"


def verify_raw_output(
    document: str,
    raw_model_output: str,
    *,
    question: str | None = None,
) -> dict[str, Any]:
    """Extract a JSON verification program from raw LLM text and deterministically verify & execute it."""
    program = extract_json_program(raw_model_output)
    result = execute_program(document, program if program is not None else {}, question=question)
    replay = execute_program(document, program if program is not None else {}, question=question)
    replay_identical = (
        replay["status"] == result["status"]
        and replay["value"] == result["value"]
        and replay["evidence"] == result["evidence"]
    )
    out = dict(result)
    out["symbolic"] = {
        "program": program,
        "raw_model_output": raw_model_output,
        "replay_identical": replay_identical,
    }
    return out


__all__ = [
    "SYSTEM_PROMPT",
    "__version__",
    "build_retry_note",
    "build_user_prompt",
    "execute_program",
    "extract_json_program",
    "focus_wide_tables_for_prompt",
    "format_decimal",
    "normalize_1to1",
    "parse_number_from_verified_span",
    "prune_long_tables_for_prompt",
    "resolve_span",
    "verify_multi_docs",
    "verify_raw_output",
]
