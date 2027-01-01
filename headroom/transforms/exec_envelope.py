"""Unwrap the JSON Codex prints around a command's output.

``text(r)`` in a Codex script prints the whole result object, with the output
escaped inside one JSON string. Every line break and quote then costs extra, and
JSON compressors take the output for a single long value.
"""

from __future__ import annotations

import json

_FIELDS = {
    "chunk_id",
    "wall_time_seconds",
    "exit_code",
    "session_id",
    "original_token_count",
    "output",
}


def unwrap_exec_envelope(text: str) -> tuple[str, str] | None:
    """The other fields on a line of their own and the output as it was printed.

    ``None`` when ``text`` is anything else.
    """
    if not text.startswith("{") or '"output"' not in text:
        return None
    try:
        result = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not {"chunk_id", "wall_time_seconds", "output"} <= result.keys() <= _FIELDS:
        return None
    output = result.pop("output")
    if not isinstance(output, str):
        return None
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False) + "\noutput:\n", output
