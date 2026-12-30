"""Byte budgets for the in-memory stores that hold request content.

Each store (session prefix trackers, the in-memory CCR backend, gateway
pending turns) counts the approximate bytes of the content it keeps and
evicts its least recently used entries once over its budget. The count is
the length of the stored strings, not a deep ``sys.getsizeof``: cheap
enough for the request path, and it scales with what the store holds.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_MB = 1024 * 1024


def budget_bytes(env_name: str, default_mb: int) -> int:
    """The byte budget ``env_name`` sets in MB; ``0`` turns the byte limit off.

    A value that is not a non-negative integer logs a warning and keeps the
    default.
    """
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default_mb * _MB
    try:
        mb = int(raw)
    except ValueError:
        mb = -1
    if mb < 0:
        logger.warning(
            "%s must be a whole number of MB (0 = no limit), got %r; using %d",
            env_name,
            raw,
            default_mb,
        )
        return default_mb * _MB
    return mb * _MB


def count_limit(env_name: str, default: int) -> int:
    """A positive entry-count limit from ``env_name``; a bad value keeps ``default``."""
    raw = os.environ.get(env_name, "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        value = 0
    if value < 1:
        logger.warning("%s must be a positive integer, got %r; using %d", env_name, raw, default)
        return default
    return value


def approx_bytes(value: Any) -> int:
    """Total length of the strings and bytes inside ``value`` (dicts, lists, tuples)."""
    total = 0
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (str, bytes, bytearray)):
            total += len(item)
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return total
