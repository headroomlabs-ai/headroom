"""Project-name normalization policy for proxy attribution."""

from __future__ import annotations

from typing import Any
from urllib.parse import unquote

PROJECT_NAME_MAX_LENGTH = 128


def sanitize_project_name(value: Any) -> str | None:
    """Normalize a client-supplied project name; ``None`` when unusable.

    Strips control characters, trims whitespace, and caps length so a
    misbehaving client cannot bloat persisted state or dashboard payloads.
    Idempotent: it never percent-decodes, so every layer may re-apply it to
    an already-normalized name without changing it. Raw wire values go
    through :func:`decode_project_name` exactly once instead.
    """
    if not isinstance(value, str):
        return None
    cleaned = "".join(ch for ch in value if ch.isprintable()).strip()
    if not cleaned:
        return None
    return cleaned[:PROJECT_NAME_MAX_LENGTH]


def decode_project_name(value: Any) -> str | None:
    """Normalize a raw, percent-encoded ``X-Headroom-Project`` header value.

    Decodes exactly once so the stored name matches the original directory
    name; ``literal%2520name`` becomes ``literal%20name``, never
    ``literal name``.
    """
    if not isinstance(value, str):
        return None
    return sanitize_project_name(unquote(value))
