"""Session attribution policy for proxy savings.

Claude Code stamps every request with ``x-claude-code-session-id`` (one UUID
per interactive session, present on every POST), and ``headroom wrap`` can
inject the transport-neutral ``x-headroom-session-id`` for harnesses that have
no session header of their own. Savings attribution takes the first present of
the two; when neither is sent the request simply stays unattributed. A key is
never fabricated: the compression session key's md5 fallback identifies a
conversation, not a client session, and would silently merge distinct sessions'
savings.

The proxy binds the resolved id at the shared HTTP and WebSocket middleware
boundaries (mirroring :mod:`headroom.proxy.project_context`), so every handler
reaches the outcome funnel without per-handler plumbing. Handlers or tests that
already hold ``tags`` can also stash it under :data:`SESSION_TAG`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from contextvars import ContextVar
from typing import Any

SESSION_ID_MAX_LENGTH = 128

#: Harness-native session header (Claude Code sends it on every request).
CLAUDE_CODE_SESSION_HEADER = "x-claude-code-session-id"
#: Headroom-injected fallback for harnesses with no session header of their own.
HEADROOM_SESSION_HEADER = "x-headroom-session-id"

#: Tag key produced by ``extract_tags`` from ``x-headroom-session-id``.
SESSION_HEADER_TAG_KEY = "session-id"

#: Internal ``tags`` key carrying the resolved id to the outcome funnel.
#: Stripped by :func:`headroom.proxy.savings_attribution.public_tags` so it
#: never reaches the request log's string-label store.
SESSION_TAG = "_headroom_session_id"

_current_session: ContextVar[str | None] = ContextVar("headroom_current_session", default=None)


def sanitize_session_id(value: Any) -> str | None:
    """Normalize a client-supplied session id without URL-decoding it.

    Strips non-printable characters, trims surrounding whitespace, and caps
    length to ``SESSION_ID_MAX_LENGTH`` while preserving literal percent
    escapes so sanitization is idempotent across classification, context
    binding, tracker persistence, ledger writes, and HTTP lookups.
    """
    if not isinstance(value, str):
        return None
    cleaned = "".join(ch for ch in value if ch.isprintable()).strip()
    cleaned = cleaned[:SESSION_ID_MAX_LENGTH].strip()
    if not cleaned:
        return None
    return cleaned


def classify_session(headers: Any) -> str | None:
    """Extract the savings-attribution session id from request headers, if present.

    ``x-claude-code-session-id`` wins when both are sent: it is the id the
    harness itself scopes by, so a wrap-injected ``x-headroom-session-id`` must
    not override it. Header lookup is case-insensitive for plain dicts as well
    as Starlette ``Headers``.
    """
    if headers is None:
        return None
    items = getattr(headers, "items", None)
    if callable(items):
        native: str | None = None
        fallback: str | None = None
        for raw_key, raw_value in items():
            key = str(raw_key).lower()
            if key == CLAUDE_CODE_SESSION_HEADER:
                candidate = sanitize_session_id(raw_value)
                if native is None and candidate is not None:
                    native = candidate
            elif key == HEADROOM_SESSION_HEADER:
                candidate = sanitize_session_id(raw_value)
                if fallback is None and candidate is not None:
                    fallback = candidate
        return native if native is not None else fallback
    get = getattr(headers, "get", None)
    if not callable(get):
        return None
    native = sanitize_session_id(get(CLAUDE_CODE_SESSION_HEADER))
    if native is not None:
        return native
    return sanitize_session_id(get(HEADROOM_SESSION_HEADER))


def set_current_session(session_id: str | None) -> None:
    """Bind the active request's session id for downstream outcome recording."""
    _current_session.set(sanitize_session_id(session_id))


def get_current_session() -> str | None:
    """Session id bound to the current request context, or ``None``."""
    return _current_session.get()


def is_session_tag_key(key: str) -> bool:
    """True when *key* carries a per-run session identifier and must stay private."""
    return key == SESSION_TAG or key.strip().lower().replace("_", "-") == SESSION_HEADER_TAG_KEY


def bind_session_tag(tags: MutableMapping[str, Any], headers: Any) -> None:
    """Stash the resolved session id on the per-request ``tags``, when there is one.

    Unattributed requests are left untouched rather than stamped with a sentinel,
    so the funnel can treat absence as "no session attribution".
    """
    session = classify_session(headers)
    if session is not None:
        tags[SESSION_TAG] = session


def session_from_tags(tags: MutableMapping[str, Any] | None) -> str | None:
    """Session id bound to this request's tags, or ``None``.

    Re-sanitized rather than trusted: ``tags`` is a plain dict every handler and
    extension can write to, so the guarantee has to hold at the read.
    """
    raw = (tags or {}).get(SESSION_TAG)
    return sanitize_session_id(raw)


__all__ = [
    "CLAUDE_CODE_SESSION_HEADER",
    "HEADROOM_SESSION_HEADER",
    "SESSION_HEADER_TAG_KEY",
    "SESSION_ID_MAX_LENGTH",
    "SESSION_TAG",
    "bind_session_tag",
    "classify_session",
    "get_current_session",
    "is_session_tag_key",
    "sanitize_session_id",
    "session_from_tags",
    "set_current_session",
]
