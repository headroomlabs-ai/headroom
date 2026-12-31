"""Context mode: the request the client sent is where originals come from.

The default for ``headroom proxy`` and ``headroom wrap``
(``HEADROOM_CCR_RETRIEVAL=context``; ``=store`` goes back). It keeps nothing for
retrieval: no
store entry, file or Redis key outlives a request. An original is cut only when
this request's own history can give it back byte for byte, and references that
can no longer be answered are replaced (:mod:`headroom.ccr.dead_ids`).

``HEADROOM_CCR_COPY=late`` also keeps a bounded, expiring copy in memory (never
on disk) of an original that is about to be lost: its ID shows up in the
model's output, or the client relies on server-side history and will not send
it again.

By default (the variable unset) two callers that cannot read the request keep a
bounded in-memory copy instead, as before: ``/v1/compress`` and a client running
its own ``headroom_retrieve`` (the MCP server). Library use outside a proxy is
unchanged.

An explicit ``HEADROOM_CCR_BACKEND`` or shared session store keeps its meaning
and wins: context mode then stays off.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Collection
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from headroom.log_safety import safe_id
from headroom.paths import state_level

from .history_index import HistoryIndex

if TYPE_CHECKING:
    from headroom.cache.compression_store import CompressionEntry

logger = logging.getLogger(__name__)

DEFAULT_COPY_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_COPY_TTL_SECONDS = 1800
_ID = re.compile(r"(?<![0-9a-f])(?:[0-9a-f]{24}|[0-9a-f]{12})(?![0-9a-f])")


#: Set by the processes that run the proxy: there, unset means context mode.
_in_proxy = False


def use_proxy_default() -> None:
    global _in_proxy
    _in_proxy = True


def _setting() -> str:
    return os.getenv("HEADROOM_CCR_RETRIEVAL", "").strip().lower()


def selected() -> bool:
    """True when this configuration puts a proxy in context mode."""
    if _setting() not in ("", "context"):
        return False
    return not (
        os.getenv("HEADROOM_CCR_BACKEND", "").strip()
        or os.getenv("HEADROOM_COMPRESS_SESSION_STORE", "").strip()
    )


def context_mode() -> bool:
    return selected() and (_in_proxy or _setting() == "context")


def late_copy() -> bool:
    """True when the opt-in copy is on. ``HEADROOM_STATE=none`` turns it off."""
    wanted = os.getenv("HEADROOM_CCR_COPY", "").strip().lower() == "late"
    return wanted and state_level() != "none"


def _size(entry: CompressionEntry) -> int:
    return len(entry.original_content.encode("utf-8", "surrogatepass"))


class SavedCopy:
    """Originals that outlive their request: byte capped, expiring, memory only."""

    def __init__(self) -> None:
        self._entries: OrderedDict[str, CompressionEntry] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def purge(self) -> None:
        """Free expired copies. One TTL for all, so the oldest expire first."""
        with self._lock:
            while self._entries and next(iter(self._entries.values())).is_expired():
                self._drop(next(iter(self._entries)))

    def put(self, key: str, entry: CompressionEntry, protect: Collection[str] = ()) -> bool:
        """Save a copy; False when it does not fit.

        Older copies make room, except those in ``protect``.
        """
        limit = int(os.getenv("HEADROOM_CCR_COPY_MAX_BYTES") or DEFAULT_COPY_MAX_BYTES)
        ttl = int(os.getenv("HEADROOM_CCR_COPY_TTL_SECONDS") or DEFAULT_COPY_TTL_SECONDS)
        if _size(entry) > limit:
            logger.warning("CCR copy of %s exceeds %d bytes; not saved", safe_id(key), limit)
            return False
        self.purge()
        with self._lock:
            self._drop(key)
            room, evicted = limit - self._bytes - _size(entry), []
            for old, saved in self._entries.items():
                if room >= 0:
                    break
                if old not in protect:
                    evicted.append(old)
                    room += _size(saved)
            if room < 0:
                return False
            for old in evicted:
                self._drop(old)
            self._entries[key] = replace(entry, created_at=time.time(), ttl=ttl)
            self._bytes += _size(entry)
            return True

    def get(self, key: str) -> CompressionEntry | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.is_expired():
                self._drop(key)
                return None
            return entry

    def _drop(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._bytes -= _size(entry)

    def delete(self, key: str) -> None:
        with self._lock:
            self._drop(key)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._entries)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"copy_entries": len(self._entries), "copy_bytes": self._bytes}


SAVED = SavedCopy()


def has_own_retrieval_tool(body: dict[str, Any]) -> bool:
    """True when the client runs retrieval itself (the Headroom MCP server)."""
    from .tool_calls import CCR_TOOL_NAME, client_retrieval_tool_name  # imports this module

    return client_retrieval_tool_name(body.get("tools")) not in (None, CCR_TOOL_NAME)


@dataclass
class RequestState:
    path: str = ""
    raw: bytes = b""
    entries: dict[str, CompressionEntry] = field(default_factory=dict)
    crushers: dict[bool, Any] = field(default_factory=dict)
    live: set[str] = field(default_factory=set)
    #: The client relies on history the provider holds and will not resend it.
    no_resend: bool = False
    #: The client's own retrieval tool is answered without this request.
    own_tool: bool = False
    #: The client sent a tool with the proxy's own name. The proxy answers it, but
    #: a plugin (openclaw, opencode, hermes) may also fetch by ID itself.
    same_named_tool: bool = False
    #: A ``/v1/compress`` call: a later retrieval will not see its messages.
    compression_only: bool = False
    _history: HistoryIndex | None = None

    @property
    def must_copy(self) -> bool:
        """True when only a copy can give a cut back once this request ends."""
        return self.no_resend or self.own_tool or self.compression_only

    @property
    def copy_for_them(self) -> bool:
        """By default, those who cannot read the request keep today's copy."""
        wanted = self.own_tool or self.compression_only or self.same_named_tool
        return wanted and _setting() == "" and state_level() != "none"

    @property
    def protected(self) -> Collection[str]:
        """Copies that must not make room for a cut of this request.

        With the late copy, all of them: any may be the only original behind a
        marker in use. The default copy drops its oldest when full, as the store does.
        """
        return set(SAVED.keys()) if late_copy() else self.entries

    @property
    def keep_originals(self) -> bool:
        if late_copy():
            return False
        return self.no_resend or (self.must_copy and not self.copy_for_them)

    @property
    def history(self) -> HistoryIndex:
        if self._history is None:
            # Parsed again from the bytes: handlers change the parsed request.
            self._history = HistoryIndex(json.loads(self.raw) if self.raw else None)
        return self._history


_state: ContextVar[RequestState | None] = ContextVar("ccr_request_state", default=None)


def current() -> RequestState | None:
    return _state.get()


def note_request(raw: bytes, body: dict[str, Any]) -> None:
    """Record the request being served as the source of its originals."""
    from .tool_calls import has_ccr_retrieve_tool  # imports this module

    state = current()
    if state is None or not isinstance(body, dict):
        return
    if not any(isinstance(body.get(f), list | str) for f in ("messages", "input", "contents")):
        return  # not a model request (for example a gateway's response half)
    state.raw, state._history = raw, None
    state.no_resend = bool(body.get("previous_response_id") or body.get("conversation"))
    state.compression_only = _compression_only(state.path, body)
    state.own_tool = has_own_retrieval_tool(body)
    state.same_named_tool = has_ccr_retrieve_tool(body.get("tools"))


def _compression_only(path: str, body: dict[str, Any]) -> bool:
    """True for a ``/v1/compress`` call whose retrievals cannot see its messages.

    A gateway turn in ``ccr`` mode can: it holds the request until the response
    is reported.
    """
    if not path.startswith("/v1/compress"):
        return False
    config = body.get("config")
    return not (body.get("gateway") and isinstance(config, dict) and config.get("mode") == "ccr")


def note_markers(hashes: list[str]) -> None:
    """Record the marker IDs this request forwards."""
    state = current()
    if state is not None:
        state.live.update(hashes)


class ContextBackend:
    """CompressionStore backend: this request's history, then the late copy."""

    #: The store neither caps nor sweeps this backend; it bounds itself.
    expires_entries = True

    def get(self, hash_key: str) -> CompressionEntry | None:
        state = current()
        if state is None:
            return SAVED.get(hash_key)
        entry = state.entries.get(hash_key)
        if entry is not None:
            return entry
        original = state.history.get(hash_key)
        if original is None:
            return SAVED.get(hash_key)
        from headroom.cache.compression_store import CompressionEntry

        return CompressionEntry(
            hash=hash_key,
            original_content=original,
            compressed_content="",
            original_tokens=0,
            compressed_tokens=0,
            original_item_count=0,
            compressed_item_count=0,
            tool_name=None,
            tool_call_id=None,
            query_context=None,
            created_at=time.time(),
        )

    def set(self, hash_key: str, entry: CompressionEntry) -> bool:
        """False makes the caller keep the original instead of cutting it."""
        state = current()
        if state is None:  # no request to read it back from
            if _setting() or state_level() == "none":
                return False
            return SAVED.put(hash_key, entry)
        if state.history.get(hash_key) != entry.original_content:
            return False  # the request cannot give these bytes back
        if state.keep_originals or not self._copied(state, hash_key, entry):
            return False
        state.entries[hash_key] = entry
        return True

    @staticmethod
    def _copied(state: RequestState, hash_key: str, entry: CompressionEntry) -> bool:
        """False when a cut that needs a copy cannot have one: it did not fit."""
        if not (state.copy_for_them or (late_copy() and state.must_copy)):
            return True
        return SAVED.put(hash_key, entry, protect=state.protected) or not state.must_copy

    def live(self, hash_key: str) -> bool:
        """Whether an already-compressed text carrying this ID may be reused.

        A reused result never calls :meth:`set`, so the same rules apply here.
        """
        state = current()
        if state is not None and state.keep_originals:
            return False
        entry = self.get(hash_key)
        if entry is None:
            return False
        if state is not None:
            if not self._copied(state, hash_key, entry):
                return False
            state.entries[hash_key] = entry
        return True

    def delete(self, hash_key: str) -> bool:
        state = current()
        found = bool(state and state.entries.pop(hash_key, None))
        SAVED.delete(hash_key)
        return found

    def exists(self, hash_key: str) -> bool:
        return self.get(hash_key) is not None

    def clear(self) -> None:
        SAVED.clear()

    def keys(self) -> list[str]:
        state = current()
        return list(dict.fromkeys([*(state.entries if state else ()), *SAVED.keys()]))

    def count(self) -> int:
        return len(self.keys())

    def items(self) -> list[tuple[str, CompressionEntry]]:
        return [(k, e) for k in self.keys() if (e := self.get(k)) is not None]

    def get_stats(self) -> dict[str, Any]:
        return {"backend_type": "context", "entry_count": self.count(), **SAVED.stats()}


def _save(state: RequestState, hash_key: str) -> None:
    entry = ContextBackend().get(hash_key) if current() is state else None
    if entry is not None:
        SAVED.put(hash_key, entry)


class _OutputWatch:
    """Find IDs in the model's text as it passes, across stream chunks."""

    def __init__(self, stream: bool) -> None:
        self.stream = stream
        self.pending = b""
        self.tail = ""

    def feed(self, chunk: bytes, last: bool) -> list[str]:
        if not self.stream:
            self.pending += chunk
            if not last:
                return []
            try:
                return _ID.findall(" ".join(_model_text(json.loads(self.pending))))
            except ValueError:
                return []
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        text: list[str] = []
        for line in lines:
            if line.startswith(b"data:"):
                try:
                    text.extend(_model_text(json.loads(line[5:])))
                except ValueError:
                    continue
        joined = self.tail + "".join(text)
        self.tail = joined[-23:]  # an ID may be split between deltas
        return _ID.findall(joined)


#: Keys whose string values are text the model wrote, on the four wire shapes.
_TEXT_KEYS = frozenset({"text", "partial_json", "thinking", "content", "arguments", "delta"})


def _model_text(node: Any, key: str = "") -> list[str]:
    if isinstance(node, str):
        return [node] if key in _TEXT_KEYS else []
    if isinstance(node, list):
        return [s for item in node for s in _model_text(item, key)]
    if isinstance(node, dict):
        if key == "input":  # tool arguments the model wrote
            return [json.dumps(node)]
        return [s for k, v in node.items() for s in _model_text(v, k)]
    return []


def _bypassed(scope: Any) -> bool:
    from headroom.proxy.helpers import _headroom_bypass_enabled

    headers = dict(scope.get("headers") or [])
    return _headroom_bypass_enabled(
        {k.decode("latin-1"): v.decode("latin-1") for k, v in headers.items()}
    )


class ContextMiddleware:
    """One :class:`RequestState` per request; watches the reply for written IDs."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        # A websocket outlives its requests, so it gets no state: nothing is cut.
        # A bypassed request asked for its bytes untouched.
        if scope["type"] != "http" or not context_mode() or _bypassed(scope):
            await self.app(scope, receive, send)
            return
        SAVED.purge()
        state = RequestState(path=scope.get("path", ""))
        token = _state.set(state)
        watch: _OutputWatch | None = None

        async def watched_send(message: Any) -> None:
            nonlocal watch
            await send(message)  # first, so watching never delays the reply
            if message["type"] == "http.response.start":
                kind = dict(message.get("headers") or []).get(b"content-type", b"")
                watch = _OutputWatch(b"event-stream" in kind)
            # Cut in this request, or already a marker in what it forwarded.
            elif (
                message["type"] == "http.response.body"
                and watch
                and (ids := state.live | state.entries.keys())
            ):
                last = not message.get("more_body")
                for hash_key in set(watch.feed(message.get("body") or b"", last)) & ids:
                    _save(state, hash_key)

        try:
            await self.app(scope, receive, watched_send if late_copy() else send)
        finally:
            if state.must_copy and late_copy():  # their time starts when the turn ends
                for hash_key in list(state.entries):
                    _save(state, hash_key)
            _state.reset(token)
