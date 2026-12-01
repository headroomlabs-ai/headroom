"""Proxy side of per-turn telemetry: capture one request for the beacon.

A handler calls :func:`begin_turn` once it has the client's body. That hangs a
:class:`TurnCapture` on the request's tags, which every handler already hands
to the outcome funnel, and binds it to the request's context so the few places
that learn something later can add it without a new parameter:

* :func:`note_forwarded_body`, where the bytes sent upstream are chosen;
* :func:`note_server_retrieval`, where the proxy serves a retrieval itself;
* :func:`note_cache_miss`, where a prompt-cache miss is attributed.

The bodies are read by ``headroom._core.turn_features`` (Rust) on a single
background thread, after the forwarded bytes are known and while the provider
is answering. Nothing here runs on the request path beyond creating the
capture and queueing that job. The beacon picks the result up when the outcome
is folded; a turn whose job has not finished by then is counted as dropped,
never waited for.

Every entry point is a no-op when the beacon is off.
"""

from __future__ import annotations

import contextvars
import itertools
import logging
import threading
from collections.abc import Iterable, MutableMapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from headroom.proxy.request_limit_policy import COMPRESSION_BODY_MAX_BYTES
from headroom.telemetry.turns import (
    CACHE_MISS_REASONS,
    TOOL_CATEGORIES,
    TURN_TAG,
    TurnObservation,
    retrievable_class,
    rewritten_class,
)

logger = logging.getLogger(__name__)

# Jobs allowed to wait. Each one pins two request bodies in memory until it
# runs, so a stalled worker must shed turns rather than queue them.
MAX_PENDING = 8
# Markers one turn may ask the compression store about.
MAX_STORE_LOOKUPS = 64

# `FoldKind` in crates/headroom-core/src/turn_features.rs.
_UNCHANGED, _RETRIEVABLE = 0, 1

_current: contextvars.ContextVar[TurnCapture | None] = contextvars.ContextVar(
    "headroom_turn_capture", default=None
)
_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_pending = 0


def _submit(job: Any) -> Future[Any] | None:
    """Queue `job` on the telemetry thread, or return None when it is full."""
    global _executor, _pending
    with _lock:
        if _pending >= MAX_PENDING:
            return None
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="headroom-turn-telemetry"
            )
        _pending += 1
        executor = _executor

    def run() -> Any:
        global _pending
        try:
            return job()
        finally:
            with _lock:
                _pending -= 1

    # The request's context goes with the job: the compression store it reads
    # can be request-scoped.
    context = contextvars.copy_context()
    try:
        return executor.submit(context.run, run)
    except RuntimeError:
        # The executor is shut down, or its thread could not start. In the
        # second case the job is queued and `run` gives its slot back when a
        # later submit gets the thread going, so the slot is not released here.
        logger.debug("turn telemetry: worker unavailable; turn not captured")
        return None


def drain(timeout: float = 5.0) -> None:
    """Wait until every read queued so far has finished. For tests."""
    with _lock:
        executor = _executor
    if executor is not None:
        executor.submit(lambda: None).result(timeout)


class TurnCapture:
    """One request's contribution to the beacon's turn telemetry."""

    __slots__ = (
        "_cache_miss",
        "_dialect",
        "_family",
        "_future",
        "_inbound",
        "_server_retrievals",
    )

    def __init__(self, *, dialect: str, inbound: bytes, family: str) -> None:
        self._dialect = dialect
        self._family = family
        self._inbound: bytes | None = inbound
        self._future: Future[dict[str, Any]] | None = None
        self._server_retrievals: list[tuple[str, int]] = []
        self._cache_miss = "none"

    def note_forwarded_body(self, outbound: bytes) -> None:
        """Start reading the request, now that the forwarded bytes are known.

        The first call wins: later sends in the same request (retries, the
        proxy's own retrieval continuations) are not what the client asked.
        """
        inbound = self._inbound
        if inbound is None:
            return
        self._inbound = None
        # Past the size compression itself stops at, a request is nearly all
        # image data, and the scan is linear in its size.
        if max(len(inbound), len(outbound)) > COMPRESSION_BODY_MAX_BYTES:
            return
        dialect = self._dialect
        self._future = _submit(lambda: _read_request(inbound, outbound, dialect))

    def note_server_retrieval(self, marker: str, client_calls: int) -> None:
        self._server_retrievals.append((marker, client_calls))

    def note_cache_miss(self, reason: str) -> None:
        self._cache_miss = reason if reason in CACHE_MISS_REASONS else "unknown"

    def observation(self, transforms_applied: Iterable[Any] | None) -> TurnObservation | None:
        """What this turn's request looked like, or None when it is not known.

        Called by the beacon while it folds the request's outcome. Never
        waits: a body still being read is a turn the beacon drops.
        """
        future = self._future
        if future is None or not future.done():
            return None
        error = future.exception()
        if error is not None:
            # The type only: a parser's message can quote the body.
            logger.debug("turn telemetry: request body not read (%s)", type(error).__name__)
            return None
        raw = future.result()
        stored: dict[str, str] = raw["stored_classes"]

        folds: list[tuple[int, int, str, list[str]]] | None = None
        if raw["folds"] is not None:
            rewritten = rewritten_class(transforms_applied)
            folds = []
            for tokens_in, tokens_out, kind, markers in raw["folds"]:
                if kind == _UNCHANGED:
                    cls = "passthrough"
                elif kind == _RETRIEVABLE:
                    backed = any(stored.get(marker) == "ccr_backed" for marker in markers)
                    cls = "ccr_backed" if backed else "lossy_retrievable"
                else:
                    cls = rewritten
                folds.append((tokens_in, tokens_out, cls, markers))

        return TurnObservation(
            family=self._family,
            messages=raw["messages"],
            context=tuple(raw["context"]),
            assistant_index=raw["assistant_index"],
            tool_calls=raw["tool_calls"],
            tool_categories=tuple(raw["tool_categories"][: len(TOOL_CATEGORIES)]),
            new_results=raw["new_results"],
            folds=folds,
            retrievals=[(marker, stored.get(marker, "unknown")) for marker in raw["retrievals"]],
            # Served after the request was read, so the store was not asked
            # about these; the conversation's own record names their fold.
            server_retrievals=[
                (marker, "unknown", client_calls)
                for marker, client_calls in self._server_retrievals
            ],
            cache_miss=self._cache_miss,
        )


def _read_request(inbound: bytes, outbound: bytes, dialect: str) -> dict[str, Any]:
    """Read both bodies and look up the strategy behind each marker.

    Runs on the telemetry thread. Raises ``ValueError`` for a body that cannot
    be read; the capture reports that as a turn it could not describe.
    """
    from headroom._core import turn_features
    from headroom.cache.compression_store import get_compression_store

    raw: dict[str, Any] = turn_features(inbound, outbound, dialect)
    markers = {marker for marker in raw["retrievals"] if marker}
    for fold in raw["folds"] or ():
        markers.update(fold[3])
    # marker hash -> fold class, for the markers the store has a strategy for.
    stored: dict[str, str] = {}
    if markers:
        store = get_compression_store()
        for marker in itertools.islice(sorted(markers), MAX_STORE_LOOKUPS):
            cls = retrievable_class(store.strategy_of(marker))
            if cls != "unknown":
                stored[marker] = cls
    raw["stored_classes"] = stored
    return raw


def begin_turn(
    tags: MutableMapping[str, Any], *, dialect: str, inbound: bytes | None, model: Any
) -> None:
    """Start capturing this request for the beacon. No-op when it is off.

    `dialect` is the wire format of the body: ``anthropic``, ``openai_chat`` or
    ``openai_responses``. `tags` is the request's tag dict, which carries the
    capture to the outcome funnel.
    """
    from headroom.proxy.output_savings_policy import model_family
    from headroom.telemetry.beacon import is_beacon_enabled

    if inbound is None or not is_beacon_enabled():
        return
    capture = TurnCapture(dialect=dialect, inbound=inbound, family=model_family(str(model or "")))
    tags[TURN_TAG] = capture
    _current.set(capture)


def note_forwarded_body(outbound: bytes) -> None:
    """Record the bytes this request sends upstream."""
    capture = _current.get()
    if capture is not None:
        capture.note_forwarded_body(outbound)


def note_server_retrieval(marker: str, client_calls: int = 0) -> None:
    """Record a retrieval the proxy served while answering this request.

    `client_calls` is how many client tool calls the model made alongside it.
    """
    capture = _current.get()
    if capture is not None:
        capture.note_server_retrieval(marker, client_calls)


def note_cache_miss(reason: str) -> None:
    """Record why this request missed the prompt cache."""
    capture = _current.get()
    if capture is not None:
        capture.note_cache_miss(reason)
