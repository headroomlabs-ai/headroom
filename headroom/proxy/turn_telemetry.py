"""Proxy side of per-turn telemetry: capture one request for the beacon.

A handler calls :func:`begin_turn` once it has the client's body. That hangs a
:class:`TurnCapture` on the request's tags, which every handler already hands
to the outcome funnel, and binds it to the request's context so the few places
that learn something later can add it without a new parameter:

* :func:`note_forwarded_body`, where the bytes sent upstream are chosen;
* :func:`note_server_retrieval`, where the proxy serves a retrieval itself;
* :func:`note_cache_attribution`, where the turn's prompt-cache outcome is
  attributed.

Two doors hold their capture themselves: a WebSocket session has one per
``response.create`` frame (:func:`capture_ws_frame`), and ``/v1/compress``
hands over the body it answered with (:meth:`TurnCapture.note_answered_body`).

The bodies are read by ``headroom._core.turn_features`` (Rust) on a single
background thread, after the forwarded bytes are known and while the provider
is answering. Nothing here runs on the request path beyond creating the
capture and queueing that job. The beacon picks the result up when the outcome
is folded; a turn whose job has not finished by then is counted as dropped,
never waited for. A request no body was forwarded for (a response-cache hit, a
translated backend) is counted as skipped: there was nothing to describe, which
is not a failure to. A body over the size compression stops at never gets
here, because the handlers send it through the plain passthrough; the size
check below is a backstop for a caller that does not.

Every entry point is a no-op when the beacon is off.
"""

from __future__ import annotations

import contextvars
import hashlib
import itertools
import json
import logging
import threading
from collections.abc import Callable, Iterable, MutableMapping
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from headroom.proxy.conversation_savings import turn_conversation_key
from headroom.proxy.request_limit_policy import COMPRESSION_BODY_MAX_BYTES
from headroom.proxy.tenant_key import get_current_tenant_key
from headroom.telemetry.turns import (
    CACHE_MISS_REASONS,
    TOOL_CATEGORIES,
    TTL_CLASSES,
    TURN_TAG,
    TurnObservation,
    retrievable_class,
    rewritten_class,
)

logger = logging.getLogger(__name__)

# Jobs allowed to wait, and the request bytes they may pin between them until
# they run: a stalled worker must shed turns rather than queue them. The byte
# budget is two of the largest bodies read, each with its forwarded copy.
MAX_PENDING = 8
MAX_PENDING_BYTES = 4 * COMPRESSION_BODY_MAX_BYTES
# Markers one turn may ask the compression store about. Each is a backend
# read that decodes the stored entry.
MAX_STORE_LOOKUPS = 8
# Retrievals the proxy serves inside one request that a turn reports.
MAX_SERVER_RETRIEVALS = 16

# `FoldKind` in crates/headroom-core/src/turn_features.rs.
_UNCHANGED, _RETRIEVABLE = 0, 1
# Host suffix -> the kind of endpoint behind it, and for a cloud that hosts
# many services the label the host must start with. A host matching none is
# `other`, and only the kind is kept: a host name can be a company's own.
_ENDPOINT_HOSTS = (
    ("anthropic.com", "", "anthropic"),
    ("amazonaws.com", "bedrock-runtime", "bedrock"),
    ("googleapis.com", "aiplatform", "vertex"),
    ("azure.com", "", "azure"),
    ("openai.com", "", "openai"),
    ("chatgpt.com", "", "openai"),
)


def endpoint_kind(url: str) -> str:
    """The kind of provider endpoint `url` points at, from its host alone."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:  # not a URL
        return "other"
    for suffix, service, kind in _ENDPOINT_HOSTS:
        if host == suffix or host.endswith("." + suffix):
            # `bedrock-runtime.us-east-1.amazonaws.com`, and Vertex's regional
            # `us-central1-aiplatform.googleapis.com` beside the global host.
            first = host.split(".", 1)[0]
            named = first.startswith(service) or first.endswith("-" + service)
            return kind if named else "other"
    return "other"


_current: contextvars.ContextVar[TurnCapture | None] = contextvars.ContextVar(
    "headroom_turn_capture", default=None
)
_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_pending = 0
_pending_bytes = 0


def _submit(job: Any, size: int) -> Future[Any] | None:
    """Queue `job`, which holds `size` bytes of request bodies until it has run.

    Returns None when the telemetry thread already has as many jobs or as
    many bytes waiting as it may.
    """
    global _executor, _pending, _pending_bytes
    with _lock:
        if _pending >= MAX_PENDING or _pending_bytes + size > MAX_PENDING_BYTES:
            return None
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="headroom-turn-telemetry"
            )
        _pending += 1
        _pending_bytes += size
        executor = _executor

    def run() -> Any:
        global _pending, _pending_bytes
        try:
            return job()
        finally:
            with _lock:
                _pending -= 1
                _pending_bytes -= size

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
        "_cache_seen",
        "_cache_ttl_s",
        "_dialect",
        "_endpoint",
        "_expected_cached",
        "_family",
        "_model",
        "_name",
        "_future",
        "_inbound",
        "_server_retrievals",
        "_tenant",
        "skipped",
    )

    def __init__(
        self,
        *,
        dialect: str,
        inbound: bytes,
        family: str,
        model: str = "",
        conversation: Callable[[Any], str | None] | None = None,
    ) -> None:
        # Names the conversation this request belongs to, from the client's
        # body as it arrived, when the handler knows it apart from the key its
        # outcome books savings under. Not called here: the read job calls
        # it, off the request path.
        self._name = conversation
        # True until a body the reader takes is forwarded: the beacon counts
        # such a request as skipped, not as one it failed to describe.
        self.skipped = True
        self._dialect = dialect
        self._family = family
        self._inbound: bytes | None = inbound
        self._future: Future[dict[str, Any]] | None = None
        self._server_retrievals: list[tuple[str, int]] = []
        self._cache_miss = "none"
        # The model id, to tell one conversation turn's model from the next
        # and one cached segment from another. In memory only.
        self._model = model
        # Whose credentials the request runs under, as the proxy names it.
        self._tenant = get_current_tenant_key()
        self._endpoint = "other"
        self._expected_cached: int | None = None
        self._cache_ttl_s = 0
        # False when the caller, not the proxy, talks to the provider.
        self._cache_seen = True

    def note_forwarded_body(self, outbound: bytes, url: str = "") -> None:
        """Start reading the request, now that the forwarded bytes are known.

        The first call wins: later sends in the same request (retries, the
        proxy's own retrieval continuations) are not what the client asked.
        `url` is where they go; only the kind of endpoint is kept.
        """
        inbound = self._inbound
        if inbound is None:
            return
        self._endpoint = endpoint_kind(url)
        size = len(inbound) + (0 if outbound is inbound else len(outbound))
        self._read(lambda: (inbound, outbound), max(len(inbound), len(outbound)), size)

    def note_answered_body(self, body: dict[str, Any]) -> None:
        """Start reading a request whose caller forwards `body` itself.

        For ``/v1/compress``: the proxy sees neither the provider nor its
        prompt cache. `body` is serialised on the telemetry thread. Compression
        shrinks it, so the client's size stands in for its own.
        """
        inbound = self._inbound
        if inbound is None:
            return
        self._cache_seen = False
        self._read(lambda: (inbound, _dump(body)), len(inbound), 2 * len(inbound))

    def _read(self, bodies: Callable[[], tuple[bytes, bytes]], largest: int, size: int) -> None:
        """Queue the read of the client's body and the forwarded one."""
        self._inbound = None
        # Past the size compression itself stops at, a request is nearly all
        # image data, and the scan is linear in its size.
        if largest > COMPRESSION_BODY_MAX_BYTES:
            return
        self.skipped = False
        dialect = self._dialect
        name, self._name = self._name, None
        self._future = _submit(lambda: _read_request(*bodies(), dialect, name), size)

    def after_read(self, fold: Callable[[], None]) -> bool:
        """Run `fold` on the telemetry thread, after the read under way.

        For an outcome booked before the read could finish: ``/v1/compress``
        calls no provider, so its turn would always be dropped. False when
        there is nothing to wait for; the caller then folds the turn itself.
        """
        future = self._future
        if self._cache_seen or future is None or future.done():
            return False
        with _lock:
            executor = _executor
        if executor is None:
            return False
        try:
            executor.submit(fold)
        except RuntimeError:  # shut down
            return False
        return True

    @property
    def conversation(self) -> str | None:
        """The conversation's name, once the read job has worked it out.

        None for a request that was not read: skipped, dropped, or still in
        the queue. The beacon then falls back to the outcome's own key.
        """
        future = self._future
        if future is None or not future.done() or future.exception() is not None:
            return None
        named: str | None = future.result()["conversation"]
        return named

    def conversation_or(self, key: str | None) -> str | None:
        """The conversation's name, else `key`, the outcome's own, scoped to
        the tenant as `responses_conversation` scopes a name: a Responses
        turn the reader dropped then moves the conversation its read turns
        are named under, and one tenant's key never meets another's."""
        named = self.conversation
        if named is not None or key is None:
            return named
        return f"{self._tenant}\0{key}"

    def note_server_retrieval(self, marker: str, client_calls: int) -> None:
        if len(self._server_retrievals) < MAX_SERVER_RETRIEVALS:
            self._server_retrievals.append((marker, client_calls))

    def note_cache_attribution(self, attribution: Any) -> None:
        """Keep the numbers of a `CacheMissAttribution`, and none of its text."""
        if attribution.is_miss:
            reason = attribution.reason
            self._cache_miss = reason if reason in CACHE_MISS_REASONS else "unknown"
        self._expected_cached = int(attribution.expected_cached_tokens)
        self._cache_ttl_s = int(attribution.cache_ttl_seconds)

    def observation(self, transforms_applied: Iterable[Any] | None) -> TurnObservation | None:
        """What this turn's request looked like, or None when it is not known.

        Called by the beacon while it folds the request's outcome. Never
        waits: a body still being read is a turn the beacon drops.
        """
        from headroom.proxy.output_savings_policy import model_family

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
            # Of the model that was sent, like `model` below.
            family=model_family(raw["model"]) if raw["model"] else self._family,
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
            breakpoints=raw["breakpoints"],
            # A provider that caches without being asked has no breakpoint to
            # read a lifetime from.
            ttl="implicit"
            if self._dialect != "anthropic" and not raw["breakpoints"]
            else TTL_CLASSES[min(raw["cache_ttl"], 3)],
            endpoint=self._endpoint,
            expected_cached=self._expected_cached,
            cache_ttl_s=self._cache_ttl_s,
            history=raw["history_digests"],
            # The model that was sent: a router may forward another than the
            # client asked for, and a provider's cache is per model.
            model=raw["model"] or self._model,
            tenant=self._tenant,
            system_digest=raw["system_digest"],
            tools_digest=raw["tools_digest"],
            cache_seen=self._cache_seen,
        )


def _dump(body: Any) -> bytes:
    """`body` as compact JSON, the way a client writes it."""
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


def _unwrapped(frame: bytes) -> bytes:
    """The request inside a ``response.create`` frame that wraps it."""
    from headroom.proxy.output_savings_policy import _unwrap_response_create_body

    parsed = json.loads(frame)
    inner = _unwrap_response_create_body(parsed)
    return frame if inner is parsed else _dump(inner)


def _read_request(
    inbound: bytes,
    outbound: bytes,
    dialect: str,
    name: Callable[[Any], str | None] | None = None,
) -> dict[str, Any]:
    """Read both bodies, look up the strategy behind each marker, and name
    the conversation with `name`, from the client's bytes: what the proxy
    trimmed or injected before forwarding does not change the name.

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
    # `turn_features` has parsed these bytes already, so they are JSON.
    raw["conversation"] = name(json.loads(inbound)) if name is not None else None
    return raw


def first_message_conversation(body: Any, tenant: str) -> str:
    """Name an Anthropic conversation by `tenant` and its first user message.

    The prefix tracker's own key would do, but a tracker is per model and
    system prompt and is dropped after some idle minutes: a conversation that
    changed either, or sat idle past a cache lifetime, would look new just
    when what happened to its cache is the question.

    Every block of the message counts, images and documents too, so two
    conversations that open with different attachments and no text do not
    share a name. Cache breakpoints do not: they move.

    It runs in the read job, on the telemetry thread, never on the request
    path. What it reads is bounded all the same, so that one large attachment
    does not hold that thread: of a long string, its length and its two ends.
    """
    digest = hashlib.sha256(tenant.encode("utf-8", "replace"))
    messages = body.get("messages") if isinstance(body, dict) else None
    for message in messages if isinstance(messages, list) else ():
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            blocks = content if isinstance(content, list) else [content]
            for block in blocks[:_NAMED_ITEMS]:
                _absorb(digest, block, 0)
            digest.update(b"%d\0" % len(blocks))
            break
    return "anthropic:" + digest.hexdigest()[:32]


def responses_conversation(body: Any, *, session_id: str | None, tenant: str) -> str | None:
    """Name a Responses conversation by `tenant` and the id the client gave it.

    Two tenants may give their conversations the same id: scoped, neither
    one's turns are timed or compared against the other's. None when the
    request names no conversation.
    """
    key = turn_conversation_key(body, session_id=session_id)
    return None if key is None else f"{tenant}\0{key}"


# How much of a first message goes into its conversation's name: this many
# characters from each end of a string, this many members of a list or an
# object, to this depth.
_NAMED_CHARS = 2_048
_NAMED_ITEMS = 32
_NAMED_DEPTH = 4


def _absorb(digest: Any, value: Any, depth: int) -> None:
    """Feed a bounded summary of a JSON `value` to `digest`."""
    if isinstance(value, str):
        ends = (
            value
            if len(value) <= 2 * _NAMED_CHARS
            else value[:_NAMED_CHARS] + value[-_NAMED_CHARS:]
        )
        digest.update(b"s%d:" % len(value))
        digest.update(ends.encode("utf-8", "replace"))
    elif isinstance(value, dict) and depth < _NAMED_DEPTH:
        keys = sorted(key for key in value if isinstance(key, str) and key != "cache_control")
        digest.update(b"{%d:" % len(keys))
        for key in keys[:_NAMED_ITEMS]:
            digest.update(key[:_NAMED_CHARS].encode("utf-8", "replace") + b"=")
            _absorb(digest, value[key], depth + 1)
    elif isinstance(value, list) and depth < _NAMED_DEPTH:
        digest.update(b"[%d:" % len(value))
        for item in value[:_NAMED_ITEMS]:
            _absorb(digest, item, depth + 1)
    else:
        # A number, a boolean, null, or anything nested deeper: its type.
        scalar = value if isinstance(value, (bool, int, float, type(None))) else None
        digest.update(f"{type(value).__name__}:{scalar}".encode())
    digest.update(b"\0")


def begin_turn(
    tags: MutableMapping[str, Any],
    *,
    dialect: str,
    inbound: bytes | None,
    model: Any,
    conversation: Callable[[Any], str | None] | None = None,
) -> None:
    """Start capturing this request for the beacon. No-op when it is off.

    `dialect` is the wire format of the body: ``anthropic``, ``openai_chat`` or
    ``openai_responses``. `tags` is the request's tag dict, which carries the
    capture to the outcome funnel. `conversation` names the request's
    conversation from `inbound`, parsed, when the outcome's own key would
    not. It is not called here
    but by the job that reads the request, on the telemetry thread: this hook
    reads no message content, and a request that is never read is never named.
    """
    from headroom.proxy.output_savings_policy import model_family
    from headroom.telemetry.beacon import is_beacon_enabled

    if inbound is None or not is_beacon_enabled():
        return
    capture = TurnCapture(
        dialect=dialect,
        inbound=inbound,
        family=model_family(str(model or "")),
        model=str(model or ""),
        conversation=conversation,
    )
    tags[TURN_TAG] = capture
    _current.set(capture)


def capture_ws_frame(
    received: str,
    sent: str,
    *,
    model: Any,
    url: str,
    wrapped: bool,
    session_id: str | None,
) -> TurnCapture | None:
    """Describe one Responses ``response.create`` frame. None when the beacon is off.

    `received` is the client's frame and `sent` the one going upstream;
    `wrapped` says the client put the request under ``response``. The capture
    is returned, not bound to the context: frames of one socket are answered
    out of order, so each travels with its own frame.
    """
    from headroom.proxy.output_savings_policy import model_family
    from headroom.telemetry.beacon import is_beacon_enabled

    if not is_beacon_enabled():
        return None
    # Characters bound bytes from below: do not encode what is not read.
    if max(len(received), len(sent)) > COMPRESSION_BODY_MAX_BYTES:
        return None
    # A frame can hold a lone surrogate; the reader refuses it, not the relay.
    inbound = received.encode("utf-8", "surrogatepass")
    outbound = inbound if sent == received else sent.encode("utf-8", "surrogatepass")
    tenant = get_current_tenant_key()
    capture = TurnCapture(
        dialect="openai_responses",
        inbound=inbound,
        family=model_family(str(model or "")),
        model=str(model or ""),
        conversation=lambda body: responses_conversation(
            body, session_id=session_id, tenant=tenant
        ),
    )
    if not wrapped:
        capture.note_forwarded_body(outbound, url)
        return capture
    capture._endpoint = endpoint_kind(url)
    capture._read(
        lambda: (_unwrapped(inbound), _unwrapped(outbound)),
        max(len(inbound), len(outbound)),
        len(inbound) + len(outbound),
    )
    return capture


def note_forwarded_body(outbound: bytes, url: str = "") -> None:
    """Record the bytes this request sends upstream, and where to."""
    capture = _current.get()
    if capture is not None:
        capture.note_forwarded_body(outbound, url)


def note_server_retrieval(marker: str, client_calls: int = 0) -> None:
    """Record a retrieval the proxy served while answering this request.

    `client_calls` is how many client tool calls the model made alongside it.
    """
    capture = _current.get()
    if capture is not None:
        capture.note_server_retrieval(marker, client_calls)


def capturing_turn() -> bool:
    """Whether this request is being described for the beacon."""
    return _current.get() is not None


def note_cache_attribution(attribution: Any) -> Any:
    """Record the proxy's attribution of this request's prompt-cache outcome.

    Takes the `CacheMissAttribution` the prefix tracker returns and hands it
    back, so a call site can wrap the classification it already makes.
    """
    capture = _current.get()
    if capture is not None:
        capture.note_cache_attribution(attribution)
    return attribution
