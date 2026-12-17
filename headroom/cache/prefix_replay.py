"""Keep the provider's prefix cache stable without storing any conversation.

The provider's prefix cache needs every message a client re-sends to come
back in the bytes Headroom sent last turn. The default ``track`` mode keeps
last turn's forwarded copy per session and replays it. ``replay`` mode
(``HEADROOM_PREFIX_MODE=replay``) recomputes it instead, from the request
alone, so any process (a restart, another replica) produces the same bytes:

* The freeze point is the last assistant message (``assistant``, or
  ``model`` in a Gemini view). Messages after it are the live tail. That rule
  needs only the generic message structure, so it is the same for every
  client: no ``cache_control`` placement, no cache key, no session header.
* Each earlier tail is re-run exactly as it ran when it was live: the
  pipeline sees the already-compressed messages before it (frozen) plus that
  tail's raw messages, and nothing after it. So anything the pipeline decides
  from "how far from the end" or "what came later" is decided the same way
  every time. Assistant messages pass through.
* ``cache_control`` markers are removed before compressing and put back at
  the client's current positions afterwards, because clients move them
  between turns and they must not change what a message compresses to.

``ReplayMemo`` caches tail results keyed by a hash chain over the raw
messages, scoped to the tenant and the pipeline settings. It only saves CPU:
an evicted or missing entry is recomputed to the same bytes.
``HEADROOM_REPLAY_MEMO_MB=0`` turns it off, so nothing derived from a
conversation outlives its request.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

PREFIX_MODE_ENV = "HEADROOM_PREFIX_MODE"
REPLAY_MEMO_MB_ENV = "HEADROOM_REPLAY_MEMO_MB"
REPLAY_CACHE_ENV = "HEADROOM_REPLAY_CACHE"
PREFIX_MODES = ("track", "replay")
#: What survives a request to speed up the next one. ``memo``: compressed text
#: (the replay memo and the router's block results). ``recipe``: the same two
#: caches hold content-free recipes instead (headroom.cache.block_recipe).
#: ``none``: neither.
REPLAY_CACHE_MODES = ("memo", "recipe", "none")
DEFAULT_REPLAY_MEMO_MB = 256

_ASSISTANT_ROLES = frozenset({"assistant", "model"})
# Upstream credentials a request can carry. The memo key includes a digest of
# the first one present, so two callers share entries only when they share
# both the tenant header and the credential.
_CREDENTIAL_HEADERS = ("x-api-key", "authorization", "x-goog-api-key", "api-key")

_warned_mode: set[str] = set()
# True while an earlier tail is being recomputed. Its savings were reported
# when that tail was live, so metrics and the beacon skip it.
_recomputing: ContextVar[bool] = ContextVar("headroom_prefix_replay_recomputing", default=False)


def recomputing_earlier_turn() -> bool:
    """True inside the pipeline run that recomputes an already-sent tail."""
    return _recomputing.get()


def prefix_replay_enabled() -> bool:
    """True when ``HEADROOM_PREFIX_MODE=replay``; ``track`` (default) otherwise."""
    mode = os.environ.get(PREFIX_MODE_ENV, "track").strip().lower() or "track"
    if mode not in PREFIX_MODES:
        if mode not in _warned_mode:
            _warned_mode.add(mode)
            logger.warning(
                "%s=%r is not one of %s; using 'track'", PREFIX_MODE_ENV, mode, PREFIX_MODES
            )
        return False
    return mode == "replay"


def replay_cache_mode() -> str:
    """``HEADROOM_REPLAY_CACHE``: ``memo``, ``recipe`` or ``none``.

    Unset, it is ``recipe`` under ``HEADROOM_PREFIX_MODE=replay`` (a stateless
    deployment keeps no text) and ``memo`` otherwise.
    """
    default = "recipe" if prefix_replay_enabled() else "memo"
    mode = os.environ.get(REPLAY_CACHE_ENV, "").strip().lower() or default
    if mode not in REPLAY_CACHE_MODES:
        if mode not in _warned_mode:
            _warned_mode.add(mode)
            logger.warning(
                "%s=%r is not one of %s; using %r",
                REPLAY_CACHE_ENV,
                mode,
                REPLAY_CACHE_MODES,
                default,
            )
        return default
    return mode


def _memo_budget_bytes() -> int:
    if replay_cache_mode() == "none":
        return 0
    raw = os.environ.get(REPLAY_MEMO_MB_ENV, "").strip()
    if not raw:
        return DEFAULT_REPLAY_MEMO_MB * 1024 * 1024
    try:
        mb = float(raw)
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using %d MB", REPLAY_MEMO_MB_ENV, raw, DEFAULT_REPLAY_MEMO_MB
        )
        mb = DEFAULT_REPLAY_MEMO_MB
    return max(0, int(mb * 1024 * 1024))


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)


class ReplayMemo:
    """Tail results by key, bounded by their JSON size; least recently used goes first."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._data: OrderedDict[str, tuple[list[dict[str, Any]], int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def size_bytes(self) -> int:
        return self._bytes

    def get(self, key: str, raw: list[dict[str, Any]] | None = None) -> list[dict[str, Any]] | None:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            self._data.move_to_end(key)
            return hit[0]

    def put(
        self, key: str, value: list[dict[str, Any]], raw: list[dict[str, Any]] | None = None
    ) -> None:
        from ..parser import CCR_RETRIEVAL_MARKER_RE

        text = _dumps(value)
        if CCR_RETRIEVAL_MARKER_RE.search(text):
            # The original behind a retrieval marker lives in the CCR store, on
            # its own clock. Recompute instead, so the router's cache can check
            # that the original is still retrievable.
            return
        size = len(text.encode())
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._data[key] = (value, size)
            self._bytes += size
            while self._bytes > self.max_bytes:
                _, (_, evicted) = self._data.popitem(last=False)
                self._bytes -= evicted


#: Bytes a RecipeMemo entry costs beyond its recipe: the 16-byte key and the
#: recipe as Python bytes objects plus the dict slot (measured).
_RECIPE_ENTRY_OVERHEAD = 150
#: Recipes up to this long are stored once and shared (few distinct ones exist).
_SHARED_RECIPE_BYTES = 8
_SHARED_RECIPES_MAX = 4096

#: Seconds a tail recipe stays after its last use (about the provider's
#: prompt-cache lifetime: a conversation idle longer pays a cache write anyway).
REPLAY_CACHE_IDLE_ENV = "HEADROOM_REPLAY_CACHE_IDLE_S"
DEFAULT_REPLAY_CACHE_IDLE_S = 3600


def _idle_seconds() -> float:
    raw = os.environ.get(REPLAY_CACHE_IDLE_ENV, "").strip()
    if not raw:
        return DEFAULT_REPLAY_CACHE_IDLE_S
    try:
        return max(0.0, float(raw))
    except ValueError:
        logger.warning(
            "%s=%r is not a number; using %d s",
            REPLAY_CACHE_IDLE_ENV,
            raw,
            DEFAULT_REPLAY_CACHE_IDLE_S,
        )
        return DEFAULT_REPLAY_CACHE_IDLE_S


class RecipeMemo:
    """Tail results as content-free recipes over the raw tail the client re-sends.

    The same contract as :class:`ReplayMemo` (``get``/``put`` by key, LRU by
    bytes), but an entry is a :mod:`headroom.cache.block_recipe` recipe from
    the raw tail's JSON to the compressed tail's JSON, under an HMAC of the
    key: offsets, counts and punctuation, no text. A tail whose result is not
    expressible that way is not kept, so it is recomputed (to the same bytes).

    Entries idle for ``idle_s`` seconds go away within another ``idle_s``:
    two generations, the older dropped whole at each rotation, so expiry
    costs nothing per entry. ``idle_s=0`` keeps entries until LRU eviction.
    """

    def __init__(self, max_bytes: int, idle_s: float | None = None) -> None:
        self.max_bytes = max_bytes
        self.idle_s = _idle_seconds() if idle_s is None else idle_s
        self._data: OrderedDict[bytes, bytes] = OrderedDict()
        self._old: OrderedDict[bytes, bytes] = OrderedDict()
        self._rotated = time.monotonic()
        self._bytes = 0
        self._lock = threading.Lock()
        # Short recipes repeat (most tails replay unchanged): keep one copy each.
        self._shared: dict[bytes, bytes] = {}

    @property
    def size_bytes(self) -> int:
        return self._bytes

    def get(self, key: str, raw: list[dict[str, Any]] | None = None) -> list[dict[str, Any]] | None:
        from .block_recipe import apply_json_value, unpack

        if raw is None or not (self._data or self._old):
            return None
        src = json.dumps(raw, ensure_ascii=False)
        k = self._key(key, src)
        with self._lock:
            self._expire_locked()
            hit = self._data.get(k)
            if hit is not None:
                self._data.move_to_end(k)
            else:
                hit = self._old.pop(k, None)
                if hit is None:
                    return None
                self._data[k] = hit
        value: list[dict[str, Any]] = apply_json_value(unpack(hit), src)
        return value

    @staticmethod
    def _key(key: str, src: str) -> bytes:
        """The memo key plus a digest of the tail exactly as sent.

        The source is the tail as the client sent it (its key order), which is
        also the order the compressed tail has, so a recipe is a few long
        spans. A tail re-sent with another key order is another entry.
        """
        from .block_recipe import keyed_bytes

        return keyed_bytes(key + hashlib.sha256(src.encode()).hexdigest())

    def put(
        self, key: str, value: list[dict[str, Any]], raw: list[dict[str, Any]] | None = None
    ) -> None:
        from .block_recipe import CCR_MARKER_RE, derive_later

        if raw is None:
            return
        out = json.dumps(value, ensure_ascii=False)
        if CCR_MARKER_RE.search(out):
            return  # see ReplayMemo.put
        src = json.dumps(raw, ensure_ascii=False)
        k = self._key(key, src)
        derive_later(lambda recipe: self._store(k, recipe), src, out, k, json_tree=True)

    def _store(self, k: bytes, recipe: bytes) -> None:
        size = len(recipe) + _RECIPE_ENTRY_OVERHEAD
        if size > self.max_bytes:
            return
        with self._lock:
            self._expire_locked()
            old = self._data.pop(k, None)
            if old is None:
                old = self._old.pop(k, None)
            if old is not None:
                self._bytes -= len(old) + _RECIPE_ENTRY_OVERHEAD
            if len(recipe) <= _SHARED_RECIPE_BYTES and (
                recipe in self._shared or len(self._shared) < _SHARED_RECIPES_MAX
            ):
                recipe = self._shared.setdefault(recipe, recipe)
            self._data[k] = recipe
            self._bytes += size
            while self._bytes > self.max_bytes:
                _, evicted = (self._old or self._data).popitem(last=False)
                self._bytes -= len(evicted) + _RECIPE_ENTRY_OVERHEAD

    def _expire_locked(self) -> None:
        """Drop the older generation once per ``idle_s`` (caller holds the lock)."""
        if not self.idle_s:
            return
        now = time.monotonic()
        if now - self._rotated < self.idle_s:
            return
        gone = list(self._old.values())
        if now - self._rotated >= 2 * self.idle_s:  # nothing used for two periods
            gone = [*gone, *self._data.values()]
            self._data = OrderedDict()
        self._bytes -= sum(len(v) + _RECIPE_ENTRY_OVERHEAD for v in gone)
        self._old, self._data = self._data, OrderedDict()
        self._shared.clear()  # entries keep their copies; only sharing restarts
        self._rotated = now


_memo: ReplayMemo | RecipeMemo | None = None
_memo_lock = threading.Lock()


def get_replay_memo() -> ReplayMemo | RecipeMemo | None:
    """The process memo, sized by ``HEADROOM_REPLAY_MEMO_MB``; None when that is 0.

    A :class:`RecipeMemo` under ``HEADROOM_REPLAY_CACHE=recipe``, a
    :class:`ReplayMemo` under ``memo``, none under ``none``.
    """
    global _memo
    budget = _memo_budget_bytes()
    if budget <= 0:
        return None
    kind: type[ReplayMemo] | type[RecipeMemo] = (
        RecipeMemo if replay_cache_mode() == "recipe" else ReplayMemo
    )
    with _memo_lock:
        if _memo is None or not isinstance(_memo, kind) or _memo.max_bytes != budget:
            _memo = kind(budget)
        return _memo


def memo_tenant(tenant_key: str, headers: Mapping[str, Any] | None) -> str:
    """Digest of the tenant header and the upstream credential, never the credential itself."""
    credential = ""
    if headers is not None:
        for name in _CREDENTIAL_HEADERS:
            value = headers.get(name)
            if isinstance(value, str) and value:
                credential = value.strip()
                break
    return hashlib.sha256(f"{tenant_key}\x00{credential}".encode()).hexdigest()


def replay_scope(tenant: str, pipeline: str, model: str, kwargs: Mapping[str, Any]) -> str:
    """Memo scope: the tenant digest plus every setting that changes a tail's output.

    The token counter is left out (same model, same counts; its repr may carry
    an object address).
    """
    settings = sorted((k, repr(v)) for k, v in kwargs.items() if k != "token_counter")
    return repr((tenant, pipeline, model, settings))


def _strip_cache_control(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if "cache_control" not in message and not isinstance(content, list):
        return message
    out = {k: v for k, v in message.items() if k != "cache_control"}
    if isinstance(content, list):
        blocks = []
        for block in content:
            if isinstance(block, dict):
                block = {k: v for k, v in block.items() if k != "cache_control"}
                inner = block.get("content")
                if isinstance(inner, list):
                    block["content"] = [
                        {k: v for k, v in b.items() if k != "cache_control"}
                        if isinstance(b, dict)
                        else b
                        for b in inner
                    ]
            blocks.append(block)
        out["content"] = blocks
    return out


def _restore_cache_control(client: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """Put the client's markers back on ``out`` at the client's positions.

    A block that compression removed (or string content it produced) loses
    its position; its marker then goes on the last block, or on the message,
    so the client's breakpoint is never dropped.
    """
    if "cache_control" in client:
        out["cache_control"] = client["cache_control"]
    c_blocks, o_blocks = client.get("content"), out.get("content")
    if not isinstance(c_blocks, list):
        return out
    for i, cb in enumerate(c_blocks):
        if not isinstance(cb, dict):
            continue
        ob = o_blocks[i] if isinstance(o_blocks, list) and i < len(o_blocks) else None
        if not isinstance(ob, dict):
            marker = cb.get("cache_control")
            if marker is not None:
                if isinstance(o_blocks, list) and o_blocks and isinstance(o_blocks[-1], dict):
                    o_blocks[-1]["cache_control"] = marker
                else:
                    out["cache_control"] = marker
            continue
        if "cache_control" in cb:
            ob["cache_control"] = cb["cache_control"]
        c_inner, o_inner = cb.get("content"), ob.get("content")
        if isinstance(c_inner, list) and isinstance(o_inner, list):
            for ci, oi in zip(c_inner, o_inner):
                if isinstance(ci, dict) and isinstance(oi, dict) and "cache_control" in ci:
                    oi["cache_control"] = ci["cache_control"]
    return out


def tail_spans(
    messages: list[dict[str, Any]], breaks: frozenset[int] = frozenset()
) -> list[tuple[int, int]]:
    """``(start, end)`` of each run of non-assistant messages, in order.

    ``breaks`` are indexes where a turn also ends before that message: a model
    turn the caller's view left out (a Gemini function call with no text).
    """
    spans, start = [], 0
    for i, m in enumerate(messages):
        if i in breaks and start < i:
            spans.append((start, i))
            start = i
        if m.get("role") in _ASSISTANT_ROLES:
            if start < i:
                spans.append((start, i))
            start = i + 1
    if start < len(messages):
        spans.append((start, len(messages)))
    return spans


def _chain(prev: str, messages: list[dict[str, Any]]) -> str:
    h = hashlib.sha256(prev.encode())
    h.update(_dumps(messages).encode())
    return h.hexdigest()


def replay_compress(
    messages: list[dict[str, Any]],
    run_pipeline: Callable[[list[dict[str, Any]], int], tuple[list[dict[str, Any]], Any]],
    *,
    memo: ReplayMemo | RecipeMemo | None = None,
    memo_scope: str = "",
    breaks: frozenset[int] = frozenset(),
) -> tuple[list[dict[str, Any]], Any]:
    """Compress ``messages`` so every re-sent message comes out as it did when it was new.

    ``run_pipeline(messages, frozen_count)`` runs the compression pipeline and
    returns ``(messages, result)``. ``memo_scope`` must name everything other
    than the messages that changes the pipeline's output (tenant, pipeline,
    model, options). Returns the final messages and the live tail's pipeline
    result (None when the request has no tail after its last assistant
    message).
    """
    stripped = [_strip_cache_control(m) for m in messages]
    out: list[dict[str, Any]] = []
    key = hashlib.sha256(memo_scope.encode()).hexdigest()
    last_result = None
    pos = 0
    for start, end in tail_spans(stripped, breaks):
        out.extend(copy.deepcopy(stripped[pos:start]))  # assistant messages pass through
        key = _chain(key, stripped[pos:end])
        live = end == len(stripped)
        raw_tail = stripped[start:end]
        cached = None if live or memo is None else memo.get(key, raw_tail)
        if cached is None:
            token = _recomputing.set(not live)
            try:
                compressed, result = run_pipeline(
                    out + copy.deepcopy(stripped[start:end]), len(out)
                )
            finally:
                _recomputing.reset(token)
            segment = compressed[start:]
            if len(compressed) != end:
                # The pipeline dropped or added messages; the tail cannot be lined
                # up with its input, so send it as received (still reproducible).
                logger.warning(
                    "prefix replay: pipeline returned %d messages for %d; "
                    "tail %d-%d sent uncompressed",
                    len(compressed),
                    end,
                    start,
                    end,
                )
                segment = copy.deepcopy(stripped[start:end])
            if memo is not None:
                # The live tail is next turn's first frozen tail.
                memo.put(key, segment, raw_tail)
            if live:
                last_result = result
        else:
            segment = cached
        out.extend(copy.deepcopy(segment))
        pos = end
    out.extend(copy.deepcopy(stripped[pos:]))
    final = [_restore_cache_control(c, o) for c, o in zip(messages, out)]
    return final, last_result


def replay_apply(
    apply: Callable[[list[dict[str, Any]], int], Any],
    messages: list[dict[str, Any]],
    *,
    tenant: str,
    pipeline: str,
    model: str,
    kwargs: Mapping[str, Any],
    use_memo: bool = True,
    breaks: frozenset[int] = frozenset(),
) -> Any:
    """Run ``apply(messages, frozen_message_count)`` (a pipeline's ``apply``) in replay mode.

    ``kwargs`` are the settings ``apply`` passes to the pipeline besides the
    messages; with ``tenant`` (see :func:`memo_tenant`) they scope the memo.
    Pass ``use_memo=False`` when the request carries per-message input the
    memo key cannot see (hook biases or vetoes). ``breaks``: see
    :func:`tail_spans`. Returns the live tail's
    ``TransformResult`` with ``messages`` set to the whole replayed request.
    """

    def run(msgs: list[dict[str, Any]], frozen: int) -> tuple[list[dict[str, Any]], Any]:
        res = apply(msgs, frozen)
        return res.messages, res

    final, result = replay_compress(
        messages,
        run,
        memo=get_replay_memo() if use_memo else None,
        memo_scope=replay_scope(tenant, pipeline, model, kwargs),
        breaks=breaks,
    )
    if result is None:
        # Nothing after the last assistant message: everything is frozen, the
        # pipeline only reports on it.
        result = apply(final, len(final))
    result.messages = final
    return result
