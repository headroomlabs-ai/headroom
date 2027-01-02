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

``track`` mode uses the same recomputation once, for a conversation whose
stored copy is gone (a break longer than the copy is kept, a restart, the
memory budget). Its turns were compressed tail by tail too, so the result is
normally what was sent before, and the provider's cache still matches. A turn
that was sent another way (raw under load, or before Kompress had loaded)
comes out different and is written to the cache again from there.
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
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from typing import Any

from ..exceptions import ReplayBudgetExceededError
from .compression_store import pin_request_entries, store_refused_this_pass

logger = logging.getLogger(__name__)

PREFIX_MODE_ENV = "HEADROOM_PREFIX_MODE"
REPLAY_MEMO_MB_ENV = "HEADROOM_REPLAY_MEMO_MB"
PREFIX_MODES = ("track", "replay")
DEFAULT_REPLAY_MEMO_MB = 256
# How long ``track`` mode may spend recomputing a conversation it has no copy of.
# It happens once per loss; past this, waiting costs more than the re-write.
LOST_PREFIX_BUDGET_SECONDS = 5.0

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


def _memo_budget_bytes() -> int:
    raw = os.environ.get(REPLAY_MEMO_MB_ENV, "").strip()
    if not raw:
        return DEFAULT_REPLAY_MEMO_MB * 1024 * 1024
    try:
        budget = int(float(raw) * 1024 * 1024)
    except (ValueError, OverflowError):  # not a number, nan, inf
        logger.warning(
            "%s=%r is not a finite memo size; using %d MB",
            REPLAY_MEMO_MB_ENV,
            raw,
            DEFAULT_REPLAY_MEMO_MB,
        )
        budget = DEFAULT_REPLAY_MEMO_MB * 1024 * 1024
    return max(0, budget)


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

    def get(self, key: str) -> list[dict[str, Any]] | None:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                return None
            self._data.move_to_end(key)
            return hit[0]

    def put(self, key: str, value: list[dict[str, Any]]) -> None:
        from ..ccr_files import FILE_HINT_PREFIX
        from ..parser import CCR_RETRIEVAL_MARKER_RE

        text = _dumps(value)
        if CCR_RETRIEVAL_MARKER_RE.search(text) or FILE_HINT_PREFIX in text:
            # The original behind a retrieval marker lives in the CCR store, and
            # behind a file hint in a file the sweep may remove, each on its own
            # clock. Recompute instead, so the router can check the original is
            # still retrievable or publish its file again.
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


_memo: ReplayMemo | None = None
_memo_lock = threading.Lock()


def get_replay_memo() -> ReplayMemo | None:
    """The process memo, sized by ``HEADROOM_REPLAY_MEMO_MB``; None when that is 0
    or in ``HEADROOM_STATE=none`` (a memo entry is compressed conversation text)."""
    from ..paths import retains_content

    global _memo
    budget = _memo_budget_bytes()
    if budget <= 0 or not retains_content():
        return None
    with _memo_lock:
        if _memo is None or _memo.max_bytes != budget:
            _memo = ReplayMemo(budget)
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


def _put_marker(holder: dict[str, Any], marker: Any) -> None:
    """Set ``holder``'s cache_control, unless it already holds a longer TTL."""
    held = holder.get("cache_control")
    if _ttl_seconds(held) > _ttl_seconds(marker):
        return
    holder["cache_control"] = marker


def _ttl_seconds(marker: Any) -> int:
    if not isinstance(marker, dict):
        return -1
    return 3600 if marker.get("ttl") == "1h" else 300


def _restore_cache_control(client: dict[str, Any], out: dict[str, Any]) -> dict[str, Any]:
    """Put the client's markers back on ``out`` at the client's positions.

    A block that compression removed (or string content it produced) loses
    its position; its marker then goes on the last block, or on the message,
    so the client's breakpoint is never dropped. When several markers land on
    one holder, the longest TTL stays: that boundary must last as long as the
    longest the client asked of any block folded into it.
    """
    if "cache_control" in client:
        _put_marker(out, client["cache_control"])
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
                    _put_marker(o_blocks[-1], marker)
                else:
                    _put_marker(out, marker)
            continue
        if "cache_control" in cb:
            _put_marker(ob, cb["cache_control"])
        c_inner, o_inner = cb.get("content"), ob.get("content")
        if not isinstance(c_inner, list):
            continue
        for j, ci in enumerate(c_inner):
            if not isinstance(ci, dict) or "cache_control" not in ci:
                continue
            # A sub-block that compression folded away hands its marker to the
            # last surviving sub-block, or to the block when none is left.
            oi = o_inner[j] if isinstance(o_inner, list) and j < len(o_inner) else None
            if not isinstance(oi, dict) and isinstance(o_inner, list) and o_inner:
                oi = o_inner[-1]
            _put_marker(oi if isinstance(oi, dict) else ob, ci["cache_control"])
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


def skipped_in_replay(obj: Any) -> bool:
    """True when replay mode is on and ``obj`` declares ``prefix_stable =
    False``: its output for message i may depend on more than messages 0..i,
    so it must not run when the whole history is re-run every turn."""
    return getattr(obj, "prefix_stable", True) is False and prefix_replay_enabled()


def warn_prefix_unstable(hooks: Iterable[Any], extensions: Iterable[Any]) -> list[str]:
    """In replay mode, log once which turn hooks and pipeline extensions are
    skipped because they set ``prefix_stable = False``; return their names.

    Replay mode re-runs hooks and send stages over the whole history on every
    turn. That returns the prefix an earlier turn returned only when each
    one's output for message i depends on messages 0..i alone, the same bytes
    in any process. One that cannot promise it declares ``prefix_stable =
    False`` and is skipped, so the warning is logged at startup, not per
    request."""
    if not prefix_replay_enabled():
        return []
    # One object can be both a compression hook and a pipeline extension.
    names = list(
        dict.fromkeys(
            str(getattr(obj, "name", None) or type(obj).__name__)
            for obj in (*hooks, *extensions)
            if getattr(obj, "prefix_stable", True) is False
        )
    )
    if names:
        logger.warning(
            "%s=replay: skipping %s, which declare prefix_stable = False (their message "
            "rewrites cannot be reproduced each turn); use %s=track to run them",
            PREFIX_MODE_ENV,
            ", ".join(names),
            PREFIX_MODE_ENV,
        )
    return names


def _chain(prev: str, messages: list[dict[str, Any]]) -> str:
    h = hashlib.sha256(prev.encode())
    h.update(_dumps(messages).encode())
    return h.hexdigest()


def replay_compress(
    messages: list[dict[str, Any]],
    run_pipeline: Callable[[list[dict[str, Any]], int], tuple[list[dict[str, Any]], Any]],
    *,
    memo: ReplayMemo | None = None,
    memo_scope: str = "",
    breaks: frozenset[int] = frozenset(),
    budget_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], Any]:
    """Compress ``messages`` so every re-sent message comes out as it did when it was new.

    ``run_pipeline(messages, frozen_count)`` runs the compression pipeline and
    returns ``(messages, result)``. ``memo_scope`` must name everything other
    than the messages that changes the pipeline's output (tenant, pipeline,
    model, options). Returns the final messages and the live tail's pipeline
    result (None when the request has no tail after its last assistant
    message). Raises ``ReplayBudgetExceededError`` when earlier tails take longer
    than ``budget_seconds``.
    """
    # One pin scope for the whole request: a later tail's CCR write must not
    # evict an entry an earlier tail's forwarded marker points at.
    with pin_request_entries():
        return _replay_tails(messages, run_pipeline, memo, memo_scope, breaks, budget_seconds)


def _replay_tails(
    messages: list[dict[str, Any]],
    run_pipeline: Callable[[list[dict[str, Any]], int], tuple[list[dict[str, Any]], Any]],
    memo: ReplayMemo | None,
    memo_scope: str,
    breaks: frozenset[int],
    budget_seconds: float | None,
) -> tuple[list[dict[str, Any]], Any]:
    stripped = [_strip_cache_control(m) for m in messages]
    out: list[dict[str, Any]] = []
    key = hashlib.sha256(memo_scope.encode()).hexdigest()
    last_result = None
    pos = 0
    started = time.monotonic()
    slowest = 0.0
    for start, end in tail_spans(stripped, breaks):
        out.extend(copy.deepcopy(stripped[pos:start]))  # assistant messages pass through
        key = _chain(key, stripped[pos:end])
        live = end == len(stripped)
        cached = None if live or memo is None else memo.get(key)
        if cached is None:
            # A run cannot be interrupted, so expect the next to take as long
            # as the slowest so far.
            run_started = time.monotonic()
            if budget_seconds is not None and run_started - started + slowest > budget_seconds:
                raise ReplayBudgetExceededError(
                    f"recomputing the prefix stopped after {budget_seconds:g} s, "
                    f"at message {start} of {len(stripped)}"
                )
            token = _recomputing.set(not live)
            try:
                compressed, result = run_pipeline(
                    out + copy.deepcopy(stripped[start:end]), len(out)
                )
            finally:
                _recomputing.reset(token)
            slowest = max(slowest, time.monotonic() - run_started)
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
            if memo is not None and not store_refused_this_pass():
                # The live tail is next turn's first frozen tail. After a CCR
                # refusal it may hold a fallback that is only right while the
                # store is full.
                memo.put(key, segment)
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
    budget_seconds: float | None = None,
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
        budget_seconds=budget_seconds,
    )
    if result is None:
        # Nothing after the last assistant message: everything is frozen, the
        # pipeline only reports on it.
        result = apply(final, len(final))
    result.messages = final
    return result
