"""Integration: Mechanism B (read maturation) cache behaviour, through the
REAL Anthropic handler, across a multi-turn session.

The held Read is cached with its turn: the client's breakpoints are forwarded
where the client put them, and the Read matures once its file quiesces even
though the provider-confirmed prefix has moved past it by then. The unit
tests in ``test_read_maturation.py`` call the manager in isolation with
``frozen_message_count=0``; the live test in ``test_live/`` does a
2-request hold->mature with no intermediate turns. Neither exercises the
realistic path where a held Read sits across several turns while the prefix
tracker advances ``frozen_message_count`` from the provider's reported cache
usage.

This is a regression test for that path. It drives the real handler with a
mocked upstream that echoes the cache usage Anthropic would report (caching
everything up to the breakpoint the handler chose, system blocks included),
so the prefix tracker advances exactly as in production. It then asserts,
directly on the FORWARDED bytes:

1. the client's breakpoint is forwarded where the client put it on every
   turn, including the turns that hold the Read;
2. the mechanism actually engages: the Read is held verbatim while the file
   is active, then matures into a CCR marker once it quiesces, in that order.

Note on cache-state isolation: the CCR store is persistent (SQLite at
~/.headroom/ccr_store.db by default) and shared across processes, so stale
entries from prior runs can perturb maturation timing. Run against a clean
store for deterministic results.
"""

from __future__ import annotations

import copy
import json

import pytest

pytest.importorskip("fastapi")

import httpx
from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app

MODEL = "claude-haiku-4-5-20251001"
SYSTEM = [
    {
        "type": "text",
        "text": "You are a coding assistant. Be terse. " * 200,
        "cache_control": {"type": "ephemeral"},
    }
]
READ_TOOL = {
    "name": "Read",
    "description": "Read a file",
    "input_schema": {
        "type": "object",
        "properties": {"file_path": {"type": "string"}},
        "required": ["file_path"],
    },
}
READ_ID = "toolu_r1"
# Big enough to dominate message tokens and clear the maturation min-size gate.
BIG = "".join(f"  {i}\tdef f_{i}(): return {i}  # line {i}\n" for i in range(700))


def _read_pair(tail: bool) -> list[dict]:
    tr = {"type": "tool_result", "tool_use_id": READ_ID, "content": BIG}
    if tail:
        tr["cache_control"] = {"type": "ephemeral"}
    return [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": READ_ID,
                    "name": "Read",
                    "input": {"file_path": "/x/foo.py"},
                }
            ],
        },
        {"role": "user", "content": [tr]},
    ]


def _quiet_pair(i: int, tail: bool) -> list[dict]:
    u = {"type": "text", "text": f"Unrelated question {i}: what is {i}+{i}?"}
    if tail:
        u["cache_control"] = {"type": "ephemeral"}
    return [
        {"role": "assistant", "content": [{"type": "text", "text": str(2 * i)}]},
        {"role": "user", "content": [u]},
    ]


def _convo(nquiet: int) -> list[dict]:
    """Read of /x/foo.py followed by ``nquiet`` turns that never touch it.
    The Claude-Code-style tail breakpoint rides the newest user block."""
    msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Read /x/foo.py"}]}]
    msgs += _read_pair(tail=(nquiet == 0))
    for i in range(1, nquiet + 1):
        msgs += _quiet_pair(i, tail=(i == nquiet))
    return msgs


def _busy_convo(nquiet: int) -> list[dict]:
    """``_convo`` with a large JSON Bash output before the Read and on every
    quiet turn, as in a real coding session. The router compresses those, and
    a compression run is what marks the held Read as locally replayable, so
    the frozen count follows the provider's cache past it."""

    def bash(tid: str) -> list[dict]:
        out = json.dumps([{"path": f"src/{tid}_{j}.py", "size": j} for j in range(300)])
        return [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": "ls"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": tid, "content": out}],
            },
        ]

    msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Read /x/foo.py"}]}]
    msgs += bash("toolu_b0") + _read_pair(tail=False)
    for i in range(1, nquiet + 1):
        msgs += bash(f"toolu_b{i}")
    msgs[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return msgs


def _breakpoint_index(messages: list[dict]) -> int:
    """Index of the last message carrying a cache_control block (-1 if none).
    Anthropic caches everything up to AND INCLUDING this message."""
    bp = -1
    for i, m in enumerate(messages):
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(b, dict) and "cache_control" in b for b in c):
            bp = i
    return bp


def _read_result_content(message: dict) -> str | None:
    c = message.get("content")
    if isinstance(c, list):
        for b in c:
            if (
                isinstance(b, dict)
                and b.get("type") == "tool_result"
                and b.get("tool_use_id") == READ_ID
            ):
                return b.get("content")
    return None


def _est_tokens(message: dict) -> int:
    return max(1, len(str(message.get("content", ""))) // 4)


def test_held_read_keeps_client_breakpoint_then_matures(monkeypatch):
    # Isolate the CCR store: it is persistent (SQLite) and shared across
    # processes by default, so stale entries from other runs would perturb
    # maturation timing and make this test non-deterministic. The in-memory
    # backend gives a pristine store per test.
    from headroom.cache.compression_store import reset_compression_store

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()

    # Match the real proxy: cache machinery ON (the prefix tracker + compression
    # cache are what maturation's hold/frozen-count logic depends on). Disabling
    # them masks the behavior under test.
    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    # The provider confirms no cache (as after a lapse), so nothing is frozen
    # and a quiet Read may mature. Once the provider has cached it, it stays
    # verbatim instead: test_read_inside_the_cached_prefix_stays_verbatim.
    forwarded = _drive_session(config, n_turns=7, session_id="nobust-1", cache_hits=False)

    assert forwarded, "no requests were forwarded"

    # Per-turn classification of the Read's forwarded form.
    held_verbatim = []  # turns where the Read is forwarded verbatim (held)
    matured = []  # turns where the Read has become a CCR marker
    for turn, msgs in enumerate(forwarded):
        for m in msgs:
            content = _read_result_content(m)
            if content is None:
                continue
            if content == BIG:
                held_verbatim.append(turn)
            elif "Retrieve original: hash=" in content:
                matured.append(turn)

    # INVARIANT 1: the client's breakpoint is forwarded where the client put
    # it. This used to be the opposite ("the verbatim Read is never
    # cache-written"): the handler moved the breakpoint in front of the held
    # Read, which dropped Claude Code's tail breakpoint for the whole hold and
    # re-sent the Read and everything after it uncached on every held turn, to
    # save one cache write of the Read. The held Read is now cached with its
    # turn.
    moved = [
        turn
        for turn, msgs in enumerate(forwarded)
        if _breakpoint_index(msgs) != _breakpoint_index(_convo(turn))
    ]
    assert not moved, f"client cache breakpoint moved or dropped on turn(s) {moved}"

    # INVARIANT 2 (mechanism actually engages): the Read is held verbatim while
    # the file is active, then matures once it quiesces. Guards against a
    # vacuous pass where maturation silently no-ops.
    assert held_verbatim, "expected the fresh Read to be held verbatim on early turns"
    assert matured, "expected the Read to mature into a CCR marker after quiescing"
    # The matured marker only appears AFTER the verbatim hold (ordering).
    assert min(matured) > max(held_verbatim), (
        f"maturation must follow the hold: held={held_verbatim} matured={matured}"
    )


def _drive_session(
    config,
    n_turns: int,
    session_id: str,
    saved_out: list[int] | None = None,
    fresh_out: list[int] | None = None,
    convo=_convo,
    cache_hits: bool = True,
    tools: list[dict] | None = None,
    totals_out: list[int] | None = None,
) -> list[list[dict]]:
    """Drive ``n_turns`` cumulative turns of ``convo`` through the real handler
    with a mocked upstream; return the forwarded message arrays per turn. When
    ``saved_out`` is given, each turn's emitted ``x-headroom-tokens-saved`` is
    appended to it. The upstream caches up to the handler's breakpoint, or
    reports no cache at all when ``cache_hits`` is False. When ``totals_out`` is
    given, the funnel's running ``tokens_saved_total`` is appended after each
    turn, and ``fresh_out`` likewise gets its running new-input
    (``new_input_saved_tokens_total``) figure."""
    app = create_app(config)
    forwarded: list[list[dict]] = []
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        original_retry = proxy._retry_request

        async def _mock_upstream(method, url, headers, body, stream=False, **kwargs):
            msgs = body.get("messages", []) or []
            forwarded.append(copy.deepcopy(msgs))
            bp = _breakpoint_index(msgs)
            sys_tokens = sum(
                max(1, len(str(b.get("text", ""))) // 4)
                for b in (body.get("system") or [])
                if isinstance(b, dict)
            )
            cached = sys_tokens + (sum(_est_tokens(m) for m in msgs[: bp + 1]) if bp >= 0 else 0)
            if not cache_hits:
                cached = 0
            return httpx.Response(
                200,
                json={
                    "id": "msg_x",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok"}],
                    "usage": {
                        "input_tokens": 20,
                        "output_tokens": 2,
                        "cache_read_input_tokens": cached,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _mock_upstream
        try:
            for n in range(n_turns):
                r = client.post(
                    "/v1/messages",
                    headers={
                        "x-api-key": "test-key",
                        "anthropic-version": "2023-06-01",
                        "x-headroom-session-id": session_id,
                        "content-type": "application/json",
                    },
                    json={
                        "model": MODEL,
                        "max_tokens": 20,
                        "system": SYSTEM,
                        "tools": tools or [READ_TOOL],
                        "messages": convo(n),
                    },
                )
                assert r.status_code == 200, f"turn {n}: {r.text[:300]}"
                if saved_out is not None:
                    saved_out.append(int(r.headers.get("x-headroom-tokens-saved", 0)))
                if totals_out is not None:
                    totals_out.append(int(proxy.metrics.tokens_saved_total))
                if fresh_out is not None:
                    fresh_out.append(int(proxy.metrics.new_input_saved_tokens_total))
        finally:
            proxy._retry_request = original_retry
    return forwarded


def _first_matured_turn(forwarded: list[list[dict]]) -> int | None:
    """The first turn index whose forwarded Read is a CCR marker."""
    for turn, msgs in enumerate(forwarded):
        for m in msgs:
            content = _read_result_content(m)
            if content and "Retrieve original: hash=" in content:
                return turn
    return None


def test_read_cached_with_its_turn_stays_verbatim(monkeypatch):
    """In a session whose tool output compresses, the frozen count follows the
    provider's cache past the held Read from the next request on. The Read is
    then left verbatim for good: maturing it would re-write everything after it
    at the cache-write rate, which costs more than the Read saves."""
    from headroom.cache.compression_store import reset_compression_store
    from headroom.transforms.read_maturation import ReadMaturationManager

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()

    frozen_seen: list[int] = []
    apply = ReadMaturationManager.apply

    def _recording_apply(self, messages, frozen_message_count=0):
        frozen_seen.append(frozen_message_count)
        return apply(self, messages, frozen_message_count=frozen_message_count)

    monkeypatch.setattr(ReadMaturationManager, "apply", _recording_apply)

    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    forwarded = _drive_session(config, n_turns=7, session_id="cached-read-1", convo=_busy_convo)

    moved = [
        turn
        for turn, msgs in enumerate(forwarded)
        if _breakpoint_index(msgs) != _breakpoint_index(_busy_convo(turn))
    ]
    assert not moved, f"client cache breakpoint moved or dropped on turn(s) {moved}"
    read_at = 4  # the Read's tool_result message in _busy_convo
    assert all(f > read_at for f in frozen_seen[1:]), (
        f"fixture must cache the held Read: frozen counts {frozen_seen}"
    )
    assert _first_matured_turn(forwarded) is None, "a cached Read was matured"


DEFERRED_TOOL = {
    "name": "mcp__notes__search",
    "description": "Search notes",
    "defer_loading": True,
    "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
}


def _tool_search_convo(nquiet: int) -> list[dict]:
    """``_busy_convo`` after a ToolSearch whose result holds only tool_reference
    blocks, as Claude Code loads deferred tools. Such textless results are
    stable; tests must not rely on them stopping the local replay window."""
    msgs = _busy_convo(nquiet)
    search = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_ts",
                    "name": "ToolSearch",
                    "input": {"query": "notes"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_ts",
                    "content": [{"type": "tool_reference", "tool_name": DEFERRED_TOOL["name"]}],
                }
            ],
        },
    ]
    return msgs[:1] + search + msgs[1:]


def _without_cache_control(messages: list[dict]) -> list[dict]:
    return json.loads(
        json.dumps(messages),
        object_hook=lambda d: {k: v for k, v in d.items() if k != "cache_control"},
    )


def _prefix_rewrites(forwarded: list[list[dict]]) -> list[int]:
    """Turns whose forwarded messages do not start with the previous turn's.
    The mock caches each turn through its last message, so any such turn
    re-writes the provider cache. Breakpoints move every turn and are ignored."""
    rewrites = []
    for turn in range(1, len(forwarded)):
        prev = _without_cache_control(forwarded[turn - 1])
        if _without_cache_control(forwarded[turn])[: len(prev)] != prev:
            rewrites.append(turn)
    return rewrites


def _record_pipeline_freeze(monkeypatch) -> list[int]:
    from headroom.proxy import session_engine

    seen: list[int] = []
    prepare = session_engine.prepare_turn

    def _recording_prepare(*args, **kwargs):
        prep = prepare(*args, **kwargs)
        seen.append(prep.frozen_message_count)
        return prep

    monkeypatch.setattr(session_engine, "prepare_turn", _recording_prepare)
    return seen


@pytest.mark.parametrize(
    ("convo", "tools", "pipeline_stop"),
    [
        # Both input shapes exercise the same explicitly bounded local cache.
        (_convo, [READ_TOOL], 2),
        (_tool_search_convo, [READ_TOOL, DEFERRED_TOOL], 2),
    ],
    ids=["quiet", "tool-reference"],
)
@pytest.mark.parametrize("cache_hits", [True, False], ids=["provider-cached", "provider-uncached"])
def test_read_inside_the_cached_prefix_stays_verbatim(
    monkeypatch, convo, tools, pipeline_stop, cache_hits
):
    """By the time the Read's file quiesces the provider has cached it, so
    maturing it would re-write the cache from the Read onward. The pipeline's
    own freeze stops below the Read here; maturation must follow the
    provider-confirmed floor that finalize_turn replays instead. The uncached
    control must still mature, so retaining the Read cannot pass vacuously."""
    from headroom.cache.compression_cache import CompressionCache
    from headroom.cache.compression_store import reset_compression_store
    from headroom.transforms.read_maturation import ReadMaturationManager

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    # Explicitly model a local replay window shorter than the provider's
    # confirmed prefix (e.g. after local cache eviction). Keep real preparation
    # and tracking; do not depend on any particular tool-result shape being a
    # cache miss. Textless ToolSearch results are legitimately stable now.
    compute_frozen = CompressionCache.compute_frozen_count

    def _bounded_local_replay(self, messages):
        return min(compute_frozen(self, messages), pipeline_stop)

    monkeypatch.setattr(CompressionCache, "compute_frozen_count", _bounded_local_replay)
    pipeline_freeze = _record_pipeline_freeze(monkeypatch)
    maturation_freeze: list[int] = []
    apply = ReadMaturationManager.apply

    def _recording_apply(self, messages, frozen_message_count=0):
        maturation_freeze.append(frozen_message_count)
        return apply(self, messages, frozen_message_count=frozen_message_count)

    monkeypatch.setattr(ReadMaturationManager, "apply", _recording_apply)
    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )

    forwarded = _drive_session(
        config,
        n_turns=8,
        session_id="cached-read-2",
        convo=convo,
        tools=tools,
        cache_hits=cache_hits,
    )

    assert pipeline_freeze and max(pipeline_freeze) <= pipeline_stop, (
        f"fixture must keep the pipeline freeze below the Read: {pipeline_freeze}"
    )
    assert len(forwarded) == 8, "every turn must reach the upstream"
    read_at = next(i for i, msg in enumerate(convo(0)) if _read_result_content(msg) is not None)
    assert pipeline_stop <= read_at, "the local replay window must exclude the held Read"
    if not cache_hits:
        assert maturation_freeze and not any(maturation_freeze)
        assert _first_matured_turn(forwarded) is not None, "uncached control never matured"
        return
    assert len(maturation_freeze) == 8 and all(f > read_at for f in maturation_freeze[1:]), (
        f"provider-confirmed maturation floor must protect the Read: {maturation_freeze}"
    )
    assert all(_read_result_content(msgs[read_at]) == BIG for msgs in forwarded), (
        "the held Read must remain present and verbatim on every turn"
    )
    assert _first_matured_turn(forwarded) is None, "a cached Read was matured"
    assert not _prefix_rewrites(forwarded), "the forwarded cached prefix changed"


def test_quiesce_turns_config_is_honored(monkeypatch):
    """`quiesce_turns` must be runtime-configurable end-to-end: a fresh Read of
    /x/foo.py matures `quiesce_turns` quiet turns after it appears (the convo
    builds one quiet assistant turn per step, and the Read sits at assistant
    turn 1). With quiesce_turns=2 it must mature at turn 2 — not the built-in
    default of 5. Currently the handler hardcodes ReadMaturationConfig(enabled=
    True), ignoring the configured value, so this fails (matures at 5)."""
    from headroom.cache.compression_store import reset_compression_store

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()

    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    forwarded = _drive_session(config, n_turns=4, session_id="quiesce-cfg-1", cache_hits=False)
    first = _first_matured_turn(forwarded)
    assert first == 2, (
        f"expected the Read to mature at turn 2 with quiesce_turns=2, "
        f"but first matured at turn {first} (handler ignored the configured value)"
    )


def test_read_maturation_knobs_from_env(monkeypatch):
    """Operators must be able to tune maturation via env vars (the pilot
    playbook says 'pick quiesce_turns')."""
    from headroom.proxy.server import _MULTI_WORKER_CONFIG_ENV, _proxy_config_from_env

    # _proxy_config_from_env short-circuits on a prebuilt multi-worker JSON
    # config and ignores the HEADROOM_* vars entirely. Clear it so this test
    # actually exercises the env-var parsing path it claims to (and isn't
    # poisoned by a leaked HEADROOM_PROXY_CONFIG_JSON from another test).
    monkeypatch.delenv(_MULTI_WORKER_CONFIG_ENV, raising=False)

    monkeypatch.setenv("HEADROOM_READ_MATURATION", "1")
    monkeypatch.setenv("HEADROOM_ROLLOUT_CHANNEL", "beta")
    monkeypatch.setenv("HEADROOM_READ_MATURATION_QUIESCE_TURNS", "3")
    monkeypatch.setenv("HEADROOM_READ_MATURATION_MAX_HOLD_TURNS", "10")
    monkeypatch.setenv("HEADROOM_READ_MATURATION_MIN_SIZE_BYTES", "4096")

    cfg = _proxy_config_from_env()

    assert cfg.read_maturation is True
    assert cfg.read_maturation_quiesce_turns == 3
    assert cfg.read_maturation_max_hold_turns == 10
    assert cfg.read_maturation_min_size_bytes == 4096


def test_read_maturation_env_cannot_bypass_stable_rollout(monkeypatch):
    """Every env-driven server composition root must enforce the beta gate."""
    from headroom.proxy.server import _MULTI_WORKER_CONFIG_ENV, _proxy_config_from_env

    monkeypatch.delenv(_MULTI_WORKER_CONFIG_ENV, raising=False)
    monkeypatch.setenv("HEADROOM_READ_MATURATION", "1")
    monkeypatch.setenv("HEADROOM_ROLLOUT_CHANNEL", "stable")

    cfg = _proxy_config_from_env()

    assert cfg.read_maturation is False
    assert cfg.rollout is not None
    assert cfg.rollout.decision("read_maturation").reason.value == "blocked_by_channel"


def test_a_replayed_marker_counts_every_turn_but_is_new_input_once(monkeypatch):
    """A matured Read follows the same rule as every other removal.

    Later turns forward the marker instead of the verbatim Read, so each of
    those requests really is that much smaller and emits the saving again. But
    it is the SAME removal: only the turn that matured it is compression of
    new input; on the others the funnel prices it as replayed history.
    """
    from headroom.cache.compression_store import reset_compression_store

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()

    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    fresh: list[int] = []
    forwarded = _drive_session(
        config,
        n_turns=5,
        session_id="first-appearance-1",
        saved_out=saved,
        fresh_out=fresh,
        cache_hits=False,
    )

    first = _first_matured_turn(forwarded)
    assert first is not None, "the Read never matured, so there is nothing to replay"
    replays = saved[first + 1 :]
    assert replays, "expected at least one replay turn after maturation"

    assert saved[first] > 0, "the maturing turn booked nothing"
    assert min(replays) >= saved[first] * 0.8, (
        f"replay turns stopped counting the marker: matured turn saved {saved[first]}, "
        f"replay turns saved {replays}"
    )
    matured_as_new_input = fresh[first] - (fresh[first - 1] if first else 0)
    assert matured_as_new_input >= saved[first] * 0.8, (
        f"the maturing turn was not booked as compression of new input: {fresh}"
    )
    assert fresh[-1] - fresh[first] < saved[first] * 0.2, (
        f"replay turns were booked as compression of new input again: {fresh}"
    )


READ2_ID = "toolu_r2"
BIG2 = BIG.replace("def f_", "def g_")


def _two_reads_convo(nquiet: int) -> list[dict]:
    """Read of /x/foo.py, then on the next turn a Read of /x/bar.py, then
    ``nquiet`` quiet turns. The two Reads quiesce, and so mature, on
    consecutive requests."""

    def read(tid: str, path: str, content: str, tail: bool) -> list[dict]:
        tr: dict = {"type": "tool_result", "tool_use_id": tid, "content": content}
        if tail:
            tr["cache_control"] = {"type": "ephemeral"}
        return [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": tid, "name": "Read", "input": {"file_path": path}}
                ],
            },
            {"role": "user", "content": [tr]},
        ]

    msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Read both files"}]}]
    msgs += read(READ_ID, "/x/foo.py", BIG, tail=(nquiet == 0))
    if nquiet >= 1:
        msgs += read(READ2_ID, "/x/bar.py", BIG2, tail=(nquiet == 1))
    for i in range(2, nquiet + 1):
        msgs += _quiet_pair(i, tail=(i == nquiet))
    return msgs


def _matured_turn(forwarded: list[list[dict]], tool_use_id: str) -> int | None:
    for turn, msgs in enumerate(forwarded):
        for m in msgs:
            for b in m.get("content") or []:
                if (
                    isinstance(b, dict)
                    and b.get("type") == "tool_result"
                    and b.get("tool_use_id") == tool_use_id
                    and "Retrieve original: hash=" in str(b.get("content"))
                ):
                    return turn
    return None


def test_consecutive_maturations_each_reach_the_running_total(monkeypatch):
    """Two Reads maturing on consecutive requests are each new input once.

    The second request replays the first Read's marker and matures the second
    Read; only the second Read is new input there, and replay turns after both
    add about nothing (#5069 follow-up). Asserted on the funnel's real running
    totals, with optimization on and no outcome spy.
    """
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    reset_conversation_savings()

    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    totals: list[int] = []
    novel: list[int] = []
    forwarded = _drive_session(
        config,
        n_turns=6,
        session_id="consecutive-maturation-1",
        saved_out=saved,
        convo=_two_reads_convo,
        cache_hits=False,
        totals_out=totals,
        fresh_out=novel,
    )

    # Request totals are each request's own saving.
    assert [b - a for a, b in zip([0, *totals], totals, strict=False)] == saved, totals
    first = _matured_turn(forwarded, READ_ID)
    second = _matured_turn(forwarded, READ2_ID)
    assert first is not None and second is not None, (first, second, saved)
    assert second == first + 1, f"setup: Reads must mature back to back ({first}, {second})"

    booked = [b - a for a, b in zip([0, *novel], novel, strict=False)]
    assert booked[first] > 0, f"first maturation booked nothing: {booked}"
    # The two Reads are the same size, so each maturation books about as much.
    assert booked[second] > booked[first] * 0.5, (
        f"second maturation lost from the running total: booked per turn {booked}, "
        f"emitted per request {saved}"
    )
    # Each removal still books once: replay turns after both add ~nothing.
    assert max(booked[second + 1 :], default=0) < booked[first] * 0.2, booked


@pytest.mark.parametrize("cache_hits", [True, False])
def test_resending_the_first_request_does_not_re_book_a_matured_read(monkeypatch, cache_hits):
    """A Read that matures on a conversation's first request books once.

    A client can arrive with a transcript whose Read is already quiet, so it
    matures right away. An exact resend has no parent turn either, so it is
    measured from zero again. It still removes the Read on the wire, so its
    request total is that removal, but the Read was already credited as new
    input and is priced as replay. The turn that extends the transcript is
    measured from the full total.
    """
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    reset_conversation_savings()

    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    totals: list[int] = []
    novel: list[int] = []
    forwarded = _drive_session(
        config,
        n_turns=3,
        session_id=f"first-turn-resend-{cache_hits}",
        saved_out=saved,
        convo=lambda n: _convo(3 if n < 2 else 4),
        cache_hits=cache_hits,
        totals_out=totals,
        fresh_out=novel,
    )

    assert _matured_turn(forwarded, READ_ID) == 0, "setup: the Read must mature at once"
    assert _matured_turn(forwarded[1:], READ_ID) == 0, "setup: the resend must replay it"
    assert saved[0] > 0 and totals[0] == saved[0], (saved, totals)
    # Each request reports its actual wire removal, the replayed marker included.
    assert min(saved[1:]) >= saved[0] * 0.8, f"a replay turn stopped counting the Read: {saved}"
    assert [totals[0], totals[1] - totals[0], totals[2] - totals[1]] == saved, (saved, totals)
    assert novel[0] == saved[0], (saved, novel)
    assert novel[1] - novel[0] < saved[0] * 0.2, f"resend counted the Read as new: {novel}"
    assert novel[2] == novel[1], f"the continuation counted the prefix as new: {novel}"


def _bulk_then_read_convo(nquiet: int) -> list[dict]:
    """``_convo`` behind a large JSON Bash output, so every turn's total
    already holds more router compression than the Read is worth."""
    rows = [{"id": i, "status": "ok", "service": "api", "region": "eu"} for i in range(900)]
    bash = [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_bulk", "name": "Bash", "input": {"command": "ls"}}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_bulk", "content": json.dumps(rows)}
            ],
        },
    ]
    msgs = _convo(nquiet)
    return [msgs[0], *bash, *msgs[1:]]


@pytest.mark.parametrize(
    ("convo", "requests"),
    [
        # nothing else compressed: the Read matures on the third request
        (_convo, [0, 1, 2, 2, 3]),
        # the parent turn already holds more compression than the Read
        (_bulk_then_read_convo, [0, 1, 2, 2, 3]),
        # the parent turn already holds another matured Read
        (_two_reads_convo, [0, 1, 2, 3, 3, 4]),
    ],
)
def test_resending_a_later_turn_does_not_re_book_a_matured_read(monkeypatch, convo, requests):
    """A resend of the turn that matured a Read books nothing.

    The resend is measured from the turn before the maturation, whose total
    does not hold the marker, although the removal was already booked. Nor
    may the turn that then extends the transcript book it again.
    """
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    reset_conversation_savings()

    config = ProxyConfig(
        optimize=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    totals: list[int] = []
    novel: list[int] = []
    forwarded = _drive_session(
        config,
        n_turns=len(requests),
        session_id=f"later-resend-{convo.__name__}",
        saved_out=saved,
        convo=lambda n: convo(requests[n]),
        cache_hits=False,
        totals_out=totals,
        fresh_out=novel,
    )

    # The resend keeps its own request total; only the split says it is replay.
    assert [b - a for a, b in zip([0, *totals], totals, strict=False)] == saved, totals
    resend = next(i for i in range(1, len(requests)) if requests[i] == requests[i - 1])
    matured = resend - 1
    newest = READ2_ID if convo is _two_reads_convo else READ_ID
    assert _matured_turn(forwarded, newest) == matured, ("setup", saved, totals)
    booked = [b - a for a, b in zip([0, *novel], novel, strict=False)]
    assert booked[matured] > 0, f"the maturation booked nothing: {booked}"
    if convo is _bulk_then_read_convo:
        assert novel[matured - 1] > booked[matured], f"setup: parent holds too little: {totals}"
    assert booked[resend:] == [0] * (len(requests) - resend), (
        f"counted the Read as new again: {novel}"
    )


def test_a_matured_read_recovering_from_an_offset_is_not_new_input(monkeypatch):
    """A credited Read stays credited while something else offsets it.

    A turn hook adds a tool for one turn after the Read matured. That request
    removes less on the wire, so it books less. The next request recovers the
    difference in its total, but the Read was already new input once, so the
    recovery is priced as replay.
    """
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy import turn_hooks
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    reset_conversation_savings()
    offset_turn = 3
    added: list[int] = []

    class _TemporaryTool:
        name = "temporary-tool"
        turn = 0

        def on_request(self, ctx):
            if self.turn == offset_turn:
                tools = [
                    *ctx.tools,
                    {
                        "name": "note",
                        "description": "temporary note " * 1500,
                        "input_schema": {"type": "object"},
                    },
                ]
                added.append(ctx.count_tools(tools) - ctx.count_tools(ctx.tools))
                ctx.tools = tools
            self.turn += 1

    monkeypatch.setattr(turn_hooks, "_hooks", [_TemporaryTool()])
    config = ProxyConfig(
        optimize=True,
        # A warm optional model must not compress the Read before it matures.
        disable_kompress=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    totals: list[int] = []
    novel: list[int] = []
    forwarded = _drive_session(
        config,
        n_turns=6,
        session_id="offset-recovery-1",
        saved_out=saved,
        cache_hits=False,
        totals_out=totals,
        fresh_out=novel,
    )

    matured = _first_matured_turn(forwarded)
    assert matured == offset_turn - 1, ("setup", matured, saved)
    # The Read is still a marker on the offset turn and after it.
    assert all(_matured_turn([msgs], READ_ID) == 0 for msgs in forwarded[matured:])
    full = saved[matured]
    assert added and 0 < added[0] < full, ("setup: partial offset", added, full)
    # Each request reports its own wire removal: less by exactly the added tool,
    # then the whole Read again.
    assert saved[matured:] == [full, full - added[0], full, full], saved
    assert [b - a for a, b in zip([0, *totals], totals, strict=False)] == saved, totals
    booked = [b - a for a, b in zip([0, *novel], novel, strict=False)]
    assert booked[matured] == full, booked
    assert booked[matured + 1 :] == [0, 0, 0], f"counted the Read as new again: {booked}"


def _steer_at(monkeypatch, levels: list[int]) -> list[int]:
    """Turn on the output shaper and steer request ``n`` at ``levels[n]``
    (the last level repeats). Returns the steering-block token count each
    request actually sent, so a test can see the block changed."""
    from headroom.proxy import output_shaper
    from headroom.proxy.output_verbosity_policy import steering_text
    from headroom.tokenizers import get_tokenizer

    monkeypatch.setenv("HEADROOM_OUTPUT_SHAPER", "1")
    monkeypatch.setenv("HEADROOM_OUTPUT_HOLDOUT", "0")
    tokenizer = get_tokenizer(MODEL)
    sent: list[int] = []
    real_shape = output_shaper.shape_request

    def _level(_settings):
        return levels[min(len(sent), len(levels) - 1)], "test"

    def _shape(body, settings, level_override=None):
        result = real_shape(body, settings, level_override=level_override)
        sent.append(
            tokenizer.count_text(steering_text(level_override) or "") if result.changed else 0
        )
        return result

    monkeypatch.setattr(output_shaper, "resolve_verbosity_level", _level)
    monkeypatch.setattr(output_shaper, "shape_request", _shape)
    return sent


@pytest.mark.parametrize("levels", [[1, 3], [3, 1]])
def test_a_live_verbosity_change_moves_new_input_with_the_booked_total(monkeypatch, levels):
    """A child turn whose steering block grew or shrank against its parent's.

    Each request books its removal net of the steering block it sent. The part
    priced as new input is the growth of that net over the parent, not of the
    removal before steering: a block that grew as much as the removal leaves
    nothing new, and one that shrank makes the difference new (#5069).
    """
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    reset_conversation_savings()
    sent = _steer_at(monkeypatch, levels)

    config = ProxyConfig(
        optimize=True,
        disable_kompress=True,
        read_maturation=False,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    totals: list[int] = []
    novel: list[int] = []
    _drive_session(
        config,
        n_turns=2,
        session_id=f"steering-change-{levels[0]}-{levels[1]}",
        saved_out=saved,
        convo=_busy_convo,
        cache_hits=False,
        totals_out=totals,
        fresh_out=novel,
    )

    assert len(sent) == 2 and sent[0] != sent[1] and min(sent) > 0, ("setup", sent)
    assert saved[0] > 0, ("setup: nothing compressed", saved)
    # Request totals are each request's own net saving.
    assert [totals[0], totals[1] - totals[0]] == saved, (saved, totals)
    removed = [s + t for s, t in zip(saved, sent, strict=True)]
    assert removed[1] > removed[0], ("setup: the child must remove more", removed)
    booked = [novel[0], novel[1] - novel[0]]
    assert booked == [saved[0], max(0, saved[1] - saved[0])], (
        f"new input followed the pre-steering removal {removed}, "
        f"not the booked totals {saved}: {booked}"
    )


def test_a_fixed_level_offset_recovery_is_not_new_input(monkeypatch):
    """``test_a_matured_read_recovering_from_an_offset_is_not_new_input`` with
    the steering block sent at level 3 on every turn.

    Every request books its removal net of the block. The turn that only
    recovers the offset must not price the block's tokens as new input: the
    lineage total is the same net the request books (#5069).
    """
    from headroom.cache.compression_store import reset_compression_store
    from headroom.proxy import turn_hooks
    from headroom.proxy.conversation_savings import reset_conversation_savings

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    reset_conversation_savings()
    sent = _steer_at(monkeypatch, [3])
    offset_turn = 3
    added: list[int] = []

    class _TemporaryTool:
        name = "temporary-tool"
        turn = 0

        def on_request(self, ctx):
            if self.turn == offset_turn:
                tools = [
                    *ctx.tools,
                    {
                        "name": "note",
                        "description": "temporary note " * 1500,
                        "input_schema": {"type": "object"},
                    },
                ]
                added.append(ctx.count_tools(tools) - ctx.count_tools(ctx.tools))
                ctx.tools = tools
            self.turn += 1

    monkeypatch.setattr(turn_hooks, "_hooks", [_TemporaryTool()])
    config = ProxyConfig(
        optimize=True,
        disable_kompress=True,
        read_maturation=True,
        read_maturation_quiesce_turns=2,
        mode="token",
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
    )
    saved: list[int] = []
    totals: list[int] = []
    novel: list[int] = []
    forwarded = _drive_session(
        config,
        n_turns=6,
        session_id="steering-offset-recovery-1",
        saved_out=saved,
        cache_hits=False,
        totals_out=totals,
        fresh_out=novel,
    )

    assert len(set(sent)) == 1 and sent[0] > 0, ("setup: steering not sent", sent)
    matured = _first_matured_turn(forwarded)
    assert matured == offset_turn - 1, ("setup", matured, saved)
    full = saved[matured]
    assert added and 0 < added[0] < full, ("setup: partial offset", added, full)
    # Request totals are unchanged: the wire removal net of the block, less the
    # temporary tool on the offset turn.
    assert saved[matured:] == [full, full - added[0], full, full], saved
    assert [b - a for a, b in zip([0, *totals], totals, strict=False)] == saved, totals
    booked = [b - a for a, b in zip([0, *novel], novel, strict=False)]
    assert booked[matured] == full, booked
    assert booked[matured + 1 :] == [0, 0, 0], (
        f"the offset recovery priced the steering block as new input: {booked}"
    )
