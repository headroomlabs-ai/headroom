"""The cached prefix lives on the TTL it was cached with, not this request's.

A read restarts the entry's own lifetime, so on a 1h -> 5m switch the cached
prefix is judged by 1h. The tracker keeps each turn's TTL (also in the saved state file, and None for a turn with caching off); liveness
(cold-prefix detection and the net-cost P_alive decay) uses the previous turn's
TTL, while retention and the price of new writes keep the current request's.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from headroom import OpenAIProvider, Tokenizer
from headroom.cache.prefix_tracker import SessionTrackerStore
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig


def test_tracker_snapshots_the_previous_turns_ttl() -> None:
    store = SessionTrackerStore()
    tracker = store.get_or_create("s", "anthropic", 300)
    assert tracker._prev_cache_ttl_at_fetch is None
    assert store.get_or_create("s", "anthropic", 3600)._prev_cache_ttl_at_fetch == 300
    assert store.get_or_create("s", "anthropic", 300)._prev_cache_ttl_at_fetch == 3600
    # A turn with caching off cached nothing, so no older TTL outlives it.
    store.get_or_create("s", "anthropic", None)
    assert store.get_or_create("s", "anthropic", 300)._prev_cache_ttl_at_fetch is None


def test_state_file_keeps_the_last_turns_ttl(tmp_path: Path) -> None:
    store = SessionTrackerStore()
    store.get_or_create("s", "anthropic", 300)
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 1
    saved = Path(path).read_text(encoding="utf-8")

    restored = SessionTrackerStore()
    assert restored.load_state(path) == 1
    assert restored.get_or_create("s", "anthropic", 3600)._prev_cache_ttl_at_fetch == 300

    # A state file written before this field existed still loads.
    data = json.loads(saved)
    for entry in data["trackers"]:
        entry["meta"].pop("last_turn_ttl")
    Path(path).write_text(json.dumps(data), encoding="utf-8")
    older = SessionTrackerStore()
    assert older.load_state(path) == 1
    assert older.get_or_create("s", "anthropic", 3600)._prev_cache_ttl_at_fetch is None


@pytest.mark.parametrize(
    ("previous", "current", "alive"),
    [
        (300, 3600, 300),  # 5m -> 1h: the 5m entry is what is read
        (3600, 300, 3600),  # 1h -> 5m: the 1h entry is still read
        (3600, 3600, 3600),
        (None, 3600, 3600),  # no previous turn: the request's TTL
        (3600, None, None),  # caching off: nothing is read
        (True, 300, 300),
    ],
)
def test_previous_turn_cache_ttl(previous: object, current: int | None, alive: int | None) -> None:
    from headroom.transforms.cold_prefix import previous_turn_cache_ttl

    assert previous_turn_cache_ttl(previous, current) == alive


_provider = OpenAIProvider()


@pytest.mark.parametrize(
    ("current", "previous", "p_alive", "write"),
    [
        (3600, 300, 1 - 200 / 300, 2.0),  # 5m -> 1h: decays on 5m, writes priced at 1h
        (300, 3600, 1 - 200 / 3600, 1.25),  # 1h -> 5m: decays on 1h, writes priced at 5m
        (None, 3600, 1 - 200 / 300, 1.25),  # caching off: an old 1h TTL does not apply
    ],
)
def test_p_alive_decays_on_the_previous_turns_ttl(
    monkeypatch: pytest.MonkeyPatch,
    current: int | None,
    previous: int | None,
    p_alive: float,
    write: float,
) -> None:
    monkeypatch.setenv("HEADROOM_NET_COST_POLICY", "1")
    router = ContentRouter(ContentRouterConfig())
    seen: list[tuple[float | None, float | None]] = []
    real = router._net_cost_allows

    def _spy(**kwargs):  # noqa: ANN003, ANN202
        seen.append((kwargs["p_alive_override"], kwargs["write_multiplier"]))
        return real(**kwargs)

    monkeypatch.setattr(router, "_net_cost_allows", _spy)
    rows = [{"id": i, "name": f"item_{i}", "status": "ok"} for i in range(300)]
    messages = [
        {"role": "user", "content": "fetch the records"},
        {"role": "tool", "content": json.dumps(rows)},
        {"role": "user", "content": "summarize"},
    ]
    router.apply(
        messages,
        Tokenizer(_provider.get_token_counter("gpt-4o"), "gpt-4o"),
        idle_seconds=200,
        cache_ttl_seconds=current,
        previous_cache_ttl_seconds=previous,
    )
    assert seen
    assert all(p == pytest.approx(p_alive) and w == write for p, w in seen)


# --------------------------------------------------------------------- handler

pytest.importorskip("fastapi")

from tests.test_cache_ttl_top_level import (  # noqa: E402
    HEADERS,
    _clear_cc_env,  # noqa: F401 - autouse fixture
    _client,
    _passthrough_pipeline,
)

TOP = {"5m": {"type": "ephemeral"}, "1h": {"type": "ephemeral", "ttl": "1h"}}


def _fake_upstream(proxy) -> None:  # noqa: ANN001
    import httpx

    async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 10, "output_tokens": 3},
            },
        )

    proxy._retry_request = _fake_retry


def _send_turns(client, markers, before_turn=None) -> None:  # noqa: ANN001
    history = [{"role": "user", "content": "hello"}]
    for turn, marker in enumerate(markers):
        if before_turn is not None:
            before_turn(turn)
        response = client.post(
            "/v1/messages",
            headers={**HEADERS, "x-claude-code-session-id": "ttl-switch"},
            json={
                "model": "claude-sonnet-4-6",
                "max_tokens": 16,
                "cache_control": TOP[marker],
                "messages": history,
            },
        )
        assert response.status_code == 200
        history = [
            *history,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "again"},
        ]


def test_cold_prefix_check_uses_the_previous_turns_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.transforms import cold_prefix

    monkeypatch.setenv("HEADROOM_COLD_RECOMPACT", "1")
    checked: list[float | None] = []
    real = cold_prefix.is_cold_prefix

    def _spy(tracker, **kwargs):  # noqa: ANN001, ANN003, ANN202
        checked.append(kwargs.get("ttl_seconds"))
        return real(tracker, **kwargs)

    monkeypatch.setattr(cold_prefix, "is_cold_prefix", _spy)
    with _client() as client:
        proxy = client.app.state.proxy
        proxy.config.mode = "token"
        proxy.anthropic_pipeline.apply = _passthrough_pipeline([])
        _fake_upstream(proxy)
        _send_turns(client, ("1h", "5m"))

    assert checked == [3600, 3600]


@pytest.mark.parametrize("markers", [("5m", "1h", "1h"), ("1h", "5m", "1h")])
def test_a_ttl_switch_without_a_gap_keeps_the_prefix_warm(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, markers: tuple[str, ...]
) -> None:
    monkeypatch.setenv("HEADROOM_COLD_RECOMPACT", "1")
    cold: list[bool] = []
    with _client() as client:
        proxy = client.app.state.proxy
        proxy.config.mode = "token"
        passthrough = _passthrough_pipeline([])

        def _apply(**kwargs):  # noqa: ANN003, ANN202
            cold.append("cold-prefix recompaction" in caplog.text)
            caplog.clear()
            return passthrough(**kwargs)

        proxy.anthropic_pipeline.apply = _apply
        _fake_upstream(proxy)
        with caplog.at_level("INFO", logger="headroom.proxy"):
            _send_turns(client, markers)

    # Back-to-back turns read the entry the turn before wrote, whatever its TTL.
    assert cold == [False, False, False]


def test_caching_off_drops_the_previous_turns_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    previous: list[object] = []
    with _client() as client:
        proxy = client.app.state.proxy
        proxy.config.mode = "token"
        passthrough = _passthrough_pipeline([])

        def _apply(**kwargs):  # noqa: ANN003, ANN202
            previous.append(kwargs.get("previous_cache_ttl_seconds"))
            return passthrough(**kwargs)

        proxy.anthropic_pipeline.apply = _apply
        _fake_upstream(proxy)

        def _disable_after_first(turn: int) -> None:
            if turn == 1:
                monkeypatch.setenv("DISABLE_PROMPT_CACHING", "1")

        _send_turns(client, ("1h", "1h", "1h"), before_turn=_disable_after_first)

    assert previous[1:] == [None, None]
