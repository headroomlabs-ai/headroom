"""/v1/compress behind a load balancer: three replicas, one Redis, no affinity.

Each gateway call goes to the next replica (:class:`RoundRobin`), so a turn's
request half and response half land on different replicas. What already works
is a plain test; each gap in the parity plan (GW-1xx) is a strict xfail that
fails today for the reason it names and passes once the gap is closed.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("fakeredis")
pytest.importorskip("lupa")

from headroom.cache.compression_store import (  # noqa: E402
    detach_compression_store,
    reset_compression_store,
)
from headroom.proxy.gateway_replicas import ADVERTISEMENT_SECONDS  # noqa: E402
from tests.gateway import redrive_hook_ext  # noqa: E402
from tests.gateway.conftest import compress  # noqa: E402
from tests.gateway.fake_gateway import FakeGateway  # noqa: E402
from tests.gateway.fake_provider import (  # noqa: E402
    anthropic_usage,
    openai_text_response,
    openai_tool_call_response,
    openai_usage,
)
from tests.gateway.replicas import (  # noqa: E402
    FakeClock,
    RoundRobin,
    address_replicas,
    share_one_redis,
)
from tests.gateway.samples import (  # noqa: E402
    SYSTEM_PROMPT,
    anthropic_tool_history,
    big_tool_history,
    openai_tools,
)

CC_1H = {"type": "ephemeral", "ttl": "1h"}


@pytest.fixture
def shared_redis(monkeypatch):
    yield share_one_redis(monkeypatch)
    reset_compression_store()


@pytest.fixture
def replicas(shared_redis, make_headroom_client):
    return [make_headroom_client() for _ in range(3)]


@pytest.fixture
def gateway(replicas, provider_client):
    def _make(**kwargs: Any) -> FakeGateway:
        kwargs.setdefault("can_redrive", False)
        kwargs.setdefault("can_relay_response", True)
        return FakeGateway(RoundRobin(replicas), provider_client, **kwargs)

    return _make


@pytest.fixture
def addressed_replicas(shared_redis, make_headroom_client, monkeypatch):
    """Three replicas that forward to each other, with a proxy token set."""
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "replica-secret")
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW", "replica-0,replica-1,replica-2")
    replicas = [make_headroom_client() for _ in range(3)]
    address_replicas(replicas, owner_token="replica-secret")
    return replicas


def _redrive_turn(
    replicas: list[Any],
    provider_client: Any,
    fake_provider: Any,
    *,
    before_provider: Callable[[], None] | None = None,
) -> Any:
    redrive_hook_ext.register()
    fake_provider.script(
        [
            openai_tool_call_response(
                redrive_hook_ext.SEARCH_TOOL_NAME,
                {"query": "create issue"},
                openai_usage(300, 8),
                call_id="call_s1",
            ),
            openai_text_response("Issue created.", openai_usage(420, 6, 300), response_id="final"),
        ]
    )
    body = {"model": "gpt-4o", "messages": big_tool_history(), "tools": openai_tools()}
    gw = FakeGateway(
        RoundRobin(replicas), provider_client, can_redrive=True, can_relay_response=True
    )
    if before_provider is not None:
        call_provider = gw._call_provider

        def _between_halves(*args: Any, **kwargs: Any) -> Any:
            before_provider()
            return call_provider(*args, **kwargs)

        gw._call_provider = _between_halves  # type: ignore[method-assign]
    return gw, gw.turn(body, "conv-102")


class _Warnings(logging.Handler):
    """WARNINGs from the gateway turn module. caplog sees nothing from
    ``headroom.*`` once the proxy has started, so attach directly."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def turn_warnings():
    handler = _Warnings()
    log = logging.getLogger("headroom.proxy.gateway_turn")
    log.addHandler(handler)
    yield handler.messages
    log.removeHandler(handler)


def _anthropic_body(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "claude-sonnet-4-5",
        "max_tokens": 64,
        "system": SYSTEM_PROMPT,
        "messages": messages,
    }


def _with_1h_marker(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    last = messages[-1]
    block = {**last["content"][0], "cache_control": CC_1H}
    return [*messages[:-1], {**last, "content": [block, *last["content"][1:]]}]


def _chat(messages: list[dict[str, Any]], session_id: str) -> dict[str, Any]:
    return {
        "model": "gpt-4o",
        "messages": messages,
        "config": {"session_id": session_id},
        "gateway": {"can_relay_response": True},
    }


def _relay(client: Any, turn_id: str) -> Any:
    usage = {
        "prompt_tokens": 900,
        "completion_tokens": 7,
        "prompt_tokens_details": {"cached_tokens": 800},
    }
    return client.post(
        "/v1/compress/response", json={"turn_id": turn_id, "status": 200, "usage": usage}
    )


# --------------------------------------------------------------------------- #
# Works today                                                                  #
# --------------------------------------------------------------------------- #


def test_session_prefix_is_byte_stable_over_ten_turns_across_replicas(gateway, replicas):
    gw = gateway(can_relay_response=False)
    history = anthropic_tool_history()
    forwarded: list[list[dict[str, Any]]] = []
    for n in range(10):
        result = gw.turn(_anthropic_body(history), "conv-10")
        assert result.path == "proxy", result.fail_open_reason
        sent = result.provider_calls[0]["messages"]
        if forwarded:
            assert sent[: len(forwarded[-1])] == forwarded[-1], f"turn {n} rewrote the prefix"
            frozen = result.compress_response["session"]["frozen_message_count"]
            assert frozen >= len(forwarded[-1]), f"turn {n} on a cold replica"
        forwarded.append(sent)
        history = [
            *history,
            {"role": "assistant", "content": [{"type": "text", "text": f"a{n}"}]},
            {"role": "user", "content": [{"type": "text", "text": f"q{n}"}]},
        ]
    assert forwarded[0][2] != history[2]  # the tool result was compressed
    assert {i for i, _ in gw.headroom.hits} == {0, 1, 2}


def test_a_ccr_marker_made_on_one_replica_is_retrieved_on_another(replicas, shared_redis):
    a, b, _ = replicas
    body = {"model": "gpt-4o", "messages": big_tool_history(), "config": {"mode": "ccr"}}
    hashes = compress(a, body).json()["ccr_hashes"]
    assert hashes and shared_redis.keys("headroom:ccr:*"), (
        "replica A stored no CCR original in Redis"
    )
    detach_compression_store()  # B must answer from Redis, not the shared object
    got = [b.post("/v1/retrieve", json={"hash": h}) for h in hashes]
    assert all(r.status_code == 200 for r in got), [r.text for r in got]
    assert any("payload-0000-" in r.json()["original_content"] for r in got)


def test_redis_flushed_mid_conversation_fails_open(gateway, shared_redis):
    gw = gateway(can_relay_response=False)
    history = anthropic_tool_history()
    gw.turn(_anthropic_body(history), "conv-flush")
    assert shared_redis.keys("headroom:session:*")
    shared_redis.flushall()
    history = [*history, {"role": "user", "content": [{"type": "text", "text": "more"}]}]
    result = gw.turn(_anthropic_body(history), "conv-flush")
    assert result.compress_status == 200 and result.final_status == 200


# --------------------------------------------------------------------------- #
# Gaps (parity plan section 6b)                                                #
# --------------------------------------------------------------------------- #


def test_gw101_usage_relay_on_another_replica_is_booked(replicas, outcome_spy):
    a, b, _ = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn = compress(a, _chat(big_tool_history(), "conv-101")).json()
    assert b.app.state.proxy.session_tracker_store.peek("compress\x00conv-101") is None
    resp = _relay(b, turn["turn_id"])
    assert resp.status_code == 200, resp.text
    outcomes = [o for spy in spies for o in spy]
    assert [o.output_tokens for o in outcomes] == [7]  # booked once, with the relayed usage
    # B held no tracker for the session: it fetches the shared one to apply the
    # provider's cache counts, rather than dropping them, and keeps no copy
    # (relays alone must not grow its store past the tracker cap).
    assert resp.json()["usage_applied"] is True
    assert b.app.state.proxy.session_tracker_store.peek("compress\x00conv-101") is None


def test_gw101_a_turn_booked_on_another_replica_is_not_booked_again(
    replicas, outcome_spy, monkeypatch
):
    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    turn = compress(a, _chat(big_tool_history(), "conv-101b")).json()
    assert _relay(b, turn["turn_id"]).status_code == 200
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)  # on the loop, as the sweeper does
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_gw102_redrive_whose_response_half_lands_elsewhere_succeeds(
    addressed_replicas, provider_client, fake_provider
):
    gw, result = _redrive_turn(addressed_replicas, provider_client, fake_provider)
    assert result.path == "loop"
    assert result.response_half_calls[0].status == 200, result.response_half_calls[0].response
    assert result.final_response is not None and result.final_response["id"] == "final"
    # Both response halves landed on replicas that do not own the turn.
    assert [i for i, path in gw.headroom.hits if path.endswith("/response")] == [1, 2]


def test_gw102_a_lapsed_advertisement_still_forwards_to_the_owner(
    addressed_replicas, provider_client, fake_provider, monkeypatch
):
    # The owner's heartbeat fell behind Redis's clock (a paused process, a
    # host that slept): its advertisement expired while the provider answered.
    clock = FakeClock(monkeypatch, addressed_replicas)
    _, result = _redrive_turn(
        addressed_replicas,
        provider_client,
        fake_provider,
        before_provider=lambda: clock.advance(ADVERTISEMENT_SECONDS + 1),
    )
    assert [c.status for c in result.response_half_calls] == [200, 200]
    assert result.final_response is not None and result.final_response["id"] == "final"


def test_gw102_an_owner_that_refuses_the_forward_is_unreachable(
    shared_redis, make_headroom_client, provider_client, fake_provider, monkeypatch, turn_warnings
):
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", "replica-secret")
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW", "replica-0,replica-1,replica-2")
    replicas = [make_headroom_client() for _ in range(3)]
    address_replicas(replicas, owner_token="another-secret")
    _, result = _redrive_turn(replicas, provider_client, fake_provider)
    assert result.response_half_calls[0].status == 404  # not the owner's 401
    turn_id = result.compress_response["turn_id"]
    owner = replicas[0].app.state.proxy.gateway_replica.replica_id
    assert len(turn_warnings) == 1, turn_warnings
    assert turn_id in turn_warnings[0] and f"owner replica {owner}:" in turn_warnings[0]
    assert "answered the forward with 401" in turn_warnings[0]
    assert "secret" not in turn_warnings[0]


def test_gw102_no_forwarding_without_an_allowlist(
    replicas, provider_client, fake_provider, turn_warnings
):
    address_replicas(replicas)
    _, result = _redrive_turn(replicas, provider_client, fake_provider)
    assert result.response_half_calls[0].status == 404
    assert len(turn_warnings) == 1, turn_warnings
    assert "replica-0 is not in HEADROOM_REPLICA_URL_ALLOW" in turn_warnings[0]


def test_gw102_an_unknown_turn_of_an_unaddressed_owner_is_logged(
    replicas, provider_client, fake_provider, turn_warnings
):
    _, result = _redrive_turn(replicas, provider_client, fake_provider)
    assert result.response_half_calls[0].status == 404
    owner = replicas[0].app.state.proxy.gateway_replica.replica_id
    assert len(turn_warnings) == 1, turn_warnings
    assert result.compress_response["turn_id"] in turn_warnings[0]
    assert f"owner replica {owner}: no URL for the owner" in turn_warnings[0]


def test_gw102_compress_names_the_owning_replica(replicas):
    a = replicas[0]
    resp = compress(a, _chat(big_tool_history(), "conv-102b"))
    owner = a.app.state.proxy.gateway_replica.replica_id
    assert resp.headers["x-headroom-replica"] == owner
    assert resp.json()["turn_id"].startswith(owner + ".")


def test_gw103_a_late_relay_is_still_booked(replicas, outcome_spy, monkeypatch):
    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    spy = outcome_spy(a)
    turn = compress(a, _chat(big_tool_history(), "conv-103")).json()
    clock.advance(121)
    resp = _relay(a, turn["turn_id"])
    assert resp.status_code == 200, resp.text
    assert [o.output_tokens for o in spy] == [7]


def test_gw103_pending_turns_expire_without_a_later_request(
    shared_redis, make_headroom_client, outcome_spy, monkeypatch
):
    # A sweeper sleeps on the loop's own clock, so its interval must be short.
    monkeypatch.setenv("HEADROOM_GATEWAY_TURN_SWEEP_SECONDS", "0.01")
    a = make_headroom_client()
    clock = FakeClock(monkeypatch, [a])
    spy = outcome_spy(a)
    compress(a, _chat(big_tool_history(), "conv-103b"))
    registry = a.app.state.proxy.gateway_turns
    assert len(registry) == 1
    clock.advance(registry.ttl_seconds + 1)
    for _ in range(20):  # 0.2 s of loop time for the sweeper to run
        a.portal.call(_yield_loop)
    assert len(registry) == 0 and len(spy) == 1


def test_gw103_a_relay_after_expiry_books_a_usage_correction_once(
    replicas, outcome_spy, monkeypatch
):
    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    turn = compress(a, _chat(big_tool_history(), "conv-103c")).json()
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 120)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)  # on the loop, as the sweeper does
    a.portal.call(_yield_loop)
    late = _relay(b, turn["turn_id"])
    assert late.status_code == 200 and late.json()["status"] == "late", late.text
    assert _relay(b, turn["turn_id"]).status_code == 404  # the correction is booked once
    expired, correction = [o for spy in spies for o in spy]
    assert expired.output_tokens == 0 and expired.tokens_saved > 0
    assert correction.output_tokens == 7 and correction.tokens_saved == 0
    assert correction.original_tokens == 0 and not correction.transforms_applied
    # The expiry counted an estimated prompt; the correction says how much, so
    # its booking adds only the rest.
    booked = expired.provider_input_tokens or expired.optimized_tokens
    assert correction.expiry_booked_input_tokens == booked > 0


def test_a_late_correction_nets_out_the_prompt_its_expiry_estimated():
    from headroom.proxy.outcome import RequestOutcome, net_of_booked_input

    relayed = RequestOutcome(
        request_id="r:late",
        provider="anthropic",
        model="claude-sonnet-4-5",
        original_tokens=0,
        optimized_tokens=0,
        output_tokens=200,
        tokens_saved=0,
        attempted_input_tokens=0,
        provider_input_tokens=8_000,
        uncached_input_tokens=500,
        cache_write_tokens=1_500,
        cache_write_5m_tokens=1_500,
        cache_read_tokens=6_000,
    )
    netted = net_of_booked_input(relayed, 7_000)
    assert netted.provider_input_tokens == 1_000
    assert (netted.uncached_input_tokens, netted.cache_write_tokens) == (0, 0)
    assert netted.cache_write_5m_tokens == 0 and netted.cache_read_tokens == 1_000
    assert netted.output_tokens == 200
    assert net_of_booked_input(relayed, 9_000).provider_input_tokens == 0


def test_gw101_a_rejected_relay_does_not_lose_the_shared_turn(replicas, outcome_spy):
    a, b, _ = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn = compress(a, _chat(big_tool_history(), "conv-101c")).json()
    bad = b.post("/v1/compress/response", json={"turn_id": turn["turn_id"], "round": 3})
    assert bad.status_code == 404  # no local turn, no owner to forward to
    assert _relay(b, turn["turn_id"]).status_code == 200
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_gw101_redis_down_at_expiry_books_locally_and_drops_the_record(
    replicas, outcome_spy, shared_redis, monkeypatch
):
    from headroom.proxy.gateway_shared_turns import UNAVAILABLE

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    spy = outcome_spy(a)
    turn = compress(a, _chat(big_tool_history(), "conv-101d")).json()
    assert shared_redis.exists(f"headroom:turn:{turn['turn_id']}")
    monkeypatch.setattr(a.app.state.proxy.gateway_shared_turns, "take", lambda _id: UNAVAILABLE)
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert len(spy) == 1
    assert not shared_redis.exists(f"headroom:turn:{turn['turn_id']}")


def test_gw101_a_turn_whose_shared_record_expired_is_booked_by_its_owner(
    replicas, outcome_spy, monkeypatch
):
    """The owner's sweep ran after the shared record's own TTL (turn TTL plus
    grace): a missing record is not another replica's booking, so the owner
    books the turn, once."""
    from headroom.proxy.gateway_shared_turns import GRACE_SECONDS

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    compress(a, _chat(big_tool_history(), "conv-101e"))
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + GRACE_SECONDS + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert len([o for spy in spies for o in spy]) == 1


def test_gw101_a_long_turn_ttl_does_not_outlive_the_taken_marker(
    replicas, outcome_spy, monkeypatch
):
    """B books an on-time relay after a minute; A's local copy lives two hours.
    A's sweep must still find the taken marker and not book the turn again."""
    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    monkeypatch.setattr(a.app.state.proxy.gateway_turns, "ttl_seconds", 7200.0)
    turn = compress(a, _chat(big_tool_history(), "conv-101f")).json()
    clock.advance(60)
    assert _relay(b, turn["turn_id"]).status_code == 200
    clock.advance(7200)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_gw101_past_the_marker_window_an_owner_does_not_guess(replicas, outcome_spy, monkeypatch):
    """Swept only after a taken marker would also have expired, the owner
    cannot tell "never taken" from "taken": it drops the turn, as a missing
    row is safer than a double booking."""
    from headroom.proxy.gateway_shared_turns import GRACE_SECONDS, TOMBSTONE_SECONDS

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    compress(a, _chat(big_tool_history(), "conv-101g"))
    ttl = a.app.state.proxy.gateway_turns.ttl_seconds
    clock.advance(ttl + GRACE_SECONDS + TOMBSTONE_SECONDS + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o for spy in spies for o in spy] == []


@pytest.mark.parametrize("sweep", ["none", "booking-pending"])
def test_gw103_a_relay_in_the_expiring_sweep_settles_after_the_booking(
    shared_redis, make_headroom_client, monkeypatch, sweep
):
    """The late relay lands before the expiry's booking has run: either no
    sweep ran and the relay's own lookup expires the turn, or a sweep expired
    it and its booking task has not run yet. Settlement must still replace
    that estimate, not run first and leave it behind."""
    on_time = make_headroom_client(cost_tracking_enabled=True)
    turn_id = compress(on_time, _chat(big_tool_history(), "conv-103i")).json()["turn_id"]
    assert _relay(on_time, turn_id).status_code == 200
    billed = on_time.app.state.proxy.cost_tracker.get_period_cost()

    late = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [late])
    proxy = late.app.state.proxy
    turn_id = compress(late, _chat(big_tool_history(), "conv-103j")).json()["turn_id"]
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    if sweep == "booking-pending":
        late.portal.call(proxy.gateway_turns.sweep)  # schedules the booking, no yield
    assert _relay(late, turn_id).json()["status"] == "late"
    late.portal.call(_yield_loop)
    assert proxy.cost_tracker.get_period_cost() == pytest.approx(billed)


def test_gw103_an_output_only_late_relay_keeps_the_prompt_estimate(
    shared_redis, make_headroom_client, monkeypatch
):
    """A relay that reports no input count leaves the expiry's estimate as the
    prompt's cost and adds the output; an explicit zero input replaces it."""
    late = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [late])
    proxy = late.app.state.proxy

    def expire(session: str) -> str:
        turn_id = compress(late, _chat(big_tool_history(), session)).json()["turn_id"]
        clock.advance(proxy.gateway_turns.ttl_seconds + 1)
        late.portal.call(proxy.gateway_turns.sweep)
        late.portal.call(_yield_loop)
        return turn_id

    def relay(turn_id: str, usage: dict[str, Any]) -> None:
        body = {"turn_id": turn_id, "status": 200, "usage": usage}
        assert late.post("/v1/compress/response", json=body).json()["status"] == "late"

    output = proxy.cost_tracker.estimate_cost(model="gpt-4o", input_tokens=0, output_tokens=7)
    before = proxy.cost_tracker.get_period_cost()
    relay(expire("conv-103k"), {"completion_tokens": 7})
    estimate = proxy.cost_tracker.get_period_cost() - before - output
    assert estimate > 0  # the prompt estimate is still there

    before = proxy.cost_tracker.get_period_cost()
    relay(expire("conv-103l"), {"prompt_tokens": 0, "completion_tokens": 7})
    assert proxy.cost_tracker.get_period_cost() - before == pytest.approx(output)


def test_gw103_a_late_relay_on_another_replica_books_only_beyond_the_estimate(
    shared_redis, make_headroom_client, monkeypatch
):
    """Each replica has its own budget, so B cannot replace A's estimate: it
    books the bill beyond it, never the whole bill on top of it."""
    a, b = (make_headroom_client(cost_tracking_enabled=True) for _ in range(2))
    clock = FakeClock(monkeypatch, [a, b])
    turn_id = compress(a, _chat(big_tool_history(), "conv-103h")).json()["turn_id"]
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    a_cost = a.app.state.proxy.cost_tracker
    b_cost = b.app.state.proxy.cost_tracker
    estimate = a_cost.get_period_cost()
    assert _relay(b, turn_id).json()["status"] == "late"
    assert a_cost.get_period_cost() == pytest.approx(estimate)
    # The 900-token prompt is below A's estimate: B adds only the 7 output tokens.
    only_output = b_cost.estimate_cost(model="gpt-4o", input_tokens=0, output_tokens=7)
    assert b_cost.get_period_cost() == pytest.approx(only_output or 0.0)
    # Provider-reported, so measured: a `block` budget policy stays open on B.
    assert b_cost.period_cost_breakdown()["estimated_usd"] == 0


def test_a_late_relay_elsewhere_books_the_cache_write_premium():
    """The expiry priced its estimate as uncached input. When the provider
    reports the same tokens as cache writes, the budget gets the write premium
    beyond the estimate."""
    from headroom.proxy.cost import CostTracker

    tracker = CostTracker()
    model = "claude-sonnet-4-5"
    tracker.book_beyond_estimate(model, 10_000, 10_000, cache_write_tokens=10_000)
    billed = tracker.estimate_cost(
        model=model, input_tokens=10_000, output_tokens=0, cache_write_tokens=10_000
    )
    estimate = tracker.estimate_cost(model=model, input_tokens=10_000, output_tokens=0)
    assert billed and estimate and billed > estimate
    assert tracker.get_period_cost() == pytest.approx(billed - estimate)
    assert tracker.period_cost_breakdown()["estimated_usd"] == 0


def test_a_late_relay_elsewhere_prices_output_at_the_prompts_tier():
    """A long prompt moves some models' output rate up a tier: the output is
    priced against the provider's full prompt, not an empty one."""
    from headroom.proxy.cost import CostTracker

    tracker = CostTracker()
    model = "gpt-5.5"
    tracker.book_beyond_estimate(
        model, 300_000, 300_000, uncached_tokens=300_000, output_tokens=1_000
    )
    whole = tracker.estimate_cost(model=model, input_tokens=300_000, output_tokens=1_000)
    prompt = tracker.estimate_cost(model=model, input_tokens=300_000, output_tokens=0)
    flat = tracker.estimate_cost(model=model, input_tokens=0, output_tokens=1_000)
    if not (whole and prompt and flat) or whole - prompt <= flat:
        pytest.skip(f"no long-context output tier for {model} in this pricing data")
    assert tracker.get_period_cost() == pytest.approx(whole - prompt)


def _late_correction(**usage: Any) -> Any:
    from headroom.proxy.outcome import RequestOutcome

    return RequestOutcome(
        request_id="req-1:late",
        provider="openai",
        model=usage.pop("model", "gpt-5.5"),
        original_tokens=0,
        optimized_tokens=0,
        output_tokens=usage.pop("output_tokens", 0),
        tokens_saved=0,
        attempted_input_tokens=0,
        usage_correction=True,
        **usage,
    )


async def _book(tracker: Any, outcome: Any) -> None:
    from types import SimpleNamespace

    from headroom.proxy.outcome import _book_usage_correction

    await _book_usage_correction(SimpleNamespace(metrics=object(), cost_tracker=tracker), outcome)


def test_a_late_relay_elsewhere_reports_output_at_the_prompts_tier():
    """/stats output cost follows the provider's whole prompt, as on time,
    even though only the net token volume is added."""
    import asyncio

    from headroom.proxy.cost import CostTracker

    on_time, late = CostTracker(), CostTracker()
    on_time.record_tokens(
        "gpt-5.5", 0, 300_000, uncached_tokens=300_000, output_tokens=1_000, provider_reported=True
    )
    correction = _late_correction(
        provider_input_tokens=300_000,
        uncached_input_tokens=300_000,
        output_tokens=1_000,
        expiry_booked_input_tokens=300_000,
    )
    asyncio.run(_book(late, correction))
    assert late.stats()["output_cost_usd"] == pytest.approx(on_time.stats()["output_cost_usd"])


def test_an_explicit_zero_input_settles_as_measured():
    import asyncio

    from headroom.proxy.cost import CostTracker

    tracker = CostTracker()
    model = "claude-sonnet-4-5"
    tracker.record_tokens(model, 0, 10_000, budget_ref="req-1")  # the expiry's estimate
    assert tracker.period_cost_breakdown()["estimated_usd"] > 0
    correction = _late_correction(
        model=model, output_tokens=7, expiry_booked_input_tokens=10_000, expiry_estimate_ref="req-1"
    )
    asyncio.run(_book(tracker, correction))
    output = tracker.estimate_cost(model=model, input_tokens=0, output_tokens=7)
    assert tracker.period_cost_breakdown()["estimated_usd"] == 0
    assert tracker.get_period_cost() == pytest.approx(output)


def test_a_relay_with_cache_counts_but_no_prompt_keeps_the_estimate(
    shared_redis, make_headroom_client, monkeypatch
):
    late = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [late])
    proxy = late.app.state.proxy
    turn_id = compress(late, _chat(big_tool_history(), "conv-103m")).json()["turn_id"]
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    late.portal.call(proxy.gateway_turns.sweep)
    late.portal.call(_yield_loop)
    estimate = proxy.cost_tracker.get_period_cost()
    usage = {"completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 0}}
    body = {"turn_id": turn_id, "status": 200, "usage": usage}
    assert late.post("/v1/compress/response", json=body).json()["status"] == "late"
    output = proxy.cost_tracker.estimate_cost(model="gpt-4o", input_tokens=0, output_tokens=7)
    assert proxy.cost_tracker.get_period_cost() == pytest.approx(estimate + (output or 0.0))


def test_a_repeated_take_does_not_extend_the_taken_marker(shared_redis):
    from headroom.proxy.gateway_shared_turns import CLAIMED, MINE, TAKEN, SharedTurns

    turns, other = SharedTurns(shared_redis), SharedTurns(shared_redis)
    assert turns.put("r1.abc", {"outcome": {}}, 10)
    assert isinstance(turns.take("r1.abc"), dict)
    key = next(k for k in shared_redis.keys("*turn:r1.abc"))
    first = shared_redis.pttl(key)
    assert other.take("r1.abc") is CLAIMED  # unsettled, within its lease
    assert turns.take("r1.abc") is CLAIMED  # still held by the booking handler
    turns.release("r1.abc")  # that handler stopped without booking
    assert turns.take("r1.abc") == {"outcome": {}}  # a retry recovers it
    assert turns.settle("r1.abc")
    assert other.take("r1.abc") is TAKEN
    assert turns.take("r1.abc") is MINE
    assert shared_redis.pttl(key) <= first


def test_gw103_a_late_correction_is_not_another_request(
    shared_redis, make_headroom_client, monkeypatch
):
    a = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [a])
    proxy = a.app.state.proxy
    metrics = proxy.metrics

    def counts() -> tuple[Any, ...]:
        lifetime = metrics.savings_tracker.snapshot()["lifetime"]
        per_model = proxy.cost_tracker.stats()["per_model"]
        return (
            metrics.requests_total,
            metrics.requests_failed,
            lifetime["requests"],
            sum(m["requests"] for m in per_model.values()),
        )

    def expire(session: str) -> str:
        turn_id = compress(a, _chat(big_tool_history(), session)).json()["turn_id"]
        clock.advance(proxy.gateway_turns.ttl_seconds + 1)
        a.portal.call(proxy.gateway_turns.sweep)
        a.portal.call(_yield_loop)
        return turn_id

    turn_id = expire("conv-103d")
    before, output, saved = counts(), metrics.tokens_output_total, metrics.tokens_saved_total
    lifetime_output = metrics.savings_tracker.snapshot()["lifetime"]["output_tokens"]
    assert _relay(a, turn_id).json()["status"] == "late"
    assert counts() == before
    assert metrics.tokens_output_total == output + 7
    assert metrics.savings_tracker.snapshot()["lifetime"]["output_tokens"] == lifetime_output + 7
    assert metrics.tokens_saved_total == saved

    failed_turn = expire("conv-103e")
    before, output = counts(), metrics.tokens_output_total
    late = a.post(
        "/v1/compress/response",
        json={"turn_id": failed_turn, "status": 503, "usage": {"completion_tokens": 9}},
    )
    assert late.json()["status"] == "late"
    assert (counts(), metrics.tokens_output_total) == (before, output)  # a late 5xx adds nothing


def test_gw103_a_late_relay_leaves_the_budget_holding_the_bill(
    shared_redis, make_headroom_client, monkeypatch
):
    """The expiry books an estimated prompt (priced as uncached). Once the
    provider's usage arrives late, the budget must hold what an on-time relay
    would have booked, not that estimate as well."""
    on_time = make_headroom_client(cost_tracking_enabled=True)
    turn_id = compress(on_time, _chat(big_tool_history(), "conv-103f")).json()["turn_id"]
    assert _relay(on_time, turn_id).status_code == 200
    billed = on_time.app.state.proxy.cost_tracker.get_period_cost()

    late = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [late])
    proxy = late.app.state.proxy
    turn_id = compress(late, _chat(big_tool_history(), "conv-103g")).json()["turn_id"]
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    late.portal.call(proxy.gateway_turns.sweep)
    late.portal.call(_yield_loop)
    estimated = proxy.cost_tracker.get_period_cost()
    assert _relay(late, turn_id).json()["status"] == "late"

    assert billed > 0 and estimated > billed  # the estimate ignored the cache
    assert proxy.cost_tracker.get_period_cost() == pytest.approx(billed)


def test_gw103_a_late_failed_relay_clears_the_expiry_estimate(
    shared_redis, make_headroom_client, monkeypatch
):
    """A late relay confirming the provider call failed (billed nothing) takes
    the expiry's estimate out of the budget, so a block policy is not held
    shut by spend that never happened."""
    late = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [late])
    proxy = late.app.state.proxy
    for conversation, usage in (("conv-103r", None), ("conv-103s", {"prompt_tokens": 0})):
        turn_id = compress(late, _chat(big_tool_history(), conversation)).json()["turn_id"]
        clock.advance(proxy.gateway_turns.ttl_seconds + 1)
        late.portal.call(proxy.gateway_turns.sweep)
        late.portal.call(_yield_loop)
        assert proxy.cost_tracker.period_cost_breakdown()["estimated_usd"] > 0
        body = {"turn_id": turn_id, "status": 429, "usage": usage}
        assert late.post("/v1/compress/response", json=body).json()["status"] == "late"
        assert proxy.cost_tracker.period_cost_breakdown()["estimated_usd"] == 0, usage
        assert proxy.cost_tracker.get_period_cost() == 0, usage


def test_a_failed_correction_clears_only_the_matching_estimate():
    import asyncio

    from headroom.proxy.cost import CostTracker

    tracker = CostTracker()
    model = "claude-sonnet-4-5"
    tracker.record_tokens(model, 0, 1_000, output_tokens=5, provider_reported=True)  # billed
    billed, before = tracker.get_period_cost(), tracker.period_cost_breakdown()
    tracker.record_tokens(model, 0, 10_000, budget_ref="req-1")  # the expiry's estimate
    correction = _late_correction(
        model=model,
        status_code=429,
        expiry_booked_input_tokens=10_000,
        expiry_estimate_ref="req-1",
    )
    asyncio.run(_book(tracker, correction))
    assert tracker.period_cost_breakdown() == pytest.approx(before)
    assert tracker.get_period_cost() == pytest.approx(billed) and billed > 0


async def _yield_loop() -> None:
    import asyncio

    await asyncio.sleep(0.01)


def test_gw104_a_1h_cached_session_survives_15_minutes_idle(replicas, shared_redis, monkeypatch):
    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    history = _with_1h_marker(anthropic_tool_history())
    turn1 = compress(a, {**_anthropic_body(history), "config": {"session_id": "conv-104"}}).json()
    clock.advance(15 * 60)
    assert shared_redis.keys("headroom:session:*:meta"), "session expired from Redis"
    history2 = [*history, {"role": "user", "content": [{"type": "text", "text": "next"}]}]
    turn2 = compress(b, {**_anthropic_body(history2), "config": {"session_id": "conv-104"}}).json()
    assert turn2["messages"][: len(turn1["messages"])] == turn1["messages"]
    assert turn2["session"]["frozen_message_count"] >= len(turn1["messages"])


def test_gw104_session_and_ccr_lifetimes_follow_the_cache_ttl(replicas, shared_redis):
    a = replicas[0]

    def meta_ttl_ms(session_id: str) -> int:
        body = {**_anthropic_body(history), "config": {"session_id": session_id, "mode": "ccr"}}
        before = set(shared_redis.keys("headroom:session:*:meta"))
        assert compress(a, body).status_code == 200
        (key,) = set(shared_redis.keys("headroom:session:*:meta")) - before
        return shared_redis.pttl(key)

    def items(n: int) -> list[dict[str, Any]]:  # rows varied enough to get a CCR marker
        history = anthropic_tool_history()
        result = {**history[2]["content"][0], "content": big_tool_history(n)[2]["content"]}
        ask = {"role": "user", "content": [{"type": "text", "text": "summarize"}]}
        return [*history[:2], {"role": "user", "content": [result]}, ask]

    history = items(200)
    assert meta_ttl_ms("conv-104-5m") <= 600_000  # 5 min cache: today's 600 s
    history = _with_1h_marker(items(210))
    session_ms = meta_ttl_ms("conv-104-1h")
    assert session_ms > 3_600_000
    ccr = [k for k in shared_redis.keys("headroom:ccr:*") if shared_redis.pttl(k) > 0]
    assert ccr and max(shared_redis.pttl(k) for k in ccr) >= session_ms - 5_000


def test_gw104_an_active_session_keeps_its_ccr_originals(replicas, monkeypatch):
    """A session replays its CCR markers every turn, but entries got their TTL
    once, when stored: an active session outliving them sent markers that no
    longer resolved. Turns now renew the entries behind them."""
    from headroom.cache.compression_store import get_compression_store
    from headroom.transforms.content_router import _ccr_marker_hashes

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    config = {"session_id": "conv-104r", "mode": "ccr"}
    history = big_tool_history(200)
    first = compress(a, {**_chat(history, "conv-104r"), "config": config}).json()
    hashes = _ccr_marker_hashes(json.dumps(first["messages"]))
    assert hashes, "no CCR marker to keep alive"
    store = get_compression_store()
    lifetime = min(store.get_entry_status(h)["ttl_seconds"] for h in hashes)
    gap = 0.9 * 600  # under the session's 600 s retention, so it stays alive

    for turn in range(int(lifetime // gap) + 2):  # well past the entries' own TTL
        clock.advance(gap)
        history = [
            *history,
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": f"next {turn}"},
        ]
        assert compress(a, {**_chat(history, "conv-104r"), "config": config}).status_code == 200
    assert all(store.retrieve(h) is not None for h in hashes)


def test_gw104_the_idle_gap_spans_a_replica_switch(replicas, monkeypatch):
    """Turn 2 on another replica, 420 s after turn 1: the net-cost gate must
    see 420 s idle (the provider cache may have lapsed), not 0."""
    from headroom.transforms.pipeline import TransformPipeline

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    seen: list[float] = []
    original = TransformPipeline.apply

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("idle_seconds", -1.0))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TransformPipeline, "apply", spy)
    history = big_tool_history()
    compress(a, _chat(history, "conv-104i"))
    clock.advance(420)
    nxt = [*history, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    compress(b, _chat(nxt, "conv-104i"))
    assert seen[-1] >= 420


def test_gw105_same_session_turns_on_two_replicas_are_serialized(replicas, monkeypatch):
    a, b, _ = replicas
    compress(a, _chat(big_tool_history(), "conv-105"))
    shared = a.app.state.proxy.shared_compress_sessions
    entered, release = threading.Event(), threading.Event()
    real_publish = shared.publish

    def held_publish(*args: Any, **kwargs: Any) -> None:
        entered.set()
        release.wait(30)
        real_publish(*args, **kwargs)

    monkeypatch.setattr(shared, "publish", held_publish)
    history = [*big_tool_history(), {"role": "user", "content": "go"}]
    answers: dict[str, Any] = {}
    run_a = threading.Thread(
        target=lambda: answers.__setitem__("a", compress(a, _chat(history, "conv-105")))
    )
    run_a.start()
    assert entered.wait(5)
    run_b = threading.Thread(
        target=lambda: answers.__setitem__("b", compress(b, _chat(history, "conv-105")))
    )
    run_b.start()
    run_b.join(5)  # a serialized B is still waiting on A's turn here
    b_finished_while_a_held = not run_b.is_alive()
    release.set()
    run_a.join(30)
    run_b.join(30)
    b_resp = answers["b"]
    if b_finished_while_a_held:
        assert b_resp.status_code == 503 and "retry-after" in b_resp.headers
    else:
        assert b_resp.status_code == 200


def test_gw109_cache_confirmation_on_a_is_published_for_other_replicas(replicas, shared_redis):
    # What /v1/usage already does (tests/test_compress_session_shared.py): the
    # confirmed tracker is written back to Redis, so the next replica reads it.
    a = replicas[0]
    history = anthropic_tool_history()
    turn = compress(
        a,
        {
            **_anthropic_body(history),
            "config": {"session_id": "conv-109"},
            "gateway": {"can_relay_response": True},
        },
    ).json()
    (meta_key,) = shared_redis.keys("headroom:session:*:meta")
    token = shared_redis.hget(meta_key, "t")
    usage = anthropic_usage(100, 5, cache_read=0, cache_write=40_000)
    done = a.post(
        "/v1/compress/response", json={"turn_id": turn["turn_id"], "status": 200, "usage": usage}
    ).json()
    assert done["usage_applied"] is True
    assert shared_redis.hget(meta_key, "t") != token, "A did not publish the confirmed state"


def test_a_discard_after_a_failed_take_keeps_another_replicas_claim(shared_redis):
    """The owner's take failed and it falls back to deleting the record: if
    another replica's taken marker is there, it must stay, and the owner must
    learn the turn was booked elsewhere."""
    from headroom.proxy.gateway_shared_turns import CLAIMED, TAKEN, SharedTurns

    turns, other = SharedTurns(shared_redis), SharedTurns(shared_redis)
    assert turns.put("r1.def", {"outcome": {}}, 10)
    assert isinstance(other.take("r1.def"), dict)  # another replica's claim
    assert turns.discard("r1.def") is TAKEN
    assert turns.take("r1.def") is CLAIMED
    assert other.settle("r1.def")
    assert turns.take("r1.def") is TAKEN
    assert other.discard("r1.def") is True  # its own claim stays its own
    assert other.take("r1.def") is not None
    assert turns.put("r1.ghi", {"outcome": {}}, 10)
    assert turns.discard("r1.ghi") is True
    assert turns.take("r1.ghi") is None


# --------------------------------------------------------------------------- #
# Re-drive turns that expire: each provider call booked once, at its own tier  #
# --------------------------------------------------------------------------- #


def _search_call(usage: dict[str, Any]) -> dict[str, Any]:
    return openai_tool_call_response(
        redrive_hook_ext.SEARCH_TOOL_NAME, {"query": "create issue"}, usage, call_id="call_s1"
    )


def _open_redrive_turn(client: Any, model: str = "gpt-4o") -> str:
    redrive_hook_ext.register()
    body = {"model": model, "messages": big_tool_history(), "tools": openai_tools()}
    compress_answer = client.post(
        "/v1/compress", json={**body, "gateway": {"can_redrive": True, "can_relay_response": True}}
    ).json()
    assert "redrive" in compress_answer["obligations"], compress_answer
    return compress_answer["turn_id"]


def _relay_round(client: Any, turn_id: str, round_no: int, response: dict[str, Any]) -> Any:
    return client.post(
        "/v1/compress/response",
        json={
            "turn_id": turn_id,
            "round": round_no,
            "usage": response["usage"],
            "response": response,
        },
    )


def test_an_output_only_round_keeps_its_spend_when_the_late_round_arrives(
    make_headroom_client, monkeypatch
):
    """Round 0 reports only its output and re-drives; the turn expires before
    round 1. Expiry books round 0 (estimated prompt plus 5 output tokens). The
    late round 1 is another provider call: it adds its own bill and must not
    replace round 0's entry."""
    client = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [client])
    proxy = client.app.state.proxy
    turn_id = _open_redrive_turn(client)
    first = _relay_round(client, turn_id, 0, _search_call({"completion_tokens": 5}))
    assert first.json()["action"] == "redrive", first.text
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    client.portal.call(proxy.gateway_turns.sweep)
    client.portal.call(_yield_loop)
    round_0 = proxy.cost_tracker.get_period_cost()
    assert round_0 > 0
    final = openai_text_response("done", {"prompt_tokens": 120, "completion_tokens": 7})
    assert _relay_round(client, turn_id, 1, final).json()["status"] == "late"
    round_1 = proxy.cost_tracker.estimate_cost(model="gpt-4o", input_tokens=120, output_tokens=7)
    assert proxy.cost_tracker.get_period_cost() == pytest.approx(round_0 + (round_1 or 0.0))


def _two_calls_cross_a_tier(tracker: Any, model: str, prompt: int) -> bool:
    one = tracker.estimate_cost(model=model, input_tokens=prompt, output_tokens=10)
    both = tracker.estimate_cost(model=model, input_tokens=2 * prompt, output_tokens=20)
    return bool(one and both) and both > 2 * one * 1.01


@pytest.mark.parametrize("expire", [False, True], ids=["on-time", "on-expiry"])
def test_each_redrive_round_is_priced_at_its_own_prompt(
    make_headroom_client, fake_provider, monkeypatch, expire
):
    """Two gpt-5.5 calls of 150,000 prompt tokens each stay below the
    long-context cutoff; their sum does not. Each call is billed at its own
    tier, whether the turn finishes or expires waiting for a third call."""
    model, prompt = "gpt-5.5", 150_000
    client = make_headroom_client(cost_tracking_enabled=True)
    tracker = client.app.state.proxy.cost_tracker
    if not _two_calls_cross_a_tier(tracker, model, prompt):
        pytest.skip(f"no long-context tier for {model} in this pricing data")
    clock = FakeClock(monkeypatch, [client])
    proxy = client.app.state.proxy
    usage = {"prompt_tokens": prompt, "completion_tokens": 10}
    turn_id = _open_redrive_turn(client, model)
    assert _relay_round(client, turn_id, 0, _search_call(usage)).json()["action"] == "redrive"
    if expire:
        assert _relay_round(client, turn_id, 1, _search_call(usage)).json()["action"] == "redrive"
        clock.advance(proxy.gateway_turns.ttl_seconds + 1)
        client.portal.call(proxy.gateway_turns.sweep)
        client.portal.call(_yield_loop)
    else:
        final = openai_text_response("done", usage)
        assert _relay_round(client, turn_id, 1, final).json()["action"] == "done"
    one = tracker.estimate_cost(model=model, input_tokens=prompt, output_tokens=10)
    assert tracker.get_period_cost() == pytest.approx(2 * one)


# --------------------------------------------------------------------------- #
# A stale round never touches the late correction                             #
# --------------------------------------------------------------------------- #


def _expire_awaiting_round_1(client: Any, clock: FakeClock) -> str:
    proxy = client.app.state.proxy
    turn_id = _open_redrive_turn(client)
    search = _search_call({"prompt_tokens": 100, "completion_tokens": 5})
    assert _relay_round(client, turn_id, 0, search).json()["action"] == "redrive"
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    client.portal.call(proxy.gateway_turns.sweep)
    client.portal.call(_yield_loop)
    return turn_id


def test_a_stale_round_keeps_the_corrections_deadline(make_headroom_client, monkeypatch):
    """Expired at t=0 awaiting round 1: a stale round 0 at 3,599 s is refused
    and must not restart the one-hour correction window."""
    from headroom.proxy.gateway_shared_turns import TOMBSTONE_SECONDS

    client = make_headroom_client()
    clock = FakeClock(monkeypatch, [client])
    turn_id = _expire_awaiting_round_1(client, clock)
    final = openai_text_response("done", {"prompt_tokens": 120, "completion_tokens": 7})
    clock.advance(TOMBSTONE_SECONDS - 1)
    stale = _relay_round(client, turn_id, 0, final)
    assert stale.status_code == 400 and "round 1" in stale.text, stale.text
    clock.advance(2)
    assert _relay_round(client, turn_id, 1, final).status_code == 404


def test_a_stale_round_on_one_replica_leaves_the_correction_for_another(
    replicas, shared_redis, outcome_spy, monkeypatch
):
    """No forwarding, two replicas on one Redis. A stale round 0 lands on A
    while A's Redis writes fail; the real round 1 then lands on B. The stale
    round must neither take the correction out of Redis nor touch its TTL, so
    B books round 1."""
    import redis

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    turn_id = _expire_awaiting_round_1(a, clock)
    (key,) = shared_redis.keys(f"*turn:done:{turn_id}")
    ttl = shared_redis.pttl(key)
    b_outcomes = outcome_spy(b)
    final = openai_text_response("done", {"prompt_tokens": 120, "completion_tokens": 7})

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise redis.ResponseError("OOM command not allowed")

    client = a.app.state.proxy.gateway_shared_turns._client
    with monkeypatch.context() as patch:
        patch.setattr(client, "set", refuse)
        assert _relay_round(a, turn_id, 0, final).status_code == 400
    assert shared_redis.pttl(key) <= ttl
    late = _relay_round(b, turn_id, 1, final)
    assert late.status_code == 200 and late.json()["status"] == "late", late.text
    assert [o.provider_input_tokens for o in b_outcomes] == [120]


# --------------------------------------------------------------------------- #
# An owner that cannot confirm its claim waits instead of booking             #
# --------------------------------------------------------------------------- #


def test_an_owner_whose_take_fails_waits_to_confirm_its_claim(replicas, outcome_spy, monkeypatch):
    """Another replica took the record. The owner's take then hits a
    connection error, so its Guard skips the fallback delete too. The owner
    must not book the turn on that: it waits, and once Redis answers it sees
    the other claim and stands down."""
    import redis

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    a_outcomes = outcome_spy(a)
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-claim")).json()["turn_id"]
    b_shared = b.app.state.proxy.gateway_shared_turns
    assert isinstance(b_shared.take(turn_id), dict)
    assert b_shared.settle(turn_id)  # B booked it

    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise redis.ConnectionError("connection refused")

    shared = proxy.gateway_shared_turns
    with monkeypatch.context() as patch:
        patch.setattr(shared, "_take_script", unreachable)
        clock.advance(proxy.gateway_turns.ttl_seconds + 1)
        a.portal.call(proxy.gateway_turns.sweep)
        a.portal.call(_yield_loop)
        assert a_outcomes == []
        assert proxy.gateway_turns.get(turn_id) is not None  # still waiting to claim
    shared._guard._skip_until = 0.0  # Redis is back
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert a_outcomes == []
    assert proxy.gateway_turns.get(turn_id) is None


# --------------------------------------------------------------------------- #
# A re-drive renews the owner's URL pin with the turn's deadline              #
# --------------------------------------------------------------------------- #


def test_a_redrive_renews_the_owners_url_pin(addressed_replicas, monkeypatch):
    """TTL 900 s: the pin first lasts until t=1,500. Round 0 re-drives at
    t=800, so the turn lives until t=1,700. With the owner's advertisement
    lapsed, round 1 on another replica at t=1,501 must still reach the owner."""
    a, b, _ = addressed_replicas
    clock = FakeClock(monkeypatch, addressed_replicas)
    registry = a.app.state.proxy.gateway_turns
    monkeypatch.setattr(registry, "ttl_seconds", 900.0)
    turn_id = _open_redrive_turn(a)
    clock.advance(800)
    search = _search_call({"prompt_tokens": 100, "completion_tokens": 5})
    assert _relay_round(a, turn_id, 0, search).json()["action"] == "redrive"
    clock.advance(701)
    final = openai_text_response("done", {"prompt_tokens": 120, "completion_tokens": 7})
    answer = _relay_round(b, turn_id, 1, final)
    assert answer.status_code == 200 and answer.json()["action"] == "done", answer.text


# --------------------------------------------------------------------------- #
# A fetched tracker never undoes an eviction                                  #
# --------------------------------------------------------------------------- #


def _evict_during_fetch(client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """While ``client`` fetches a newer shared tracker, another session's turn
    takes the only tracker slot."""
    proxy = client.app.state.proxy
    shared = proxy.shared_compress_sessions
    fetch = shared.fetch

    def fetch_then_evict(*args: Any, **kwargs: Any) -> Any:
        newer = fetch(*args, **kwargs)
        proxy.session_tracker_store.get_or_create("compress\x00other", "openai")
        return newer

    monkeypatch.setattr(shared, "fetch", fetch_then_evict)


def _next_turn(history: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    return [
        *history,
        {"role": "assistant", "content": f"answer {n}"},
        {"role": "user", "content": f"question {n}"},
    ]


@pytest.mark.parametrize("path", ["request", "relay"])
def test_a_fetched_tracker_does_not_undo_an_eviction(replicas, monkeypatch, path):
    a, b, _ = replicas
    store = a.app.state.proxy.session_tracker_store
    monkeypatch.setattr(store, "_max_sessions", 1)  # read when the store is built
    history = big_tool_history()
    turn = compress(a, _chat(history, "conv-cap")).json()
    history = _next_turn(history, 1)
    assert compress(b, _chat(history, "conv-cap")).status_code == 200  # newer, shared
    _evict_during_fetch(a, monkeypatch)
    if path == "request":
        assert compress(a, _chat(_next_turn(history, 2), "conv-cap")).status_code == 200
    else:
        usage = {
            "prompt_tokens": 900,
            "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 800},
        }
        body = {"turn_id": turn["turn_id"], "status": 200, "usage": usage}
        assert a.post("/v1/compress/response", json=body).status_code == 200
    assert len(store._trackers) == 1, list(store._trackers)


def test_an_owner_whose_take_reply_was_lost_books_its_own_claim(replicas, outcome_spy, monkeypatch):
    """Redis ran the owner's take, but the reply was lost and the fallback
    delete was skipped. Once Redis answers, the marker the owner finds is its
    own: it books the turn, once."""
    import redis

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    outcomes = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    shared = proxy.gateway_shared_turns
    compress(a, _chat(big_tool_history(), "conv-own-claim"))
    take = shared._take_script

    def take_then_lose_the_reply(*args: Any, **kwargs: Any) -> Any:
        take(*args, **kwargs)
        raise redis.ConnectionError("connection reset by peer")

    with monkeypatch.context() as patch:
        patch.setattr(shared, "_take_script", take_then_lose_the_reply)
        clock.advance(proxy.gateway_turns.ttl_seconds + 1)
        a.portal.call(proxy.gateway_turns.sweep)
        a.portal.call(_yield_loop)
    assert [o for spy in outcomes for o in spy] == []
    shared._guard._skip_until = 0.0  # Redis is back
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert len([o for spy in outcomes for o in spy]) == 1


def _lose_the_take_reply(monkeypatch: Any, shared: Any) -> None:
    import redis

    take = shared._take_script

    def take_then_lose_the_reply(*args: Any, **kwargs: Any) -> Any:
        take(*args, **kwargs)
        raise redis.ConnectionError("connection reset by peer")

    monkeypatch.setattr(shared, "_take_script", take_then_lose_the_reply)


def test_a_relay_whose_claim_reply_was_lost_is_booked_on_retry(replicas, outcome_spy, monkeypatch):
    """B's take of A's usage-only turn committed in Redis but B lost the reply.
    The gateway gets a retryable answer, not unknown_turn, and the retry books
    the provider's usage once; A's expiry then books nothing."""
    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    turn_id = compress(a, _chat(big_tool_history(), "conv-lost-claim")).json()["turn_id"]
    shared_b = b.app.state.proxy.gateway_shared_turns
    with monkeypatch.context() as patch:
        _lose_the_take_reply(patch, shared_b)
        lost = _relay(b, turn_id)
    assert lost.status_code == 503, lost.text
    assert [o for spy in spies for o in spy] == []
    shared_b._guard._skip_until = 0.0  # Redis answers again

    assert _relay(b, turn_id).status_code == 200
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_an_owner_does_not_book_a_claim_its_claimant_left_unsettled(
    replicas, outcome_spy, monkeypatch
):
    """B's take committed but B lost the reply and no retry came. A cannot tell
    that from B having booked it, so past the claim's lease A stands down: a
    missing row is safer than a double booking."""
    from headroom.proxy.gateway_shared_turns import CLAIM_LEASE_SECONDS

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-orphan-claim")).json()["turn_id"]
    with monkeypatch.context() as patch:
        _lose_the_take_reply(patch, b.app.state.proxy.gateway_shared_turns)
        assert _relay(b, turn_id).status_code == 503
    clock.advance(max(proxy.gateway_turns.ttl_seconds, CLAIM_LEASE_SECONDS) + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o for spy in spies for o in spy] == []


def _advance_monotonic(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Move the shared-turn store's monotonic clock on. Only that module's
    clock: the event loops keep the real one."""
    import time
    from types import SimpleNamespace

    from headroom.proxy import gateway_shared_turns

    clock = SimpleNamespace(
        time=time.time, sleep=time.sleep, monotonic=lambda: time.monotonic() + seconds
    )
    monkeypatch.setattr(gateway_shared_turns, "time", clock)


def test_a_retry_while_the_claimant_is_still_booking_is_not_booked_twice(
    replicas, outcome_spy, monkeypatch
):
    """B is still booking its claim (its first handler holds it) when the
    gateway retries to B: the retry gets a retryable 503, not a second copy of
    the draft, however long the first handler takes; once it lets go, a retry
    books it once."""
    from headroom.proxy.gateway_shared_turns import CLAIM_LEASE_SECONDS

    a, b, _ = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = compress(a, _chat(big_tool_history(), "conv-inflight")).json()["turn_id"]
    shared_b = b.app.state.proxy.gateway_shared_turns
    assert isinstance(shared_b.take(turn_id), dict)  # the first handler's claim

    assert _relay(b, turn_id).status_code == 503
    _advance_monotonic(monkeypatch, CLAIM_LEASE_SECONDS + 1)
    assert _relay(b, turn_id).status_code == 503
    assert [o for spy in spies for o in spy] == []
    shared_b.release(turn_id)  # the first handler failed before booking
    assert _relay(b, turn_id).status_code == 200
    assert [o.output_tokens for spy in spies for o in spy] == [7]


@pytest.mark.parametrize("late", [False, True], ids=["pending-turn", "late-relay"])
def test_a_booking_slower_than_the_lease_is_booked_once(replicas, monkeypatch, late):
    """B's real handler is still writing the outcome when the claim's lease
    passes. A retry to B gets 503 until that write ends, then finds the turn
    booked."""
    import asyncio

    from headroom.proxy.gateway_shared_turns import CLAIM_LEASE_SECONDS

    a, b, _ = replicas
    if late:
        turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-slow-late")
    else:
        turn_id = compress(a, _chat(big_tool_history(), "conv-slow")).json()["turn_id"]
    started, finish = threading.Event(), threading.Event()
    booked: list[int] = []

    async def slow_write(outcome: Any) -> None:
        started.set()
        while not finish.is_set():
            await asyncio.sleep(0.01)
        booked.append(outcome.output_tokens)

    monkeypatch.setattr(b.app.state.proxy, "_record_request_outcome", slow_write)
    answers: list[Any] = []
    first = threading.Thread(target=lambda: answers.append(_relay(b, turn_id)))
    first.start()
    try:
        assert started.wait(10)
        _advance_monotonic(monkeypatch, CLAIM_LEASE_SECONDS + 1)
        # Without the guard the retry books too: let its write end, not hang.
        threading.Timer(5, finish.set).start()
        assert _relay(b, turn_id).status_code == 503
    finally:
        finish.set()
        first.join(10)
    assert [r.status_code for r in answers] == [200]
    assert _relay(b, turn_id).status_code == 404
    assert booked == [7]


@pytest.mark.parametrize("late", [False, True], ids=["pending-turn", "late-relay"])
@pytest.mark.parametrize("error", ["cancelled", "failed"])
def test_a_relay_stopped_during_its_write_settles_its_claim(
    replicas, outcome_spy, monkeypatch, error, late
):
    """B's handler stops after its outcome write began. The write may still
    finish, so the claim is settled at once: no retry waits on it, and neither
    a retry nor A's expiry books the turn again."""
    import asyncio

    a, b, c = replicas
    spies = [outcome_spy(r) for r in replicas]
    proxy_a, proxy_b = a.app.state.proxy, b.app.state.proxy
    if late:
        turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-stopped-late")
    else:
        turn_id = compress(a, _chat(big_tool_history(), "conv-stopped-write")).json()["turn_id"]
    record = proxy_b._record_request_outcome

    async def written_then_stopped(outcome: Any) -> None:
        await record(outcome)
        raise asyncio.CancelledError if error == "cancelled" else RuntimeError("ledger failed")

    with monkeypatch.context() as patch:
        patch.setattr(proxy_b, "_record_request_outcome", written_then_stopped)
        with pytest.raises(BaseException):  # noqa: B017 - the portal wraps a cancel
            _relay(b, turn_id)
    assert not proxy_b.gateway_shared_turns._in_flight
    assert _relay(b, turn_id).status_code == 404
    assert _relay(c, turn_id).status_code == 404
    clock = FakeClock(monkeypatch, replicas)
    clock.advance(proxy_a.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy_a.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    booked = [o.output_tokens for spy in spies for o in spy]
    assert booked == ([0, 7] if late else [7])  # late: after the expiry's estimate


def test_a_claim_on_an_unusable_record_is_handed_back(replicas, outcome_spy, monkeypatch):
    """B cannot decode A's record (another version wrote it), so B books
    nothing and hands the claim back: A's expiry books its own copy."""
    from headroom.proxy import gateway_turn

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-unusable")).json()["turn_id"]

    def unusable(fields: Any) -> Any:
        raise TypeError("unexpected field")

    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "decode_outcome", unusable)
        assert _relay(b, turn_id).status_code == 404
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [len(spy) for spy in spies] == [1, 0, 0]


def test_an_expiry_that_fails_before_booking_hands_its_claim_back(
    replicas, outcome_spy, monkeypatch
):
    """A's expiry claims the turn, then fails before booking it: a relay to
    another replica can still take the turn and book its usage."""
    from headroom.proxy import gateway_turn

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-expiry-fails")).json()["turn_id"]

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("booking failed")

    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "turn_bookings", broken)
        a.portal.call(proxy.gateway_turns.sweep)
    assert not proxy.gateway_shared_turns._in_flight
    assert _relay(b, turn_id).status_code == 200
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_a_relay_that_stops_before_booking_hands_its_claim_back(replicas, outcome_spy, monkeypatch):
    """B claims A's usage-only turn, then its handler stops (cancelled or
    failed) before the outcome write starts. The claim goes back, so a retry
    on a surviving replica books the provider usage, once."""
    from headroom.proxy import gateway_turn

    a, b, c = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = compress(a, _chat(big_tool_history(), "conv-stopped")).json()["turn_id"]

    async def stopped(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("replica shutting down")

    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "apply_session_usage", stopped)
        with pytest.raises(RuntimeError):
            _relay(b, turn_id)
    assert [o for spy in spies for o in spy] == []
    assert _relay(c, turn_id).status_code == 200
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_an_owner_whose_relay_stopped_before_booking_asks_redis_again(
    replicas, outcome_spy, monkeypatch
):
    """A both registered the turn and got the relay, then stopped before
    booking. B's retry books the usage; A's expiry must see that in Redis and
    record nothing more."""
    from headroom.proxy import gateway_turn

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-owner-stopped")).json()["turn_id"]

    async def stopped(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("replica shutting down")

    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "apply_session_usage", stopped)
        with pytest.raises(RuntimeError):
            _relay(a, turn_id)
    assert _relay(b, turn_id).status_code == 200
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_an_owner_books_the_usage_of_its_interrupted_relay_on_expiry(
    replicas, outcome_spy, monkeypatch
):
    """A's own relay stopped before booking and no retry came: A's expiry books
    the provider usage that relay carried, not a usage-free estimate."""
    from headroom.proxy import gateway_turn

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-owner-no-retry")).json()["turn_id"]

    async def stopped(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("replica shutting down")

    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "apply_session_usage", stopped)
        with pytest.raises(RuntimeError):
            _relay(a, turn_id)
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]
    # The gateway retries that relay after all: it was booked, not estimated,
    # so no late correction may add it again.
    for replica in replicas:
        assert _relay(replica, turn_id).status_code != 200
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_an_interrupted_failed_relay_keeps_its_late_correction(
    shared_redis, make_headroom_client, monkeypatch
):
    """The owner's relay of a failed provider call (billed nothing) stopped
    before booking; expiry books the usual estimate. A retry of that relay must
    still find the tombstone and clear the estimate."""
    from headroom.proxy import gateway_turn

    a = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [a])
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-failed-stop")).json()["turn_id"]
    usage = {"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 800}}
    body = {"turn_id": turn_id, "status": 503, "usage": usage}

    async def stopped(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("replica shutting down")

    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "apply_session_usage", stopped)
        with pytest.raises(RuntimeError):
            a.post("/v1/compress/response", json=body)
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert proxy.cost_tracker.period_cost_breakdown()["estimated_usd"] > 0
    assert a.post("/v1/compress/response", json=body).json()["status"] == "late"
    assert proxy.cost_tracker.period_cost_breakdown()["estimated_usd"] == 0


def test_a_failed_settlement_is_never_booked_again(replicas, outcome_spy, monkeypatch):
    """B booked the relay but Redis dropped the settle. Neither a retry to B nor
    A's expiry after the claim's lease may book the turn a second time."""
    import redis

    from headroom.proxy.gateway_shared_turns import CLAIM_LEASE_SECONDS

    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    proxy = a.app.state.proxy
    turn_id = compress(a, _chat(big_tool_history(), "conv-unsettled")).json()["turn_id"]
    shared_b = b.app.state.proxy.gateway_shared_turns

    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise redis.ConnectionError("connection reset by peer")

    with monkeypatch.context() as patch:
        patch.setattr(shared_b, "_settle_script", unreachable)
        assert _relay(b, turn_id).status_code == 200
    shared_b._guard._skip_until = 0.0  # Redis answers again
    assert _relay(b, turn_id).status_code != 200
    clock.advance(max(proxy.gateway_turns.ttl_seconds, CLAIM_LEASE_SECONDS) + 1)
    a.portal.call(proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_an_owners_relay_that_expires_its_turn_during_an_outage_can_retry(
    replicas, outcome_spy, monkeypatch
):
    """The relay itself expires the turn (no sweep ran) while Redis answers
    neither claim call: the gateway must get the retryable 503, and the retry
    books the turn once Redis is back."""
    import redis

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    outcomes = outcome_spy(a)
    proxy = a.app.state.proxy
    shared = proxy.gateway_shared_turns
    turn_id = compress(a, _chat(big_tool_history(), "conv-retry")).json()["turn_id"]

    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise redis.ConnectionError("connection refused")

    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    with monkeypatch.context() as patch:
        patch.setattr(shared, "_take_script", unreachable)
        first = _relay(a, turn_id)
    assert first.status_code == 503, first.text
    assert first.json()["error"]["type"] == "shared_store_unavailable"
    shared._guard._skip_until = 0.0
    assert _relay(a, turn_id).status_code == 200
    assert [o.output_tokens for o in outcomes] == [7]


def test_a_deferred_claim_never_grows_the_registry_past_its_cap(replicas, outcome_spy, monkeypatch):
    """Cap 1, Redis down: a second turn evicts the first, whose claim cannot
    be confirmed. It waits outside the live-turn cap, and once Redis is back
    the sweep books it, once, with no relay."""
    import redis

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    outcomes = outcome_spy(a)
    proxy = a.app.state.proxy
    registry = proxy.gateway_turns
    shared = proxy.gateway_shared_turns
    monkeypatch.setattr(registry, "max_entries", 1)

    def unreachable(*args: Any, **kwargs: Any) -> Any:
        raise redis.ConnectionError("connection refused")

    first = compress(a, _chat(big_tool_history(), "conv-cap-1")).json()["turn_id"]
    with monkeypatch.context() as patch:
        patch.setattr(shared, "_take_script", unreachable)
        compress(a, _chat(big_tool_history(), "conv-cap-2"))  # evicts the first
        a.portal.call(_yield_loop)
    assert len(registry) == 1 and outcomes == []
    shared._guard._skip_until = 0.0  # Redis is back
    clock.advance(31)
    a.portal.call(registry.sweep)
    a.portal.call(_yield_loop)
    assert len(outcomes) == 1 and len(registry) == 1
    assert registry.get(first) is None


@pytest.mark.parametrize(
    ("first", "final"),
    [
        pytest.param((1_000, 5), (0, 7), id="final-zero"),
        pytest.param((0, 5), (1_000, 7), id="first-zero"),
    ],
)
def test_a_call_with_zero_input_adds_no_prompt_estimate(
    make_headroom_client, monkeypatch, first, final
):
    """One call reports an explicit zero input, in either position. The turn
    costs exactly the two calls as billed: Headroom's local prompt estimate
    stands in only for an input count the provider omitted, never for a 0."""
    client = make_headroom_client(cost_tracking_enabled=True)
    tracker = client.app.state.proxy.cost_tracker
    turn_id = _open_redrive_turn(client)
    search = _search_call({"prompt_tokens": first[0], "completion_tokens": first[1]})
    assert _relay_round(client, turn_id, 0, search).json()["action"] == "redrive"
    done = openai_text_response("done", {"prompt_tokens": final[0], "completion_tokens": final[1]})
    assert _relay_round(client, turn_id, 1, done).json()["action"] == "done"
    expected = sum(
        tracker.estimate_cost(model="gpt-4o", input_tokens=i, output_tokens=o) or 0.0
        for i, o in (first, final)
    )
    assert tracker.get_period_cost() == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# Writes Redis ran but whose reply was lost                                    #
# --------------------------------------------------------------------------- #


def _lose_turn_write_replies(monkeypatch: Any, shared: Any) -> None:
    """Redis runs the turn record's SET, then the reply is lost."""
    import redis

    write = shared._client.set

    def set_then_lose_the_reply(key: Any, *args: Any, **kwargs: Any) -> Any:
        result = write(key, *args, **kwargs)
        if str(key).startswith(shared._prefix):
            raise redis.ConnectionError("connection reset by peer")
        return result

    monkeypatch.setattr(shared._client, "set", set_then_lose_the_reply)


def _register_with_a_lost_reply(client: Any, monkeypatch: Any, session_id: str) -> str:
    shared = client.app.state.proxy.gateway_shared_turns
    with monkeypatch.context() as patch:
        _lose_turn_write_replies(patch, shared)
        turn_id = compress(client, _chat(big_tool_history(), session_id)).json()["turn_id"]
    shared._guard._skip_until = 0.0  # Redis answers again
    return turn_id


def test_a_turn_whose_registration_reply_was_lost_is_booked_once(
    replicas, outcome_spy, shared_redis, monkeypatch
):
    """A's SET of the shared record committed but its reply was lost, so A
    cannot tell the record is there. B takes it and books the relay; A's
    expiry asks Redis first and books nothing more."""
    a, b, _ = replicas
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _register_with_a_lost_reply(a, monkeypatch, "conv-lost-put")
    assert shared_redis.exists(f"headroom:turn:{turn_id}")  # the SET ran
    assert _relay(b, turn_id).status_code == 200
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [7]


def test_a_turn_whose_registration_reply_was_lost_books_its_estimate_when_redis_is_down(
    replicas, outcome_spy, monkeypatch
):
    """Neither the take nor the delete reaches Redis at expiry: the owner of a
    turn that may be shared counts its estimate rather than leave it unbooked."""
    from headroom.proxy.gateway_shared_turns import UNAVAILABLE

    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _register_with_a_lost_reply(a, monkeypatch, "conv-lost-put-down")
    shared = a.app.state.proxy.gateway_shared_turns
    monkeypatch.setattr(shared, "take", lambda _id: UNAVAILABLE)
    monkeypatch.setattr(shared, "discard", lambda _id: False)
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 1)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    assert [o.output_tokens for spy in spies for o in spy] == [0]
    assert turn_id not in a.app.state.proxy.gateway_turns._awaiting_claim


def _expire_unrelayed(replicas: list[Any], monkeypatch: Any, session_id: str) -> str:
    """A turn on A that expires with no relay: its correction tombstone is shared."""
    a = replicas[0]
    clock = FakeClock(monkeypatch, replicas)
    turn_id = compress(a, _chat(big_tool_history(), session_id)).json()["turn_id"]
    clock.advance(a.app.state.proxy.gateway_turns.ttl_seconds + 120)
    a.portal.call(a.app.state.proxy.gateway_turns.sweep)
    a.portal.call(_yield_loop)
    return turn_id


def _lose_tombstone_claim_replies(monkeypatch: Any, shared: Any, lost: int) -> list[Any]:
    """The first ``lost`` claims of a tombstone run in Redis, then lose their reply."""
    import redis

    take = shared._take_script
    replies: list[Any] = []

    def take_then_lose_the_reply(*args: Any, **kwargs: Any) -> Any:
        result = take(*args, **kwargs)
        if ":done:" not in str(kwargs.get("keys")):
            return result
        replies.append(result)
        if len(replies) <= lost:
            raise redis.ConnectionError("connection reset by peer")
        return result

    monkeypatch.setattr(shared, "_take_script", take_then_lose_the_reply)
    return replies


def _late_bookings(spies: list[Any]) -> list[int]:
    return [o.output_tokens for spy in spies for o in spy if o.usage_correction]


def test_a_late_relay_whose_claim_reply_was_lost_is_booked_once(replicas, outcome_spy, monkeypatch):
    """B's first claim of A's expiry tombstone committed but its reply was
    lost. B's own retry recovers its claim: the correction is booked once, and
    the same relay delivered again, here or elsewhere, books nothing."""
    _, b, c = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-lost-dig")
    with monkeypatch.context() as patch:
        _lose_tombstone_claim_replies(patch, b.app.state.proxy.gateway_shared_turns, lost=1)
        late = _relay(b, turn_id)
    assert late.status_code == 200 and late.json()["status"] == "late", late.text
    assert _relay(b, turn_id).status_code == 404  # the same relay again
    assert _relay(c, turn_id).status_code == 404  # ... on another replica
    assert _late_bookings(spies) == [7]


def test_a_late_relay_whose_claim_replies_were_all_lost_is_booked_on_redelivery(
    replicas, outcome_spy, monkeypatch
):
    """Every retry of B's claim lost its reply: the gateway is told to retry,
    and once Redis answers, the next delivery to B recovers B's claim and
    books the correction, once."""
    from headroom.proxy.gateway_shared_turns import DIG_UP_ATTEMPTS

    _, b, _ = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-lost-all")
    shared_b = b.app.state.proxy.gateway_shared_turns
    with monkeypatch.context() as patch:
        _lose_tombstone_claim_replies(patch, shared_b, lost=DIG_UP_ATTEMPTS)
        lost = _relay(b, turn_id)
    assert lost.status_code == 503, lost.text
    assert _late_bookings(spies) == []
    shared_b._guard._skip_until = 0.0  # Redis answers again
    assert _relay(b, turn_id).json()["status"] == "late"
    assert _relay(b, turn_id).status_code == 404
    assert _late_bookings(spies) == [7]


def test_an_overlapping_late_delivery_is_told_to_retry_and_books_once(
    replicas, outcome_spy, monkeypatch
):
    """B holds the tombstone's claim, unsettled, when C gets the same relay:
    C answers retry, not a second booking; once B has booked, C's retry finds
    it booked."""
    _, b, c = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-overlap")
    shared_b = b.app.state.proxy.gateway_shared_turns
    tombstone, consumed = shared_b.dig_up(turn_id, None)  # B's delivery, still booking
    assert consumed and isinstance(tombstone, dict)
    assert _relay(c, turn_id).status_code == 503
    assert _relay(b, turn_id).status_code == 503  # B's own handler is still on it
    shared_b.release(f"done:{turn_id}")  # no handler holds it (a lost reply)
    assert _relay(b, turn_id).json()["status"] == "late"
    assert _relay(c, turn_id).status_code == 404
    assert _late_bookings(spies) == [7]


def test_a_late_relay_whose_cleanup_failed_is_not_booked_again(replicas, outcome_spy, monkeypatch):
    """B booked the correction but Redis dropped the settle. A redelivery to
    B finds the booking it remembers; one to C finds B's claim unsettled and
    is told to retry. Usage and cost are counted once."""
    import redis

    _, b, c = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-lost-settle")
    shared_b = b.app.state.proxy.gateway_shared_turns

    def lose_the_settle(*args: Any, **kwargs: Any) -> Any:
        raise redis.ConnectionError("connection reset by peer")

    with monkeypatch.context() as patch:
        patch.setattr(shared_b, "_settle_script", lose_the_settle)
        assert _relay(b, turn_id).json()["status"] == "late"
    shared_b._guard._skip_until = 0.0
    assert _relay(c, turn_id).status_code == 503
    assert _relay(b, turn_id).status_code == 404  # B settles it now
    assert _relay(c, turn_id).status_code == 404
    assert _late_bookings(spies) == [7]


def test_a_stale_round_does_not_claim_the_tombstone(shared_redis, monkeypatch):
    """Neither a fresh tombstone nor this replica's own claim, left unsettled
    when round 1's claim replies were all lost, goes to a stale round 0."""
    from headroom.proxy.gateway_shared_turns import (
        CLAIMED,
        DIG_UP_ATTEMPTS,
        UNAVAILABLE,
        SharedTurns,
    )

    turns, other = SharedTurns(shared_redis), SharedTurns(shared_redis)
    tombstone = {"request_id": "req-1", "round": 1}
    assert turns.bury("t1", tombstone)
    assert turns.dig_up("t1", 0) == (tombstone, False)  # stale: left as it was
    with monkeypatch.context() as patch:
        _lose_tombstone_claim_replies(patch, turns, lost=DIG_UP_ATTEMPTS)
        assert turns.dig_up("t1", 1) == (UNAVAILABLE, False)
    turns._guard._skip_until = 0.0  # Redis answers again
    assert turns.dig_up("t1", 0) == (tombstone, False)  # still not for round 0
    assert other.dig_up("t1", 1) == (CLAIMED, False)
    assert turns.dig_up("t1", 1) == (tombstone, True)


def test_a_cancelled_late_booking_is_never_handed_out_again(replicas, monkeypatch):
    """The relay's handler is cancelled while its shielded outcome write may
    still finish: the claim is settled, not handed back for a second booking."""
    import asyncio

    from headroom.proxy import gateway_turn

    _, b, _ = replicas
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-cancelled")
    proxy = b.app.state.proxy
    tombstone, consumed = proxy.gateway_shared_turns.dig_up(turn_id, None)
    assert consumed

    async def cancelled(*args: Any, **kwargs: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(gateway_turn, "book_late_relay", cancelled)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            gateway_turn.book_claimed_late_relay(
                proxy, turn_id, tombstone, None, status=200, latency_ms=None
            )
        )
    assert not isinstance(proxy.gateway_shared_turns.dig_up(turn_id, None)[0], dict)


@pytest.mark.parametrize("shared", [True, False], ids=["shared-tombstone", "local-tombstone"])
def test_a_late_booking_cancelled_before_its_write_is_still_booked(replicas, monkeypatch, shared):
    """Cancelled while waiting for the expiry's own booking, before any
    correction was written: the correction is written once that booking ends,
    with no retry, also when the tombstone was only in this process."""
    import asyncio

    from headroom.proxy import gateway_turn

    a, b, _ = replicas
    replica = b if shared else a
    if not shared:
        monkeypatch.setattr(
            a.app.state.proxy.gateway_shared_turns, "bury", lambda *args, **kwargs: False
        )
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-cancelled-early")
    proxy = replica.app.state.proxy
    tombstone, consumed, _ = gateway_turn.dig_up_turn(proxy, turn_id, None)
    assert consumed and tombstone is not None
    written: list[Any] = []

    async def book(*args: Any, **kwargs: Any) -> Any:
        written.append(args)

    async def cancelled_while_waiting() -> None:
        expiry = asyncio.get_running_loop().create_future()
        proxy.gateway_turns.expiry_bookings[turn_id] = expiry
        task = asyncio.ensure_future(
            gateway_turn.book_claimed_late_relay(
                proxy, turn_id, tombstone, None, status=200, latency_ms=None
            )
        )
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert written == []
        del proxy.gateway_turns.expiry_bookings[turn_id]
        expiry.set_result(None)
        await _until(lambda: len(written) == 1)

    monkeypatch.setattr(gateway_turn, "book_late_relay", book)
    asyncio.run(cancelled_while_waiting())
    assert gateway_turn.dig_up_turn(proxy, turn_id, None) == (None, False, False)


class _CancelWhileWaitingForTheExpiry(dict):  # type: ignore[type-arg]
    """``expiry_bookings`` whose first lookup of ``turn_id`` cancels the relay's
    handler and reports the expiry's booking as running for a moment longer."""

    def __init__(self, turn_id: str) -> None:
        super().__init__()
        self.turn_id, self.fired = turn_id, False
        self.handler: Any = None

    def get(self, key: Any, default: Any = None) -> Any:
        import asyncio

        if key != self.turn_id or self.fired:
            return super().get(key, default)
        self.fired = True
        self.handler.cancel()
        expiry = asyncio.get_running_loop().create_future()
        asyncio.get_running_loop().call_later(0.05, expiry.set_result, None)
        return expiry


async def _until(done: Callable[[], bool], timeout: float = 5.0) -> None:
    """Yield the loop until ``done()``, failing after ``timeout`` seconds."""
    import asyncio

    async def poll() -> None:
        while not done():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


@pytest.mark.parametrize("timing", ["before-write", "during-write"])
def test_a_cancelled_late_relay_redelivered_books_one_correction(
    shared_redis, make_headroom_client, monkeypatch, timing
):
    """A late relay's handler is cancelled at /v1/compress/response, before
    its correction write or while the shielded write runs, and the gateway
    redelivers it. The ledger ends with one measured entry at the reported
    usage's price, the expiry's estimate replaced, not doubled."""
    import asyncio

    from headroom.proxy import gateway_turn
    from headroom.proxy import outcome as outcome_module

    model = "claude-sonnet-4-6"
    client = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [client])
    proxy = client.app.state.proxy
    tracker, metrics = proxy.cost_tracker, proxy.metrics
    turn_id = compress(client, {**_chat(big_tool_history(), "conv-cancel"), "model": model}).json()[
        "turn_id"
    ]
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    written: list[Any] = []  # outcomes whose funnel write finished
    emit = outcome_module.emit_request_outcome

    async def emit_and_note(proxy_: Any, outcome: Any) -> None:
        await emit(proxy_, outcome)
        written.append(outcome)

    monkeypatch.setattr(outcome_module, "emit_request_outcome", emit_and_note)
    client.portal.call(proxy.gateway_turns.sweep)
    client.portal.call(_until, lambda: len(written) == 1)  # the expiry's booking
    estimate = tracker.period_cost_breakdown()
    assert (estimate["records"], estimate["estimated_records"]) == (1, 1)
    assert estimate["measured_usd"] == 0 and estimate["estimated_usd"] > 0
    output_before = metrics.tokens_output_total

    corrections: list[Any] = []
    record = proxy._record_request_outcome

    async def recorded(outcome: Any) -> None:
        corrections.append(outcome)
        if timing == "during-write" and len(corrections) == 1:
            # Cancel the handler while it awaits the shielded write.
            asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)  # type: ignore[union-attr]
        await record(outcome)

    monkeypatch.setattr(proxy, "_record_request_outcome", recorded)
    if timing == "before-write":
        waiting = _CancelWhileWaitingForTheExpiry(turn_id)
        monkeypatch.setattr(proxy.gateway_turns, "expiry_bookings", waiting)
        book = gateway_turn.book_claimed_late_relay

        async def note_the_handler(*args: Any, **kwargs: Any) -> Any:
            waiting.handler = asyncio.current_task()
            return await book(*args, **kwargs)

        monkeypatch.setattr(gateway_turn, "book_claimed_late_relay", note_the_handler)
    usage = {
        "input_tokens": 1_000,
        "cache_read_input_tokens": 8_000,
        "cache_creation_input_tokens": 2_000,
        "output_tokens": 300,
    }
    body = {"turn_id": turn_id, "status": 200, "usage": usage}
    # The middleware reports the cancelled endpoint as it does a disconnect.
    with pytest.raises(RuntimeError, match="No response returned"):
        client.post("/v1/compress/response", json=body)
    # The booking finishes on its own, then settles the claim.
    client.portal.call(_until, lambda: len(written) == 2)
    client.portal.call(_until, lambda: not proxy.gateway_shared_turns._in_flight)

    assert client.post("/v1/compress/response", json=body).status_code == 404
    assert client.post("/v1/compress/response", json=body).status_code == 404

    assert [o.usage_correction for o in corrections] == [True]
    assert [o.usage_correction for o in written] == [False, True]
    assert corrections[0].output_tokens == 300
    assert metrics.tokens_output_total == output_before + 300
    # $0.0174 = 1,000 uncached at $3/M + 8,000 cache reads at $0.30/M
    # + 2,000 5m writes at $3.75/M + 300 output at $15/M.
    ledger = tracker.period_cost_breakdown()
    assert (ledger["records"], ledger["estimated_records"]) == (1, 0)
    assert ledger["estimated_usd"] == 0
    assert ledger["measured_usd"] == pytest.approx(0.0174)
    assert tracker.get_period_cost() == pytest.approx(0.0174)


# --------------------------------------------------------------------------- #
# A response half cancelled anywhere on its way books each call exactly once   #
# --------------------------------------------------------------------------- #


class _SuspendedFirstWrite:
    """The real accounting funnel, whose first write cancels the handler that
    is booking and then waits for :meth:`finish`. ``written`` holds the
    outcomes whose write finished."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import asyncio

        from headroom.proxy import gateway_turn
        from headroom.proxy import outcome as outcome_module

        self.written: list[Any] = []
        self._finish = threading.Event()
        self._handler: Any = None
        started = False
        emit = outcome_module.emit_request_outcome

        def noting_the_handler(step: Any) -> Any:
            async def noted(*args: Any, **kwargs: Any) -> Any:
                if self._handler is None:
                    self._handler = asyncio.current_task()
                return await step(*args, **kwargs)

            return noted

        async def write(proxy: Any, outcome: Any) -> None:
            nonlocal started
            if not started:
                started = True
                self._handler.cancel()
                await _until(self._finish.is_set)
            await emit(proxy, outcome)
            self.written.append(outcome)

        for name in ("apply_session_usage", "book_claimed_late_relay"):
            step = getattr(gateway_turn, name)
            monkeypatch.setattr(gateway_turn, name, noting_the_handler(step))
        monkeypatch.setattr(outcome_module, "emit_request_outcome", write)

    def finish(self) -> None:
        self._finish.set()


def _cancelled_relay(send: Callable[[], Any]) -> None:
    # The middleware reports the cancelled endpoint as it does a disconnect.
    with pytest.raises(RuntimeError, match="No response returned"):
        send()


@pytest.mark.parametrize("stopped", ["in-the-hook", "before-booking", "first-write"])
def test_a_final_round_cancelled_and_retried_books_every_call_once(
    make_headroom_client, monkeypatch, stopped
):
    """Two successful provider calls carry usage; the final handler is
    cancelled and the gateway retries. The real ledger holds each call's bill
    once, wherever the cancel landed."""
    import asyncio

    from headroom.proxy import gateway_turn
    from headroom.proxy import outcome as outcome_module

    client = make_headroom_client(cost_tracking_enabled=True)
    proxy = client.app.state.proxy
    tracker, metrics = proxy.cost_tracker, proxy.metrics
    turn_id = _open_redrive_turn(client)
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    assert _relay_round(client, turn_id, 0, first).json()["action"] == "redrive"
    output_before = metrics.tokens_output_total
    final = openai_text_response("done", {"prompt_tokens": 1200, "completion_tokens": 7})

    if stopped == "first-write":
        writes = _SuspendedFirstWrite(monkeypatch)
        _cancelled_relay(lambda: _relay_round(client, turn_id, 1, final))
        busy = _relay_round(client, turn_id, 1, final)  # the batch is still being written
        assert busy.status_code == 409, busy.text
        writes.finish()
        client.portal.call(_until, lambda: len(writes.written) == 2)
        written = writes.written
    else:
        written = []
        emit = outcome_module.emit_request_outcome

        async def noted(proxy_: Any, outcome: Any) -> None:
            await emit(proxy_, outcome)
            written.append(outcome)

        monkeypatch.setattr(outcome_module, "emit_request_outcome", noted)
        target, name = (
            (gateway_turn.SuspendedHookRunner, "resume")
            if stopped == "in-the-hook"
            else (gateway_turn, "apply_session_usage")
        )
        real = getattr(target, name)

        async def cancelled(*args: Any) -> Any:
            asyncio.current_task().cancel()  # type: ignore[union-attr]
            await asyncio.sleep(0) if stopped == "before-booking" else None
            return await real(*args)

        with monkeypatch.context() as patch:
            patch.setattr(target, name, cancelled)
            _cancelled_relay(lambda: _relay_round(client, turn_id, 1, final))
        assert written == []

    answer = _relay_round(client, turn_id, 1, final)
    assert answer.status_code == 200 and answer.json()["action"] == "done", answer.text
    assert answer.json()["billed_usage"]["output_tokens"] == 12
    assert _relay_round(client, turn_id, 1, final).status_code == 404

    assert [(o.output_tokens, o.usage_correction) for o in written] == [(5, False), (7, True)]
    assert metrics.tokens_output_total == output_before + 12
    bill = sum(
        tracker.estimate_cost(model="gpt-4o", input_tokens=prompt, output_tokens=output)
        for prompt, output in ((900, 5), (1200, 7))
    )
    assert bill > 0 and tracker.get_period_cost() == pytest.approx(bill)


def test_a_failed_write_does_not_drop_the_calls_after_it(make_headroom_client, monkeypatch):
    """The first of two bookings fails: the second is still recorded."""
    client = make_headroom_client()
    proxy = client.app.state.proxy
    turn_id = _open_redrive_turn(client)
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    assert _relay_round(client, turn_id, 0, first).json()["action"] == "redrive"
    seen: list[int] = []

    async def first_fails(outcome: Any) -> None:
        seen.append(outcome.output_tokens)
        if len(seen) == 1:
            raise RuntimeError("ledger failed")

    monkeypatch.setattr(proxy, "_record_request_outcome", first_fails)
    final = openai_text_response("done", {"prompt_tokens": 1200, "completion_tokens": 7})
    with pytest.raises(RuntimeError, match="ledger failed"):
        _relay_round(client, turn_id, 1, final)
    assert _relay_round(client, turn_id, 1, final).status_code == 200  # nothing left to book
    assert seen == [5, 7]


@pytest.mark.parametrize("late", [False, True], ids=["pending-turn", "late-relay"])
def test_a_claim_stays_guarded_until_a_cancelled_handlers_write_ends(replicas, monkeypatch, late):
    """B's handler is cancelled while its write is suspended: B and C answer
    retry until the write has ended, then find the turn booked."""
    a, b, c = replicas
    if late:
        turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-cancelled-write-late")
    else:
        turn_id = compress(a, _chat(big_tool_history(), "conv-cancelled-write")).json()["turn_id"]
    writes = _SuspendedFirstWrite(monkeypatch)
    _cancelled_relay(lambda: _relay(b, turn_id))
    assert [_relay(r, turn_id).status_code for r in (b, c)] == [503, 503]
    writes.finish()
    b.portal.call(_until, lambda: not b.app.state.proxy.gateway_shared_turns._in_flight)
    assert [_relay(r, turn_id).status_code for r in (b, c)] == [404, 404]
    assert [o.output_tokens for o in writes.written] == [7]


def test_an_interrupted_final_round_is_booked_on_expiry(make_headroom_client, monkeypatch):
    """The final handler stopped before booking and no retry came: expiry books
    both calls' reported usage, once."""
    from headroom.proxy import gateway_turn

    client = make_headroom_client(cost_tracking_enabled=True)
    clock = FakeClock(monkeypatch, [client])
    proxy = client.app.state.proxy
    turn_id = _open_redrive_turn(client)
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    assert _relay_round(client, turn_id, 0, first).json()["action"] == "redrive"
    final = openai_text_response("done", {"prompt_tokens": 1200, "completion_tokens": 7})

    async def stopped(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("replica shutting down")

    output_before = proxy.metrics.tokens_output_total
    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "apply_session_usage", stopped)
        with pytest.raises(RuntimeError, match="shutting down"):
            _relay_round(client, turn_id, 1, final)
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)
    client.portal.call(proxy.gateway_turns.sweep)
    client.portal.call(_until, lambda: proxy.metrics.tokens_output_total >= output_before + 12)
    assert _relay_round(client, turn_id, 1, final).status_code == 404
    assert proxy.metrics.tokens_output_total == output_before + 12


@pytest.mark.parametrize("stops", [False, True], ids=["finishes", "stops-then-retry"])
@pytest.mark.parametrize("status", [200, 429])
def test_a_turn_evicted_under_its_relay_books_what_the_relay_reported(
    make_headroom_client, monkeypatch, status, stops
):
    """A one-entry registry evicts a turn while its relay is being handled.
    The ledger ends with the provider's bill, nothing for a failed call,
    whether the handler finishes or stops and the gateway retries."""
    from headroom.proxy import gateway_turn

    client = make_headroom_client(cost_tracking_enabled=True)
    proxy = client.app.state.proxy
    proxy.gateway_turns.max_entries = 1
    turn_id = compress(client, _chat(big_tool_history(), "conv-evicted")).json()["turn_id"]
    turn = proxy.gateway_turns.get(turn_id)
    other = dataclasses.replace(turn, turn_id="other", outcome_draft=None)
    usage = {"prompt_tokens": 900, "completion_tokens": 7} if status == 200 else None
    body = {"turn_id": turn_id, "status": status, "usage": usage}
    output_before = proxy.metrics.tokens_output_total
    apply_usage = gateway_turn.apply_session_usage

    async def evicted(*args: Any) -> Any:
        proxy.gateway_turns.register(other)
        if stops:
            raise RuntimeError("client went away")
        return await apply_usage(*args)

    with monkeypatch.context() as patch:
        patch.setattr(gateway_turn, "apply_session_usage", evicted)
        if stops:
            with pytest.raises(RuntimeError, match="client went away"):
                client.post("/v1/compress/response", json=body)
        else:
            assert client.post("/v1/compress/response", json=body).status_code == 200
    assert proxy.gateway_turns.get(turn_id) is None
    client.portal.call(_until, lambda: not gateway_turn._BACKGROUND_TASKS)
    # A stopped failed call left an estimate, which its retry clears.
    retried = client.post("/v1/compress/response", json=body)
    assert retried.status_code == (200 if stops and status == 429 else 404), retried.text
    ledger = proxy.cost_tracker.period_cost_breakdown()
    bill = proxy.cost_tracker.estimate_cost(model="gpt-4o", input_tokens=900, output_tokens=7)
    assert ledger["estimated_usd"] == 0
    assert ledger["measured_usd"] == pytest.approx(bill if status == 200 else 0)
    assert proxy.metrics.tokens_output_total == output_before + (7 if status == 200 else 0)


@pytest.mark.parametrize("expiry_ends", [True, False], ids=["drained", "cut-short"])
def test_shutdown_neither_drops_nor_settles_an_unwritten_correction(
    replicas, outcome_spy, monkeypatch, expiry_ends
):
    """B shuts down while a disconnected late relay still waits for the
    expiry's booking. The correction is written before the store closes, or,
    past the drain's timeout, handed back for a retry on C."""
    import asyncio

    from headroom.proxy import gateway_turn

    _, b, c = replicas
    spies = [outcome_spy(r) for r in replicas]
    turn_id = _expire_unrelayed(replicas, monkeypatch, "conv-shutdown")
    proxy = b.app.state.proxy
    usage = gateway_turn.normalize_usage({"prompt_tokens": 900, "completion_tokens": 7})

    async def disconnect_then_shut_down() -> None:
        tombstone, consumed = proxy.gateway_shared_turns.dig_up(turn_id, None)
        assert consumed
        loop = asyncio.get_running_loop()
        expiry = loop.create_future()
        proxy.gateway_turns.expiry_bookings[turn_id] = expiry
        handler = asyncio.ensure_future(
            gateway_turn.book_claimed_late_relay(
                proxy, turn_id, tombstone, usage, status=200, latency_ms=None
            )
        )
        await asyncio.sleep(0.01)
        handler.cancel()
        if expiry_ends:
            loop.call_later(0.05, expiry.set_result, None)
        await gateway_turn.drain_bookings(5 if expiry_ends else 0.05)
        del proxy.gateway_turns.expiry_bookings[turn_id]

    b.portal.call(disconnect_then_shut_down)
    assert _late_bookings(spies) == ([7] if expiry_ends else [])
    assert _relay(c, turn_id).status_code == (404 if expiry_ends else 200)
    assert _late_bookings(spies) == [7]


def test_a_turn_evicted_under_its_hook_is_not_sent_a_re_drive(make_headroom_client, monkeypatch):
    """A one-entry registry evicts a turn while its hook runs, and the hook then
    asks for another provider call. Nothing could resume that hook, so the turn
    ends with the response it has, booked once."""
    from headroom.proxy import gateway_turn

    client = make_headroom_client()
    proxy = client.app.state.proxy
    proxy.gateway_turns.max_entries = 1
    turn_id = _open_redrive_turn(client)
    turn = proxy.gateway_turns.get(turn_id)
    other = dataclasses.replace(turn, turn_id="other", outcome_draft=None, runner=None)
    start = gateway_turn.SuspendedHookRunner.start

    async def evicted(*args: Any) -> Any:
        proxy.gateway_turns.register(other)
        return await start(*args)

    monkeypatch.setattr(gateway_turn.SuspendedHookRunner, "start", evicted)
    output_before = proxy.metrics.tokens_output_total
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    answer = _relay_round(client, turn_id, 0, first).json()
    assert (answer["action"], answer["rounds"]) == ("done", 0), answer
    assert proxy.metrics.tokens_output_total == output_before + 5
    assert _relay_round(client, turn_id, 0, first).status_code == 404


# --------------------------------------------------------------------------- #
# Shutdown in the middle of a batch: the rows left are booked elsewhere, once  #
# --------------------------------------------------------------------------- #


class _Ledger:
    """What reached one replica's real cost tracker and token totals."""

    def __init__(self, client: Any) -> None:
        self.proxy = client.app.state.proxy
        self.output_before = self.proxy.metrics.tokens_output_total

    @property
    def spend(self) -> float:
        return float(self.proxy.cost_tracker.get_period_cost())

    @property
    def output(self) -> int:
        return int(self.proxy.metrics.tokens_output_total - self.output_before)


def _bill(client: Any, *calls: tuple[int, int]) -> float:
    price = client.app.state.proxy.cost_tracker.estimate_cost
    return sum(price(model="gpt-4o", input_tokens=p, output_tokens=o) for p, o in calls)


def _block_row(
    monkeypatch: pytest.MonkeyPatch, proxy: Any, row: int, where: str
) -> tuple[threading.Event, threading.Event]:
    """Suspend ``proxy``'s ``row``-th booking ``before`` its write, or ``after`` its
    totals were written. Returns the event that lets it go on, and the one set
    once it is suspended."""
    from headroom.proxy import outcome as outcome_module

    go, suspended = threading.Event(), threading.Event()
    started, emit = [0], outcome_module.emit_request_outcome

    async def write(handler: Any, outcome: Any) -> None:
        if handler is not proxy:
            return await emit(handler, outcome)
        started[0] += 1
        if started[0] != row:
            return await emit(handler, outcome)
        if where == "after":
            await emit(handler, outcome)
        suspended.set()
        await _until(go.is_set, timeout=60)
        if where == "before":
            await emit(handler, outcome)

    monkeypatch.setattr(outcome_module, "emit_request_outcome", write)
    return go, suspended


def _shut_down_mid_batch(
    client: Any, monkeypatch: pytest.MonkeyPatch, *, row: int, where: str = "before"
) -> tuple[str, dict[str, Any], threading.Event]:
    """Relay both rounds of a two-call turn and shut the replica down while its
    ``row``-th row is being written, past what the drain waits for."""
    from headroom.proxy import server

    monkeypatch.setattr(server, "SHUTDOWN_CLOSE_TIMEOUT_SECONDS", 0.05)
    proxy = client.app.state.proxy
    turn_id = _open_redrive_turn(client)
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    assert _relay_round(client, turn_id, 0, first).json()["action"] == "redrive"
    final = openai_text_response("done", {"prompt_tokens": 1200, "completion_tokens": 7})
    go, suspended = _block_row(monkeypatch, proxy, row, where)
    relay = threading.Thread(
        target=lambda: _cancelled_relay(lambda: _relay_round(client, turn_id, 1, final))
    )
    relay.start()
    assert suspended.wait(10)
    client.portal.call(proxy.shutdown)
    relay.join(10)
    assert proxy.shared_compress_sessions is None, "the store is still open"
    return turn_id, final, go


@pytest.fixture
def three_ledgers(shared_redis, make_headroom_client):
    clients = [make_headroom_client(cost_tracking_enabled=True) for _ in range(3)]
    return clients, [_Ledger(c) for c in clients]


@pytest.mark.parametrize("recovered_by", ["retry", "sweep"])
@pytest.mark.parametrize(
    ("row", "where", "on_a", "on_b"),
    [
        (1, "before", [], [(900, 5), (1200, 7)]),
        (1, "after", [(900, 5)], [(1200, 7)]),
        (2, "before", [(900, 5)], [(1200, 7)]),
        (2, "after", [(900, 5), (1200, 7)], []),
    ],
)
def test_a_batch_cut_short_by_shutdown_is_finished_on_another_replica(
    three_ledgers, monkeypatch, row, where, on_a, on_b, recovered_by
):
    """A shuts down between or inside the rows of a two-call turn. Another
    replica books exactly the rows A did not, on a retry or on its own sweep;
    the write A had suspended adds nothing when it wakes."""
    from headroom.proxy import gateway_turn

    (a, b, c), ledgers = three_ledgers
    turn_id, final, go = _shut_down_mid_batch(a, monkeypatch, row=row, where=where)
    if recovered_by == "sweep":
        b.portal.call(gateway_turn.book_left_over, b.app.state.proxy)
    else:
        answer = _relay_round(b, turn_id, 1, final)
        assert answer.status_code == (200 if on_b else 404), answer.text
        if on_b:
            assert answer.json()["status"] == "late"
    go.set()
    a.portal.call(_until, lambda: not _writes_running(a))
    for replica in (b, c):
        assert _relay_round(replica, turn_id, 1, final).status_code == 404
        replica.portal.call(gateway_turn.book_left_over, replica.app.state.proxy)
    assert [ledger.output for ledger in ledgers] == [
        sum(o for _, o in on_a),
        sum(o for _, o in on_b),
        0,
    ]
    assert ledgers[0].spend == pytest.approx(_bill(a, *on_a))
    assert ledgers[1].spend == pytest.approx(_bill(a, *on_b))


def _writes_running(client: Any) -> bool:
    import asyncio

    tasks = asyncio.all_tasks(asyncio.get_running_loop())
    return any(t.get_coro().__name__ == "write" for t in tasks)


def test_a_restarted_replica_finishes_its_own_batch(
    shared_redis, make_headroom_client, monkeypatch
):
    """One replica, restarted after the shutdown closed its store: the
    new process, with nothing in memory, books the row the old one had not."""
    from headroom.proxy import gateway_turn

    old = make_headroom_client(cost_tracking_enabled=True)
    before = _Ledger(old)
    turn_id, final, _ = _shut_down_mid_batch(old, monkeypatch, row=2)

    new = make_headroom_client(cost_tracking_enabled=True)
    after = _Ledger(new)
    assert _relay_round(new, turn_id, 1, final).json()["status"] == "late"
    assert _relay_round(new, turn_id, 1, final).status_code == 404
    new.portal.call(gateway_turn.book_left_over, new.app.state.proxy)
    assert (before.output, after.output) == (5, 7)
    assert before.spend + after.spend == pytest.approx(_bill(new, (900, 5), (1200, 7)))


def test_a_replica_finishing_a_batch_can_itself_be_shut_down(three_ledgers, monkeypatch):
    """B takes A's rows and is shut down before writing any: C books them."""
    from headroom.proxy import gateway_turn

    (a, b, c), ledgers = three_ledgers
    turn_id, final, _ = _shut_down_mid_batch(a, monkeypatch, row=1)
    _block_row(monkeypatch, b.app.state.proxy, 1, "before")

    async def recover_then_shut_down() -> None:
        import asyncio

        sweep = asyncio.ensure_future(gateway_turn.book_left_over(b.app.state.proxy))
        await asyncio.sleep(0.05)
        assert not sweep.done()
        sweep.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sweep

    b.portal.call(recover_then_shut_down)
    assert _relay_round(c, turn_id, 1, final).json()["status"] == "late"
    assert [ledger.output for ledger in ledgers] == [0, 0, 12]


def test_an_expiry_cut_short_by_shutdown_is_booked_elsewhere(three_ledgers, monkeypatch):
    """A's sweep expires a turn with one billed call and A is shut down before
    that row is written. No relay is owed for it, so B's sweep books it."""
    from headroom.proxy import gateway_turn

    (a, b, _), ledgers = three_ledgers
    clock = FakeClock(monkeypatch, [a, b])
    proxy = a.app.state.proxy
    turn_id = _open_redrive_turn(a)
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    assert _relay_round(a, turn_id, 0, first).json()["action"] == "redrive"
    _block_row(monkeypatch, proxy, 1, "before")
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)

    async def expire_then_shut_down() -> None:
        proxy.gateway_turns.sweep()
        await gateway_turn.drain_bookings(0.05)

    a.portal.call(expire_then_shut_down)
    b.portal.call(gateway_turn.book_left_over, b.app.state.proxy)
    b.portal.call(gateway_turn.book_left_over, b.app.state.proxy)
    assert [ledger.output for ledger in ledgers] == [0, 5, 0]


def _shut_down_mid_expiry(client: Any, monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> str:
    """Expire a turn with no usage relayed, and shut the replica down before the
    estimate is written."""
    from headroom.proxy import gateway_turn

    proxy = client.app.state.proxy
    turn_id = compress(client, _chat(big_tool_history(), "conv-left-estimate")).json()["turn_id"]
    _block_row(monkeypatch, proxy, 1, "before")
    clock.advance(proxy.gateway_turns.ttl_seconds + 1)

    async def expire_then_shut_down() -> None:
        proxy.gateway_turns.sweep()
        await gateway_turn.drain_bookings(0.05)

    client.portal.call(expire_then_shut_down)
    return turn_id


def test_a_relay_is_told_to_retry_when_its_own_correction_is_unreachable(
    three_ledgers, monkeypatch
):
    """A's expiry was cut short by its shutdown, and B books the row it left.
    B then cannot read the tombstone for the relay's own usage: it must answer
    retry, not done, and the retry books that usage."""
    from headroom.proxy import gateway_turn

    (a, b, _), ledgers = three_ledgers
    turn_id = _shut_down_mid_expiry(a, monkeypatch, FakeClock(monkeypatch, [a, b]))
    shared = b.app.state.proxy.gateway_shared_turns
    with monkeypatch.context() as patch:
        patch.setattr(shared, "dig_up", lambda *args: (gateway_turn.UNAVAILABLE, False))
        assert _relay(b, turn_id).status_code == 503
    assert ledgers[1].spend > 0  # the estimate A left
    assert _relay(b, turn_id).json()["status"] == "late"
    assert _relay(b, turn_id).status_code == 404
    assert [ledger.output for ledger in ledgers] == [0, 7, 0]


@pytest.mark.parametrize("recovery", ["finished", "running", "evicted"])
def test_a_failed_call_clears_an_estimate_recovered_from_a_shutdown(
    three_ledgers, monkeypatch, recovery
):
    """B books the estimate A left, then a relay reports that the call failed:
    nothing was billed, so B's budget ends empty. A relay that comes while B is
    still booking the estimate waits for it. An estimate the capped cost history
    dropped is still in the budget, so it is cleared too."""
    from headroom.proxy import gateway_turn

    (a, b, c), ledgers = three_ledgers
    turn_id = _shut_down_mid_expiry(a, monkeypatch, FakeClock(monkeypatch, [a, b, c]))
    failed = {"turn_id": turn_id, "status": 429}
    proxy = b.app.state.proxy
    if recovery != "running":
        b.portal.call(gateway_turn.book_left_over, proxy)
        if recovery == "evicted":
            proxy.cost_tracker._costs.clear()
    else:
        go, suspended = _block_row(monkeypatch, proxy, 1, "before")
        sweep = b.portal.start_task_soon(gateway_turn.book_left_over, proxy)
        assert suspended.wait(10)
        for replica in (b, c):
            assert replica.post("/v1/compress/response", json=failed).status_code == 503
        go.set()
        sweep.result(10)
    assert ledgers[1].spend > 0
    assert b.post("/v1/compress/response", json=failed).json()["status"] == "late"
    assert [ledger.spend for ledger in ledgers] == [0, pytest.approx(0), 0]


def test_left_rows_whose_claim_reply_was_lost_stay_findable(three_ledgers, monkeypatch):
    """B's claim on A's rows commits but its reply is lost, and C sweeps after
    the lease: the rows stay listed, so B's next sweep books them."""
    from redis.exceptions import ConnectionError as RedisConnectionError

    from headroom.proxy import gateway_shared_turns, gateway_turn

    (a, b, c), ledgers = three_ledgers
    clock = FakeClock(monkeypatch, [a, b, c])
    _shut_down_mid_batch(a, monkeypatch, row=2)
    shared = b.app.state.proxy.gateway_shared_turns
    take = shared._take_script

    def lose_the_reply(*args: Any, **kwargs: Any) -> Any:
        take(*args, **kwargs)
        raise RedisConnectionError("reply lost")

    with monkeypatch.context() as patch:
        patch.setattr(shared, "_take_script", lose_the_reply)
        b.portal.call(gateway_turn.book_left_over, b.app.state.proxy)
    shared._guard._skip_until = 0.0  # Redis is back
    clock.advance(gateway_shared_turns.CLAIM_LEASE_SECONDS + 1)
    for replica in (c, b, c, b):
        replica.portal.call(gateway_turn.book_left_over, replica.app.state.proxy)
    assert [ledger.output for ledger in ledgers] == [5, 7, 0]


# --------------------------------------------------------------------------- #
# Attribution labels are those of the request that opened the turn, never of   #
# the request or sweep that books it                                           #
# --------------------------------------------------------------------------- #


@pytest.fixture
def labelled_ledgers(three_ledgers, monkeypatch):
    """``three_ledgers``' clients: the first opens turns as team alpha, the
    others relay as team bravo."""
    monkeypatch.setenv("HEADROOM_ATTRIBUTION_DIMENSIONS", "team,project")
    clients, _ = three_ledgers
    clients[0].headers.update({"X-Headroom-Team": "alpha", "X-Headroom-Project": "web"})
    for client in clients[1:]:
        client.headers.update({"X-Headroom-Team": "bravo", "X-Headroom-Project": "other"})
    return clients


def _booked_labels(client: Any) -> dict[str, dict[str, tuple[int, int]]]:
    """``{dimension: {label: (requests, input tokens)}}``, with the older
    per-project totals beside the dimensions."""
    snapshot = client.app.state.proxy.metrics.savings_tracker.snapshot()
    return {
        name: {label: (e["requests"], e["total_input_tokens"]) for label, e in entries.items()}
        for name, entries in {**snapshot["by_dimension"], "projects": snapshot["projects"]}.items()
    }


def _all_as_alpha(requests: int, tokens: int) -> dict[str, dict[str, tuple[int, int]]]:
    row = (requests, tokens)
    return {"team": {"alpha": row}, "project": {"web": row}, "projects": {"web": row}}


def test_a_relay_on_another_replica_books_the_turns_own_labels(labelled_ledgers):
    a, b, _ = labelled_ledgers
    turn_id = compress(a, _chat(big_tool_history(), "conv-labels")).json()["turn_id"]
    assert _relay(b, turn_id).status_code == 200
    assert _booked_labels(b) == _all_as_alpha(1, 900)


@pytest.mark.parametrize("relayed_to", [0, 1])
def test_a_late_relay_books_the_expired_turns_labels(labelled_ledgers, monkeypatch, relayed_to):
    a = labelled_ledgers[0]
    client = labelled_ledgers[relayed_to]
    clock = FakeClock(monkeypatch, labelled_ledgers)
    registry = a.app.state.proxy.gateway_turns
    turn_id = compress(a, _chat(big_tool_history(), "conv-labels-late")).json()["turn_id"]
    clock.advance(registry.ttl_seconds + 1)
    a.portal.call(registry.sweep)
    a.portal.call(_yield_loop)
    estimate = _booked_labels(a)["team"]["alpha"][1]
    client.headers.update({"X-Headroom-Team": "bravo", "X-Headroom-Project": "other"})
    usage = {"prompt_tokens": estimate + 50, "completion_tokens": 7}
    late = client.post("/v1/compress/response", json={"turn_id": turn_id, "usage": usage})
    assert late.json()["status"] == "late"
    # Only the prompt beyond the estimate, and never a second request.
    assert _booked_labels(client) == (
        _all_as_alpha(0, 50) if relayed_to else _all_as_alpha(1, estimate + 50)
    )


@pytest.mark.parametrize("recovered_by", ["retry", "sweep"])
def test_rows_left_by_a_shutdown_keep_their_labels(labelled_ledgers, monkeypatch, recovered_by):
    from headroom.proxy import gateway_turn

    a, b, _ = labelled_ledgers
    turn_id, final, _ = _shut_down_mid_batch(a, monkeypatch, row=2)
    if recovered_by == "sweep":
        b.portal.call(gateway_turn.book_left_over, b.app.state.proxy)
    else:
        assert _relay_round(b, turn_id, 1, final).json()["status"] == "late"
    assert _booked_labels(b) == _all_as_alpha(0, 1200)


def test_every_call_of_a_re_driven_turn_counts_under_its_labels(labelled_ledgers):
    a = labelled_ledgers[0]
    turn_id = _open_redrive_turn(a)
    first = _search_call({"prompt_tokens": 900, "completion_tokens": 5})
    assert _relay_round(a, turn_id, 0, first).json()["action"] == "redrive"
    final = openai_text_response("done", {"prompt_tokens": 1200, "completion_tokens": 7})
    assert _relay_round(a, turn_id, 1, final).json()["action"] == "done"
    assert _booked_labels(a) == _all_as_alpha(1, 2100)


def _outcome(attribution: dict[str, str] | None = None) -> Any:
    from headroom.proxy.outcome import RequestOutcome

    return RequestOutcome(
        request_id="r",
        provider="compress",
        model="gpt-4o",
        original_tokens=1000,
        optimized_tokens=600,
        output_tokens=0,
        tokens_saved=400,
        attempted_input_tokens=1000,
        attribution=attribution,
    )


@pytest.mark.parametrize("attribution", [None, {"team": "alpha"}])
def test_an_encoded_outcome_has_no_field_an_older_replica_lacks(attribution):
    """A replica from before labels passes every encoded field to its own
    ``RequestOutcome``, which has no ``attribution``."""
    from headroom.proxy.gateway_shared_turns import encode_outcome
    from headroom.proxy.outcome import RequestOutcome

    known = {f.name for f in dataclasses.fields(RequestOutcome)} - {"attribution"}
    assert set(json.loads(json.dumps(encode_outcome(_outcome(attribution))))) <= known


@pytest.mark.parametrize("booked_by", ["relay", "left-rows"])
def test_labels_a_handler_supplied_reach_another_replica(labelled_ledgers, booked_by):
    from headroom.proxy import gateway_turn

    a, b, _ = labelled_ledgers
    proxy, draft = a.app.state.proxy, _outcome({"team": "handler"})
    if booked_by == "left-rows":
        # The second row's labels must not come from the first.
        a.portal.call(gateway_turn.leave_rows, proxy, "t.left", [draft, _outcome()])
        b.portal.call(gateway_turn.book_left_over, b.app.state.proxy)
        teams = _booked_labels(b)["team"]
        assert {label: requests for label, (requests, _) in teams.items()} == {"handler": 1}
        assert b.app.state.proxy.metrics.savings_tracker.snapshot()["lifetime"]["requests"] == 2
        return

    async def register() -> None:
        gateway_turn.register_pending_turn(
            proxy,
            turn_id="t.relay",
            session_key=None,
            session_id=None,
            provider="openai",
            model="gpt-4o",
            body={"model": "gpt-4o", "messages": []},
            ctx=None,
            obligations=[gateway_turn.OBLIGATION_RELAY_USAGE],
            outcome_draft=draft,
            tags={},
            client=None,
        )

    a.portal.call(register)
    assert _relay(b, "t.relay").status_code == 200
    assert _booked_labels(b)["team"] == {"handler": (1, 900)}


def test_a_turn_booked_elsewhere_keeps_the_conversation_its_client_named(
    labelled_ledgers, monkeypatch
):
    from headroom.proxy.attribution import get_current_conversation

    a, b, _ = labelled_ledgers
    seen: list[str | None] = []

    async def spy(outcome: Any) -> None:
        seen.append(get_current_conversation())

    monkeypatch.setattr(b.app.state.proxy, "_record_request_outcome", spy)
    a.headers["X-Claude-Code-Session-Id"] = "alpha-session"
    turn_id = compress(a, _chat(big_tool_history(), "conv-named")).json()["turn_id"]
    b.headers["X-Claude-Code-Session-Id"] = "bravo-session"
    assert _relay(b, turn_id).status_code == 200
    assert seen == ["alpha-session"]


def test_booking_left_rows_leaves_the_sweepers_own_labels(labelled_ledgers):
    from headroom.proxy import gateway_turn
    from headroom.proxy.attribution import get_current_attribution, set_current_attribution

    a, b, _ = labelled_ledgers

    async def leave() -> None:
        set_current_attribution({"team": "alpha"})
        gateway_turn.leave_rows(a.app.state.proxy, "t.left", [_outcome()])

    async def sweep() -> dict[str, str]:
        set_current_attribution({"team": "sweeper"})
        assert await gateway_turn.book_left_over(b.app.state.proxy) == (True, False)
        return dict(get_current_attribution())

    a.portal.call(leave)
    assert b.portal.call(sweep) == {"team": "sweeper"}
    assert set(_booked_labels(b)["team"]) == {"alpha"}
