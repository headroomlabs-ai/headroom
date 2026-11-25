"""Derived sessions on ``/v1/compress`` gateway turns (GW-201).

A gateway turn that sends no ``config.session_id`` runs in session mode when it
carries Claude Code's session header. These tests protect what that must never
cost: replay is byte-exact turn over turn, conversations behind one gateway
token never share state, a forced id collision resets instead of blending, and
a timed-out turn records nothing.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from tests.gateway.conftest import compress
from tests.gateway.fake_provider import strip_cache_control
from tests.gateway.samples import SYSTEM_PROMPT, anthropic_tool_history, anthropic_tools

CLAUDE = "claude-sonnet-4-5"
CC = {"type": "ephemeral"}


def _turn_one(opening: str = "Get items") -> list[dict[str, Any]]:
    history = anthropic_tool_history()
    history[0]["content"] = opening
    history[-1]["content"][-1]["cache_control"] = CC
    return history


def _turn_two(opening: str = "Get items") -> list[dict[str, Any]]:
    history = anthropic_tool_history()
    history[0]["content"] = opening
    sort = {"role": "user", "content": [{"type": "text", "text": "Sort.", "cache_control": CC}]}
    return [*history, {"role": "assistant", "content": "Listed."}, sort]


def _diverging_turn(opening: str = "Get items") -> list[dict[str, Any]]:
    """Same opening message, then another conversation entirely."""
    rows = [{"id": i, "note": f"other-{i:03d}-" + "y" * 200} for i in range(200)]
    use = {"type": "tool_use", "id": "toolu_9", "name": "list_notes", "input": {}}
    result = {"type": "tool_result", "tool_use_id": "toolu_9", "content": json.dumps(rows)}
    return [
        {"role": "user", "content": opening},
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [{**result, "cache_control": CC}]},
    ]


def _send(client: Any, messages: list[dict[str, Any]], header: str = "cc-1", **extra: Any) -> Any:
    body = {
        "model": CLAUDE,
        "system": SYSTEM_PROMPT,
        "tools": anthropic_tools(),
        "max_tokens": 64,
        "messages": messages,
        "gateway": {"can_relay_response": True},
        **extra,
    }
    return compress(client, body, headers={"x-claude-code-session-id": header})


def _ok(resp: Any) -> dict[str, Any]:
    assert resp.status_code == 200, resp.text
    return resp.json()


def _tail(data: dict[str, Any]) -> str:
    return data["body"]["messages"][2]["content"][-1]["content"]


def test_next_turn_replays_the_compressed_tail_byte_for_byte(headroom_client) -> None:
    first = _ok(_send(headroom_client, _turn_one()))
    second = _ok(_send(headroom_client, _turn_two()))
    assert first["session"]["id"] == second["session"]["id"]
    assert len(_tail(first)) < len(_turn_one()[2]["content"][0]["content"])  # compressed
    sent_before = strip_cache_control(first["body"]["messages"])
    assert strip_cache_control(second["body"]["messages"][:3]) == sent_before


def test_conversations_sharing_one_gateway_token_get_separate_sessions(headroom_client) -> None:
    # Same token, same prompt and tools: the header or the opening message
    # (two subagents of one Claude Code session) tells them apart.
    ids = {
        _ok(_send(headroom_client, _turn_one(opening), header=header))["session"]["id"]
        for header, opening in (("cc-1", "Get items"), ("cc-2", "Get items"), ("cc-1", "Audit"))
    }
    assert len(ids) == 3


def test_principals_sending_one_header_never_share_a_session(headroom_client) -> None:
    from headroom.proxy.identity import set_identity_resolver

    def _session_for(principal: str) -> str:
        set_identity_resolver(lambda request, *, default: principal)
        return _ok(_send(headroom_client, _turn_one(), header="cc-shared"))["session"]["id"]

    try:
        tenant_a, tenant_b, tenant_a_again = (_session_for(p) for p in ("a", "b", "a"))
    finally:
        set_identity_resolver(None)
    assert tenant_a == tenant_a_again != tenant_b
    assert "cc-shared" not in tenant_a


def test_a_forced_collision_resets_instead_of_blending(make_headroom_client) -> None:
    shared, cold = make_headroom_client(), make_headroom_client()
    first = _ok(_send(shared, _turn_one()))
    other = _ok(_send(shared, _diverging_turn()))
    assert other["session"]["id"] == first["session"]["id"]  # the ids collide
    # The session forgot the first conversation's compressions...
    cache = shared.app.state.proxy._get_compression_cache(f"compress\x00{first['session']['id']}")
    first_raw = _turn_one()[2]["content"][0]["content"]
    assert cache.get_compressed(cache.content_hash(first_raw)) is None
    # ...so nothing from it reaches the second conversation, or back.
    assert other["body"]["messages"] == _ok(_send(cold, _diverging_turn()))["body"]["messages"]
    resumed = _ok(_send(shared, _turn_two()))
    fresh = _ok(_send(make_headroom_client(), _turn_two()))
    assert resumed["body"]["messages"] == fresh["body"]["messages"]


def test_a_timed_out_turn_answers_503_and_records_nothing(headroom_client, monkeypatch) -> None:
    from headroom.proxy.handlers import openai as openai_mod
    from headroom.transforms.pipeline import TransformPipeline

    finished = threading.Event()
    original = TransformPipeline.apply

    def _slow_apply(self: Any, *args: Any, **kwargs: Any) -> Any:
        time.sleep(0.6)
        try:
            return original(self, *args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(openai_mod, "COMPRESSION_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(TransformPipeline, "apply", _slow_apply)
    resp = _send(headroom_client, _turn_one())
    assert resp.status_code == 503, resp.text
    assert resp.json()["error"]["type"] == "compression_timeout"

    assert finished.wait(10)
    time.sleep(0.3)  # let the straggler reach its commit step
    store = headroom_client.app.state.proxy.session_tracker_store
    derived = [t for k, t in store._trackers.items() if k.startswith("compress\x00derived-")]
    assert derived and all(not t.get_last_original_messages() for t in derived)


@pytest.mark.parametrize("header", ["", "x" * 257])
def test_an_unusable_header_stays_stateless(headroom_client, header) -> None:
    assert "session" not in _ok(_send(headroom_client, _turn_one(), header=header))
