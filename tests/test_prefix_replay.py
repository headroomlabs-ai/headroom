"""HEADROOM_PREFIX_MODE=replay: a fresh process must re-send earlier messages as it sent them."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

from headroom.cache.prefix_replay import (
    ReplayMemo,
    _strip_cache_control,
    memo_tenant,
    replay_compress,
    tail_spans,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _pipeline(messages, frozen):
    """Compresses every unfrozen tool message except the very last message,
    and leaves a marked block alone, like the real router's recency and
    cache_control rules: output depends on position from the end."""
    out = []
    for i, m in enumerate(messages):
        if i >= frozen and m["role"] == "tool" and i != len(messages) - 1:
            if not any("cache_control" in b for b in m["content"]):
                m = {**m, "content": [{"type": "text", "text": m["content"][0]["text"][:3]}]}
        out.append(m)
    return out, None


def _tool(text, marked=False):
    block = {"type": "text", "text": text}
    if marked:
        block["cache_control"] = {"type": "ephemeral"}
    return {"role": "tool", "content": [block]}


def _conversation(turns, marked_turn):
    msgs = [{"role": "user", "content": "go"}]
    for t in range(turns):
        msgs += [_tool(f"result-{t}-aaaa", marked=(t == marked_turn)), _tool(f"tail-{t}-bbbb")]
        if t < turns - 1:
            msgs.append({"role": "assistant", "content": f"step {t}"})
    return msgs


def _unmarked(messages):
    return [_strip_cache_control(m) for m in messages]


def test_moved_cache_control_does_not_change_resent_bytes():
    previous = None
    for turns in range(1, 6):
        # The client moves its cache_control marker to the newest turn.
        messages = _conversation(turns, marked_turn=turns - 1)
        final, _ = replay_compress(messages, _pipeline, memo=None)
        if previous is not None:
            assert _unmarked(final[: len(previous)]) == _unmarked(previous)
        previous = final
    # Earlier tails were compressed; the marker is back where the client put it.
    assert final[1]["content"][0]["text"] == "res"
    assert final[-2]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_memo_eviction_changes_cpu_never_bytes():
    calls = []

    def counted(messages, frozen):
        calls.append(frozen)
        return _pipeline(messages, frozen)

    messages = _conversation(6, marked_turn=5)
    expected, _ = replay_compress(messages, counted, memo=None)
    no_memo_calls = len(calls)

    tiny = ReplayMemo(max_bytes=150)  # holds about one tail
    big = ReplayMemo(max_bytes=1 << 20)
    for memo in (tiny, big):
        replay_compress(messages, counted, memo=memo)  # warm
        calls.clear()
        assert replay_compress(messages, counted, memo=memo)[0] == expected
        assert memo.size_bytes <= memo.max_bytes
        if memo is big:
            assert len(calls) == 1  # only the live tail runs
        else:
            assert 1 < len(calls) <= no_memo_calls


def test_only_the_live_tail_counts_as_new_savings():
    from headroom.cache.prefix_replay import recomputing_earlier_turn

    seen = []

    def run(messages, frozen):
        seen.append((len(messages), recomputing_earlier_turn()))
        return _pipeline(messages, frozen)

    messages = _conversation(3, marked_turn=2)
    replay_compress(messages, run, memo=None)
    assert [flag for _, flag in seen] == [True, True, False]
    assert not recomputing_earlier_turn()


def test_client_marker_survives_when_compression_merges_blocks():
    def merge(messages, frozen):
        out = [
            {**m, "content": "merged"} if i >= frozen and m["role"] == "tool" else m
            for i, m in enumerate(messages)
        ]
        return out, None

    marked = _tool("big output", marked=True)
    final, _ = replay_compress([{"role": "user", "content": "go"}, marked], merge, memo=None)
    assert final[1]["content"] == "merged"
    assert final[1]["cache_control"] == {"type": "ephemeral"}


def test_memo_never_holds_a_retrieval_marker():
    # The original behind a marker expires on the CCR store's clock; a memo hit
    # would keep forwarding a marker that no longer resolves.
    def ccr(messages, frozen):
        out = [
            {**m, "content": "[3 lines. Retrieve original: hash=abc]"}
            if i >= frozen and m["role"] == "tool"
            else m
            for i, m in enumerate(messages)
        ]
        return out, None

    memo = ReplayMemo(1 << 20)
    replay_compress(_conversation(3, marked_turn=0), ccr, memo=memo)
    assert memo.size_bytes == 0


def test_gemini_function_call_turn_ends_the_turn_before_it():
    from headroom.proxy.handlers.gemini import GeminiHandlerMixin

    contents = [
        {"role": "user", "parts": [{"text": "a"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {}}}]},
        {"role": "user", "parts": [{"text": "b"}]},
    ]
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
    ]
    breaks = GeminiHandlerMixin._model_turn_breaks(messages, contents)
    assert breaks == {2}
    assert tail_spans(messages, breaks) == [(0, 2), (2, 3)]


def test_memo_never_serves_one_tenant_another_tenants_result():
    def tagged(label):
        def run(messages, frozen):
            out = [
                {**m, "content": [{"type": "text", "text": label}]}
                if i >= frozen and m["role"] == "tool"
                else m
                for i, m in enumerate(messages)
            ]
            return out, None

        return run

    a = memo_tenant("global", {"authorization": "Bearer key-a"})
    b = memo_tenant("global", {"authorization": "Bearer key-b"})
    assert len({a, b, memo_tenant("tenant-b", {"authorization": "Bearer key-a"})}) == 3
    assert a == memo_tenant("global", {"authorization": "Bearer key-a"})
    assert "key-a" not in a

    memo = ReplayMemo(max_bytes=1 << 20)
    messages = _conversation(4, marked_turn=3)
    replay_compress(messages, tagged("A"), memo=memo, memo_scope=a)
    final_b, _ = replay_compress(messages, tagged("B"), memo=memo, memo_scope=b)
    texts = [
        blk["text"] for m in final_b if m["role"] == "tool" for blk in m["content"] if "text" in blk
    ]
    assert texts and set(texts) == {"B"}


def test_responses_keeps_each_turns_newest_user_message_intact():
    from headroom.proxy.handlers.openai import OpenAIHandlerMixin, _responses_live_user_items

    items = [
        {"type": "message", "role": "user", "content": "first ask"},
        {"type": "function_call", "call_id": "c1", "name": "Read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "x"},
        {"type": "message", "role": "user", "content": "second ask"},
        {"type": "message", "role": "assistant", "content": "done"},
        {"type": "function_call_output", "call_id": "c2", "output": "y"},
    ]
    output_types = OpenAIHandlerMixin.OPENAI_RESPONSES_OUTPUT_TYPES
    assert _responses_live_user_items(items, output_types, per_turn=False) == {3}
    # Each was the newest user message when its turn went out.
    assert _responses_live_user_items(items, output_types, per_turn=True) == {0, 3}


# ---------------------------------------------------------------------------
# Through the proxy: every turn on a new app (a restarted or different
# replica). Each turn must re-send the previous turn's forwarded messages
# byte-identically. Two real turns of an agent (messages trimmed): the second
# edits a file the first one read, which made a memory-less Headroom rewrite
# the earlier Read and bust the cache.
# ---------------------------------------------------------------------------


@pytest.fixture
def replay_env(monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setenv("HEADROOM_DISABLE_KOMPRESS", "1")


def _turns():
    return json.loads((FIXTURES / "prefix_replay_chat_turns.json").read_text())


def _new_app(**overrides):
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    app = create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            image_optimize=False,
            ccr_inject_tool=False,
            ccr_handle_responses=False,
            ccr_context_tracking=False,
            **overrides,
        )
    )
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 12345))


def _no_session_copies(proxy):
    store = proxy.session_tracker_store
    for tracker in store._trackers.values():
        assert tracker.get_last_original_messages() == []
        assert tracker.get_last_forwarded_messages() == []
    assert not store._lineages
    assert not proxy._compression_caches


def _forward_once(path, body, headers, reply, **overrides):
    """POST ``body`` to a new app and return what it sent upstream."""
    captured = {}
    with _new_app(**overrides) as client:
        proxy = client.app.state.proxy

        async def fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            captured["body"] = body
            return httpx.Response(200, json=reply)

        proxy._retry_request = fake_retry
        resp = client.post(path, headers=headers, json=body)
        assert resp.status_code == 200, resp.text
        _no_session_copies(proxy)
    return captured["body"]


def _anthropic(messages):
    system = messages[0]["content"]
    out = []
    for m in messages[1:]:
        if m["role"] == "assistant":
            calls = [
                {
                    "type": "tool_use",
                    "id": c["id"],
                    "name": c["function"]["name"],
                    "input": json.loads(c["function"]["arguments"]),
                }
                for c in m.get("tool_calls") or []
            ]
            out.append({"role": "assistant", "content": [{"type": "text", "text": m["content"]}]})
            out[-1]["content"] += calls
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"]}
            block["content"] = m["content"]
            out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})
    # The client marks its newest message, and moves the marker every turn.
    out[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return system, out


_ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-6",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {
        "input_tokens": 10,
        "output_tokens": 3,
        "cache_read_input_tokens": 5000,
        "cache_creation_input_tokens": 100,
    },
}

_CHAT_REPLY = {
    "id": "c1",
    "object": "chat.completion",
    "model": "gpt-4o",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
}


def test_anthropic_messages_resend_previous_turn_bytes(replay_env):
    sent = []
    for name in ("turn_a", "turn_b"):
        system, messages = _anthropic(_turns()[name])
        body = {"model": "claude-sonnet-4-6", "max_tokens": 64, "system": system}
        body["messages"] = messages
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        sent.append(_forward_once("/v1/messages", body, headers, _ANTHROPIC_REPLY)["messages"])
    first, second = sent
    assert _unmarked(first) != _unmarked(_anthropic(_turns()["turn_a"])[1])  # compressed
    assert _unmarked(second[: len(first)]) == _unmarked(first)


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_openai_chat_resends_previous_turn_bytes(replay_env, mode):
    # Cache mode (the CLI default) restores frozen-prefix messages to the
    # client's originals; replay must not let it undo an earlier turn's bytes.
    sent = []
    for name in ("turn_a", "turn_b"):
        body = {"model": "gpt-4o", "messages": copy.deepcopy(_turns()[name])}
        headers = {"authorization": "Bearer test-key"}
        out = _forward_once("/v1/chat/completions", body, headers, _CHAT_REPLY, mode=mode)
        sent.append(out["messages"])
    first, second = sent
    assert first != _turns()["turn_a"]
    assert second[: len(first)] == first


def test_compress_endpoint_resends_previous_turn_bytes(replay_env):
    def compress(messages):
        with _new_app() as client:
            resp = client.post(
                "/v1/compress",
                json={"model": "gpt-4o", "messages": messages, "config": {"session_id": "s1"}},
            )
            assert resp.status_code == 200, resp.text
            _no_session_copies(client.app.state.proxy)
            usage = client.post(
                "/v1/usage",
                json={"session_id": "s1", "usage": {"cache_read_input_tokens": 10}},
            )
            assert usage.status_code == 200, usage.text
            assert usage.json()["reason"] == "prefix_replay"
            return resp.json()["messages"]

    first = compress(_turns()["turn_a"])
    assert first != _turns()["turn_a"]
    assert compress(_turns()["turn_b"])[: len(first)] == first


def _gemini(messages):
    contents = []
    for m in messages[1:]:
        role = "model" if m["role"] == "assistant" else "user"
        # Tool output rides in user text here, long enough to compress.
        text = m["content"] if role == "model" else m["content"] * 4
        contents.append({"role": role, "parts": [{"text": text}]})
    return {
        "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
        "contents": contents,
    }


def test_gemini_generate_content_resends_previous_turn_bytes(replay_env):
    reply = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3},
    }
    path = "/v1beta/models/gemini-2.5-pro:generateContent"
    sent = []
    for name in ("turn_a", "turn_b"):
        body = _gemini(_turns()[name])
        out = _forward_once(path, body, {"x-goog-api-key": "k"}, reply, compress_user_messages=True)
        sent.append(out["contents"])
    first, second = sent
    assert first != _gemini(_turns()["turn_a"])["contents"]
    assert second[: len(first)] == first


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "lots"])
def test_a_memo_size_that_is_not_a_finite_number_falls_back_to_the_default(monkeypatch, raw):
    from headroom.cache.prefix_replay import DEFAULT_REPLAY_MEMO_MB, _memo_budget_bytes

    monkeypatch.setenv("HEADROOM_REPLAY_MEMO_MB", raw)
    assert _memo_budget_bytes() == DEFAULT_REPLAY_MEMO_MB * 1024 * 1024


def test_replay_never_uses_kompress_whose_readiness_differs_per_replica(monkeypatch):
    # A warming replica sends prose raw, a ready one would compress it: under
    # replay the same text must come out the same on both.
    from types import SimpleNamespace

    from headroom.transforms.content_router import ContentRouter

    class Ready:
        def is_ready(self):
            return True

        def compress(self, text, **kwargs):
            return SimpleNamespace(compressed="short", compressed_tokens=1)

    router = ContentRouter()
    router._get_kompress = lambda: Ready()
    prose = "The deploy finished and every worker restarted cleanly. " * 40
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "track")
    assert router._try_ml_compressor(prose, "")[0] == "short"
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    assert router._try_ml_compressor(prose, "")[0] == prose


def test_native_protect_recent_is_the_window_each_turn_had_when_it_was_latest():
    from headroom.proxy.gateway_native import VIEW_MARKER, view_recent, view_recent_at

    # Three native messages spanning 2, 1 and 2 view messages.
    body = {VIEW_MARKER: {"starts": [0, 2, 3, 5]}}
    assert view_recent_at(body, 1, 5) == view_recent(body, 1) == 2
    assert view_recent_at(body, 1, 3) == 1  # the turn that ended with native message 2
    assert view_recent_at(body, 2, 3) == 3
    assert view_recent_at({}, 2, 3) == 2  # not a native body: already view messages
