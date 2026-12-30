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
from headroom.ccr import CCR_TOOL_NAME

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


@pytest.mark.parametrize("folded", ["one block", "string"])
def test_client_marker_survives_when_compression_folds_tool_result_sub_blocks(folded):
    # A tool_result with two text sub-blocks, the second marked: compression
    # folds them into one, and the breakpoint must stay on what is left.
    def fold(messages, frozen):
        out = []
        for i, m in enumerate(messages):
            if i >= frozen and isinstance(m["content"], list):
                inner = [{"type": "text", "text": "folded"}] if folded == "one block" else "folded"
                m = {**m, "content": [{**m["content"][0], "content": inner}]}
            out.append(m)
        return out, None

    marker = {"type": "ephemeral"}
    result = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    {"type": "text", "text": "first half"},
                    {"type": "text", "text": "second half", "cache_control": marker},
                ],
            }
        ],
    }
    final, _ = replay_compress([{"role": "user", "content": "go"}, result], fold, memo=None)
    block = final[1]["content"][0]
    if folded == "one block":
        assert block["content"] == [{"type": "text", "text": "folded", "cache_control": marker}]
    else:
        assert block["content"] == "folded"
        assert block["cache_control"] == marker


def test_folding_sub_blocks_keeps_the_longest_ttl():
    # A one-hour sub-block and a five-minute one fold into one: the folded
    # block keeps the hour, not whichever marker was restored last.
    def fold(messages, frozen):
        out = []
        for i, m in enumerate(messages):
            if i >= frozen and isinstance(m["content"], list):
                inner = [{"type": "text", "text": "folded"}]
                m = {**m, "content": [{**m["content"][0], "content": inner}]}
            out.append(m)
        return out, None

    hour = {"type": "ephemeral", "ttl": "1h"}
    result = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    {"type": "text", "text": "first half", "cache_control": hour},
                    {"type": "text", "text": "second half", "cache_control": {"type": "ephemeral"}},
                ],
            }
        ],
    }
    final, _ = replay_compress([{"role": "user", "content": "go"}, result], fold, memo=None)
    assert final[1]["content"][0]["content"][0]["cache_control"] == hour


@pytest.mark.parametrize(
    "shortened",
    ["[3 lines. Retrieve original: hash=abc]", f"[3 lines. Read full output: /ccr/{'a' * 64}.txt]"],
)
def test_memo_never_holds_a_retrieval_marker(shortened):
    # The original behind a marker expires on the CCR store's clock, and a
    # file behind a hint can be swept; a memo hit would keep forwarding a
    # reference that no longer resolves.
    def ccr(messages, frozen):
        out = [
            {**m, "content": shortened} if i >= frozen and m["role"] == "tool" else m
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


# Only a request that offers the retrieval tool gets cuts with a retrieval
# hash; without it the proxy sends the tool output verbatim (#5345).
_RETRIEVE_TOOL = {
    "name": CCR_TOOL_NAME,
    "description": "Retrieve compressed content by hash.",
    "parameters": {"type": "object", "properties": {"hash": {"type": "string"}}},
}


def _sre_log(tag):
    lines = [
        f"2026-12-17 10:{i // 60 % 60:02d}:{i % 60:02d} INFO {tag}-worker-{i % 7} "
        f"processed batch {i} in {i % 13}ms"
        for i in range(3000)
    ]
    return "\n".join([*lines, f"2026-12-17 11:00:00 ERROR {tag} batch 3000 failed"])


@pytest.mark.parametrize("mode", ["token", "cache"])
def test_openai_chat_ccr_instructions_keep_the_system_message_stable(replay_env, mode):
    # CCR system instructions list the request's retrieval hashes, so a new
    # hash on turn b would rewrite the system message turn a sent upstream.
    log = _sre_log

    def call(call_id):
        function = {"name": "logs", "arguments": "{}"}
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": call_id, "type": "function", "function": function}],
        }

    turn_a = [
        {"role": "system", "content": "You are an SRE assistant."},
        {"role": "user", "content": "Check the alpha logs."},
        call("c1"),
        {"role": "tool", "tool_call_id": "c1", "content": log("alpha")},
        {"role": "user", "content": "What failed?"},
    ]
    turn_b = [
        *turn_a,
        {"role": "assistant", "content": "Batch 3000 failed."},
        {"role": "user", "content": "Now the beta logs."},
        call("c2"),
        {"role": "tool", "tool_call_id": "c2", "content": log("beta")},
        {"role": "user", "content": "What failed?"},
    ]
    sent = []
    for messages in (turn_a, turn_b):
        body = {
            "model": "gpt-4o",
            "messages": copy.deepcopy(messages),
            "tools": [{"type": "function", "function": _RETRIEVE_TOOL}],
        }
        headers = {"authorization": "Bearer test-key"}
        out = _forward_once(
            "/v1/chat/completions",
            body,
            headers,
            _CHAT_REPLY,
            mode=mode,
            ccr_inject_system_instructions=True,
        )
        sent.append(out["messages"])
    first, second = sent
    assert "Retrieve more: hash=" in first[3]["content"]  # turn a carries a retrieval hash
    assert second[: len(first)] == first


def test_anthropic_ccr_instructions_keep_the_system_prompt_stable(replay_env):
    # Each turn reaches a fresh app, so no frozen prefix is known: the CCR
    # instructions would list one owned hash on turn a and two on turn b,
    # rewriting the system prompt turn a sent upstream.
    def call(call_id):
        return {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": call_id, "name": "logs", "input": {}}],
        }

    def result(call_id, tag):
        block = {"type": "tool_result", "tool_use_id": call_id, "content": _sre_log(tag)}
        return {"role": "user", "content": [block]}

    def ask(text):
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    turn_a = [ask("Check the alpha logs."), call("c1"), result("c1", "alpha"), ask("What failed?")]
    turn_b = [
        *turn_a,
        {"role": "assistant", "content": [{"type": "text", "text": "Batch 3000 failed."}]},
        ask("Now the beta logs."),
        call("c2"),
        result("c2", "beta"),
        ask("What failed?"),
    ]
    sent = []
    for messages in (turn_a, turn_b):
        body = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "system": "You are an SRE assistant.",
            "messages": copy.deepcopy(messages),
            "tools": [
                {
                    "name": _RETRIEVE_TOOL["name"],
                    "description": _RETRIEVE_TOOL["description"],
                    "input_schema": _RETRIEVE_TOOL["parameters"],
                }
            ],
        }
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        sent.append(
            _forward_once(
                "/v1/messages",
                body,
                headers,
                _ANTHROPIC_REPLY,
                ccr_inject_system_instructions=True,
            )
        )
    first, second = sent
    assert "hash=" in json.dumps(first["messages"][2])  # turn a carries a retrieval hash
    assert second["system"] == first["system"]
    assert _unmarked(second["messages"][: len(first["messages"])]) == _unmarked(first["messages"])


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
        body["tools"] = [{"functionDeclarations": [_RETRIEVE_TOOL]}]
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


def test_native_protect_recent_survives_native_messages_with_no_view_content():
    # Image-only Gemini messages add native messages but no view messages, so
    # several native boundaries share one view offset. The earlier turn must
    # keep the window it had, not the one of a later image-only message.
    from headroom.proxy.gateway_native import attach_view, view_recent, view_recent_at

    def gemini(*contents):
        body = {"gateway": {}, "contents": [{"role": r, "parts": p} for r, p in contents]}
        assert attach_view(body)
        return body

    image = [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]
    ask = ("user", [{"text": "Summarise the attached build log please."}])
    earlier = gemini(ask)
    later = gemini(
        ask,
        ("model", image),
        ("user", image),
        ("model", [{"text": "Here is the summary."}]),
        ("user", [{"text": "Now list the failing tests."}]),
    )
    assert view_recent(earlier, 1) == 1
    assert view_recent_at(later, 1, 1) == view_recent(earlier, 1)
    assert view_recent_at(later, 1, 3) == view_recent(later, 1) == 1


def _replay_windows(body, native_recent):
    """The protect_recent window each replayed call of a gateway turn gets."""
    from types import SimpleNamespace

    from headroom.cache.prefix_replay import replay_apply
    from headroom.proxy.gateway_native import view_breaks, view_recent_at

    windows = []

    def apply(msgs, frozen):
        windows.append((len(msgs), view_recent_at(body, native_recent, len(msgs))))
        return SimpleNamespace(messages=msgs)

    replay_apply(
        apply,
        body["messages"],
        tenant="t",
        pipeline="p",
        model="m",
        kwargs={},
        use_memo=False,
        breaks=view_breaks(body),
    )
    return windows


def _gemini_turn(*contents):
    from headroom.proxy.gateway_native import attach_view

    body = {"gateway": {}, "contents": [{"role": r, "parts": p} for r, p in contents]}
    assert attach_view(body)
    return body


_IMAGE = [{"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}]


def test_native_replay_keeps_the_window_of_a_turn_ended_by_an_image_only_model_reply():
    # Turn 1 forwarded [user text] with protect_recent=1: a window of 1. Turn 2
    # appends an image-only model reply and another user text. The image-only
    # reply has no view message, but it still ended turn 1, so replay must cut
    # there and give turn 1 its own window of 1.
    from headroom.proxy.gateway_native import view_recent

    first = ("user", [{"text": "Summarise the attached build log please."}])
    earlier = _gemini_turn(first)
    later = _gemini_turn(first, ("model", _IMAGE), ("user", [{"text": "Now the tests."}]))
    assert _replay_windows(earlier, 1) == [(1, view_recent(earlier, 1))] == [(1, 1)]
    assert _replay_windows(later, 1) == [(1, 1), (2, view_recent(later, 1))] == [(1, 1), (2, 1)]


def test_native_replay_keeps_the_window_of_a_turn_followed_only_by_image_only_messages():
    # The image-only model reply and user follow-up add no view messages, so
    # the earlier user text ends the view. It still belongs to the turn the
    # model reply ended, which was forwarded with a window of 1.
    first = ("user", [{"text": "Summarise the attached build log please."}])
    earlier = _gemini_turn(first)
    later = _gemini_turn(first, ("model", _IMAGE), ("user", _IMAGE))
    assert later["_headroom_native_view"]["starts"] == [0, 1, 1, 1]
    assert _replay_windows(earlier, 1) == _replay_windows(later, 1) == [(1, 1)]


def test_native_replay_window_of_a_request_ending_in_image_only_user_content_is_zero():
    # The last native message has no view content, so the request's own
    # protect_recent=1 window holds no view messages.
    from headroom.proxy.gateway_native import view_recent, view_recent_at

    body = _gemini_turn(
        ("user", [{"text": "Summarise the attached build log please."}]),
        ("model", [{"text": "Here is the summary."}]),
        ("user", _IMAGE),
    )
    assert view_recent(body, 1) == 0
    assert view_recent_at(body, 1, len(body["messages"])) == 0
    assert _replay_windows(body, 1) == [(1, 1), (2, 0)]


def test_replay_routes_forced_kompress_the_same_on_ready_and_cold_replicas(monkeypatch):
    # force_kompress (agent-90) picks the Kompress strategy only on a replica
    # whose model is loaded; a cold one runs the structural compressors. Under
    # replay Kompress never runs, so both must take the structural route.
    import json as _json
    from types import SimpleNamespace

    from headroom.transforms.content_router import ContentRouter

    class Model:
        def __init__(self, ready):
            self.ready = ready

        def is_ready(self):
            return self.ready

        def ensure_background_load(self):
            pass

        def compress(self, text, **kwargs):
            return SimpleNamespace(compressed="short", compressed_tokens=1)

    rows = [{"id": i, "status": "ok", "worker": f"w{i % 5}", "ms": 12} for i in range(300)]
    content = _json.dumps(rows, indent=2)
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    outputs = []
    for ready in (True, False):
        router = ContentRouter()
        router._get_kompress = lambda ready=ready: Model(ready)
        router._runtime_force_kompress = True
        outputs.append(router.compress(content).compressed)
    assert outputs[0] == outputs[1]
    assert outputs[0] != content


def _ccr_hashes(messages):
    import re

    return set(re.findall(r"(?:hash=|<<ccr:)([0-9a-f]{12,64})", json.dumps(messages)))


def test_replay_keeps_every_tails_ccr_entry_pinned_for_the_whole_request():
    # Two tool tails split by an assistant, a 10-byte store, two 7-byte
    # entries: each tail's write must not evict the earlier tail's marker.
    from headroom.cache import compression_store as cs
    from headroom.exceptions import StorageError

    store = cs.CompressionStore(max_entries=1000, max_bytes=10)

    def ccr(messages, frozen):
        out = []
        with cs.pin_request_entries():  # as TransformPipeline.apply does
            for i, m in enumerate(messages):
                if i >= frozen and m["role"] == "tool":
                    try:
                        m = {**m, "content": f"[cut hash={store.store(m['content'], 'c')}]"}
                    except StorageError:
                        pass  # kept verbatim
                out.append(m)
        return out, None

    messages = [
        {"role": "user", "content": "go"},
        {"role": "tool", "content": "aaaaaa"},
        {"role": "assistant", "content": "next"},
        {"role": "tool", "content": "bbbbbb"},
    ]
    final, _ = replay_compress(messages, ccr)
    hashes = _ccr_hashes(final)

    assert len(hashes) == 1 and all(store.exists(h) for h in hashes)
    assert final[3]["content"] == "bbbbbb"  # refused, so sent as received


def _log_conversation(turns):
    messages = [{"role": "user", "content": "Show the access logs."}]
    for n in range(turns):
        lines = [f"GET /api/{n}/items/{i} 200 {10 + i % 50}ms" for i in range(300)]
        call = {
            "id": f"call_{n}",
            "type": "function",
            "function": {"name": "log", "arguments": "{}"},
        }
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": f"call_{n}", "content": json.dumps(lines)})
    return messages


def test_replay_markers_resolve_under_a_small_ccr_budget_and_replay_after_a_refusal():
    # The real pipeline, several replayed tails, a store with room for one
    # cut: every forwarded marker resolves, and a tail kept verbatim because
    # its write was refused is re-sent verbatim next turn.
    from headroom.cache import compression_store as cs
    from headroom.cache.prefix_replay import replay_apply
    from headroom.transforms.pipeline import TransformPipeline

    pipeline = TransformPipeline()

    def forward(messages, store):
        kwargs = {"model_limit": 128_000}
        with cs.request_compression_store(store):
            return replay_apply(
                lambda msgs, frozen: pipeline.apply(
                    msgs, "gpt-4o", frozen_message_count=frozen, **kwargs
                ),
                messages,
                tenant="t",
                pipeline="openai",
                model="gpt-4o",
                kwargs=kwargs,
                use_memo=False,
            ).messages

    first = _log_conversation(3) + [{"role": "user", "content": "Summarize."}]
    roomy = cs.CompressionStore(max_entries=1000)
    sizes = [cs.entry_bytes(roomy._backend.get(h)) for h in _ccr_hashes(forward(first, roomy))]
    assert len(sizes) >= 2, "each tool tail should be cut behind a marker"

    store = cs.CompressionStore(max_entries=1000, max_bytes=max(sizes) * 3 // 2)
    sent = forward(first, store)
    hashes = _ccr_hashes(sent)
    assert hashes and all(store.retrieve(h) is not None for h in hashes)
    assert len(hashes) < len(sizes)  # some write was refused and its output kept

    grown = first + [
        {"role": "assistant", "content": "Here is the summary."},
        {"role": "user", "content": "And the errors?"},
    ]
    resent = forward(grown, store)
    assert resent[: len(sent)] == sent
    assert all(store.retrieve(h) is not None for h in _ccr_hashes(resent))


def _two_result_tail_conversation():
    def call(n):
        return {
            "id": f"call_{n}",
            "type": "function",
            "function": {"name": "log", "arguments": "{}"},
        }

    def logs(n):
        return json.dumps([f"GET /api/{n}/items/{i} 200 {10 + i % 50}ms" for i in range(300)])

    return [
        {"role": "user", "content": "Show the access logs."},
        {"role": "assistant", "content": None, "tool_calls": [call(0)]},
        {"role": "tool", "tool_call_id": "call_0", "content": logs(0)},
        {"role": "assistant", "content": None, "tool_calls": [call(1), call(2)]},
        {"role": "tool", "tool_call_id": "call_1", "content": logs(1)},
        {"role": "tool", "tool_call_id": "call_2", "content": logs(2)},
        {"role": "user", "content": "Summarize."},
    ]


@pytest.mark.parametrize("start", ["call_1_first", "call_2_first", "call_2_cached"])
def test_two_results_competing_for_the_last_ccr_room_are_admitted_in_message_order(
    monkeypatch, start
):
    # An earlier tail pins one entry and the later tail has two results with
    # room for only one more. Which one is cut must not depend on which
    # router worker stores first, or on the router cache already holding the
    # later one: every replica forwards the same bytes.
    import threading

    from headroom.cache import compression_store as cs
    from headroom.cache.prefix_replay import replay_apply
    from headroom.transforms.content_router import ContentRouter
    from headroom.transforms.pipeline import TransformPipeline

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "4")
    messages = _two_result_tail_conversation()

    def forward(msgs, store, pipeline):
        kwargs = {"model_limit": 128_000}
        with cs.request_compression_store(store):
            return replay_apply(
                lambda m, frozen: pipeline.apply(
                    m, "gpt-4o", frozen_message_count=frozen, **kwargs
                ),
                msgs,
                tenant="t",
                pipeline="openai",
                model="gpt-4o",
                kwargs=kwargs,
                use_memo=False,
            ).messages

    roomy = cs.CompressionStore(max_entries=1000)
    cut = forward(messages, roomy, TransformPipeline())
    assert len(_ccr_hashes(cut)) == 3, "each tool result should be cut behind a marker"
    sizes = {h: cs.entry_bytes(roomy._backend.get(h)) for h in _ccr_hashes(cut)}
    budget = sum(sizes.values()) - min(sizes.values()) // 2  # room for two of the three

    def run(order):
        store = cs.CompressionStore(max_entries=1000, max_bytes=budget)
        pipeline = TransformPipeline()
        if order == "call_2_cached":
            # A request whose live tail is only the second result warms the
            # router cache and the store with its entry.
            forward(messages[:4] + [messages[5], messages[6]], store, pipeline)
        late = "/api/1/" if order == "call_2_first" else "/api/2/"
        original = ContentRouter._timed_compress
        gate = threading.Event()

        def timed(self, content, *args, **kw):
            if late in content:
                gate.wait(0.5)  # finish after the other worker
            try:
                return original(self, content, *args, **kw)
            finally:
                if late not in content:
                    gate.set()

        monkeypatch.setattr(ContentRouter, "_timed_compress", timed)
        try:
            sent = forward(messages, store, pipeline)
        finally:
            monkeypatch.setattr(ContentRouter, "_timed_compress", original)
        assert all(store.retrieve(h) is not None for h in _ccr_hashes(sent))
        return sent

    reference = run("call_1_first")
    assert len(_ccr_hashes(reference)) == 2  # one of the two later writes was refused
    assert _ccr_hashes([reference[4]])  # the first in message order got the room
    assert run(start) == reference


def test_replay_compresses_a_tails_results_concurrently(monkeypatch):
    # Ordered CCR admission must not cost the parallel pass: the two later
    # results of one tail compress at the same time, and every marker resolves.
    import threading
    import time

    from headroom.cache import compression_store as cs
    from headroom.cache.prefix_replay import replay_apply
    from headroom.transforms.content_router import ContentRouter
    from headroom.transforms.pipeline import TransformPipeline

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setenv("HEADROOM_COMPRESS_WORKERS", "4")
    original = ContentRouter._timed_compress
    lock = threading.Lock()
    running = [0, 0]  # now, most at once

    def slow(self, *args, **kw):
        with lock:
            running[0] += 1
            running[1] = max(running)
        try:
            time.sleep(0.3)
            return original(self, *args, **kw)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(ContentRouter, "_timed_compress", slow)
    store = cs.CompressionStore(max_entries=1000)
    kwargs = {"model_limit": 128_000}
    pipeline = TransformPipeline()
    with cs.request_compression_store(store):
        sent = replay_apply(
            lambda m, frozen: pipeline.apply(m, "gpt-4o", frozen_message_count=frozen, **kwargs),
            _two_result_tail_conversation(),
            tenant="t",
            pipeline="openai",
            model="gpt-4o",
            kwargs=kwargs,
            use_memo=False,
        ).messages

    assert running[1] >= 2, "a tail's results should compress concurrently"
    assert len(_ccr_hashes(sent)) == 3
    assert all(store.retrieve(h) is not None for h in _ccr_hashes(sent))
