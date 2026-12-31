"""``headroom_retrieve`` on streamed OpenAI chat, Responses and Gemini turns.

The proxy offers ``headroom_retrieve`` whenever content carries a marker. On a
streamed turn the model's call to it must not reach the client, which never
declared the tool: the stream withholds it, the proxy answers it from the
compression store, and a continuation round streams into the same answer.
"""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.ccr.unredeemable import (  # noqa: E402
    restore_unredeemable_markers,
    retrieval_tool_offered,
)
from headroom.proxy.helpers import _reset_session_ccr_tracker_for_test  # noqa: E402
from headroom.proxy.retrieval_stream import (  # noqa: E402
    NOT_RUN_OUTPUT,
    body_carries_ccr_marker,
)
from headroom.proxy.server import HeadroomProxy, ProxyConfig, create_app  # noqa: E402

# A tool output the proxy compressed on an earlier turn: the bytes the client
# sent then, which a retrieval must hand back exactly.
ORIGINAL = 'line 1 of the build log\nline 2: error E0425 "café" \\u00e9\n'


@pytest.fixture
def marker():
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import get_compression_store, reset_compression_store

    reset_compression_store()
    _reset_session_ccr_tracker_for_test()
    store = get_compression_store(backend=InMemoryBackend())
    hash_key = store.store(ORIGINAL, "<<ccr:x>>", original_tokens=100, compressed_tokens=5)
    try:
        yield hash_key
    finally:
        reset_compression_store()
        _reset_session_ccr_tracker_for_test()


def _sse_response(raw: bytes) -> MagicMock:
    response = MagicMock()
    response.headers = httpx.Headers({"content-type": "text/event-stream"})
    response.status_code = 200

    async def aiter_bytes(raw: bytes = raw):
        # Split mid-frame so the filter has to reassemble events.
        yield raw[:37]
        for start in range(37, len(raw), 8192):
            yield raw[start : start + 8192]

    response.aiter_bytes = aiter_bytes
    response.aread = AsyncMock(return_value=b"")
    response.aclose = AsyncMock()
    return response


def _data(payload: Any) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode()


def _event(payload: dict[str, Any]) -> bytes:
    return f"event: {payload['type']}\ndata: {json.dumps(payload)}\n\n".encode()


# --- OpenAI chat ------------------------------------------------------------


def _chat_chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _chat_round(
    text: str, calls: list[tuple[str, str, dict[str, Any]]], usage: dict[str, int]
) -> bytes:
    frames = [
        _data(_chat_chunk({"role": "assistant", "content": ""})),
        _data(_chat_chunk({"content": text})),
    ]
    for index, (call_id, name, args) in enumerate(calls):
        arguments = json.dumps(args)
        head = {"index": index, "id": call_id, "type": "function"}
        frames.append(
            _data(
                _chat_chunk({"tool_calls": [{**head, "function": {"name": name, "arguments": ""}}]})
            )
        )
        for piece in (arguments[:5], arguments[5:]):
            frames.append(
                _data(
                    _chat_chunk(
                        {"tool_calls": [{"index": index, "function": {"arguments": piece}}]}
                    )
                )
            )
    frames.append(_data(_chat_chunk({}, "tool_calls" if calls else "stop")))
    frames.append(_data({**_chat_chunk({}), "choices": [], "usage": usage}))
    frames.append(b"data: [DONE]\n\n")
    return b"".join(frames)


def _chat_body(marker: str) -> dict[str, Any]:
    return {
        "model": "gpt-test",
        "stream": True,
        "tools": [
            {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}
        ],
        "messages": [
            {"role": "user", "content": "build it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": f"build log <<ccr:{marker}>>"},
            {"role": "user", "content": "what was the error?"},
        ],
    }


# --- OpenAI Responses -------------------------------------------------------


def _responses_round(
    text: str, calls: list[tuple[str, str, dict[str, Any]]], usage: dict[str, int]
) -> bytes:
    response = {"id": "resp_1", "object": "response", "status": "in_progress", "output": []}
    frames = [_event({"type": "response.created", "response": response, "sequence_number": 0})]
    message = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }
    items: list[dict[str, Any]] = [message]
    for call_id, name, args in calls:
        items.append(
            {
                "type": "function_call",
                "id": f"fc_{call_id}",
                "call_id": call_id,
                "name": name,
                "arguments": json.dumps(args),
            }
        )
    seq = 1
    for index, item in enumerate(items):
        added = (
            {**item, "arguments": ""}
            if item["type"] == "function_call"
            else {**item, "content": []}
        )
        frames.append(
            _event(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": added,
                    "sequence_number": seq,
                }
            )
        )
        seq += 1
        if item["type"] == "function_call":
            frames.append(
                _event(
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": index,
                        "item_id": item["id"],
                        "delta": item["arguments"],
                        "sequence_number": seq,
                    }
                )
            )
        else:
            frames.append(
                _event(
                    {
                        "type": "response.output_text.delta",
                        "output_index": index,
                        "item_id": item["id"],
                        "content_index": 0,
                        "delta": text,
                        "sequence_number": seq,
                    }
                )
            )
        seq += 1
        frames.append(
            _event(
                {
                    "type": "response.output_item.done",
                    "output_index": index,
                    "item": item,
                    "sequence_number": seq,
                }
            )
        )
        seq += 1
    done = {**response, "status": "completed", "output": items, "usage": usage}
    frames.append(_event({"type": "response.completed", "response": done, "sequence_number": seq}))
    return b"".join(frames)


def _responses_body(marker: str) -> dict[str, Any]:
    return {
        "model": "gpt-test",
        "stream": True,
        "store": False,
        "tools": [{"type": "function", "name": "Bash", "parameters": {"type": "object"}}],
        "input": [
            {"type": "message", "role": "user", "content": "build it"},
            {"type": "function_call", "call_id": "t1", "name": "Bash", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "t1",
                "output": f"build log <<ccr:{marker}>>",
            },
            {"type": "message", "role": "user", "content": "what was the error?"},
        ],
    }


# --- Gemini -------------------------------------------------------------------


def _gemini_round(
    text: str, calls: list[tuple[str, str, dict[str, Any]]], usage: dict[str, int]
) -> bytes:
    frames = [
        _data(
            {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "index": 0}]}
        )
    ]
    parts = [{"functionCall": {"name": name, "args": args}} for _, name, args in calls]
    if parts:
        parts[0]["thoughtSignature"] = "sig-1"
    final = {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
    frames.append(_data({"candidates": [final], "usageMetadata": usage}))
    return b"".join(frames)


def _gemini_body(marker: str) -> dict[str, Any]:
    return {
        "contents": [
            {"role": "user", "parts": [{"text": f"build log <<ccr:{marker}>>"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "what was the error?"}]},
        ],
    }


# --- harness ----------------------------------------------------------------

DIALECTS = {
    "chat": (
        "/v1/chat/completions",
        {"authorization": "Bearer test-key"},
        _chat_body,
        _chat_round,
        {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107},
    ),
    "responses": (
        "/v1/responses",
        {"authorization": "Bearer test-key"},
        _responses_body,
        _responses_round,
        {"input_tokens": 100, "output_tokens": 7, "total_tokens": 107},
    ),
    "gemini": (
        "/v1beta/models/gemini-test:streamGenerateContent?alt=sse",
        {"x-goog-api-key": "test-key"},
        _gemini_body,
        _gemini_round,
        {"promptTokenCount": 100, "candidatesTokenCount": 7, "totalTokenCount": 107},
    ),
}


def _turns(
    dialect: str,
    marker: str,
    rounds_per_turn: list[list[bytes]],
    path: str | None = None,
    **config_overrides: Any,
) -> tuple[list[str], list[list[dict]]]:
    """Play one request per entry; return each client stream and the upstream bodies."""
    default_path, headers, make_body, _, _ = DIALECTS[dialect]
    path = path or default_path
    config = ProxyConfig(
        **{
            "optimize": False,
            "cache_enabled": False,
            "rate_limit_enabled": False,
            "memory_enabled": False,
            **config_overrides,
        }
    )
    streams: list[str] = []
    sent: list[list[dict]] = []
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        for rounds in rounds_per_turn:
            upstream = MagicMock(spec=httpx.AsyncClient)
            upstream.build_request = MagicMock(return_value=MagicMock())
            upstream.send = AsyncMock(side_effect=[_sse_response(r) for r in rounds])
            proxy.http_client = upstream
            reply = client.post(
                path, json=make_body(marker), headers={**headers, "x-headroom-session-id": "s1"}
            )
            assert reply.status_code == 200, reply.text
            streams.append(reply.text)
            sent.append(
                [json.loads(c.kwargs["content"]) for c in upstream.build_request.call_args_list]
            )
    return streams, sent


def _visible_text(dialect: str, stream: str) -> str:
    out = []
    for line in stream.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        payload = json.loads(line[len("data: ") :])
        if dialect == "chat" and payload.get("choices"):
            out.append(payload["choices"][0]["delta"].get("content") or "")
        elif dialect == "responses" and payload.get("type") == "response.output_text.delta":
            out.append(payload["delta"])
        elif dialect == "gemini":
            for cand in payload.get("candidates") or []:
                out.extend(p.get("text", "") for p in cand["content"].get("parts", []))
    return "".join(out)


def _served(dialect: str, body: dict[str, Any]) -> dict[str, Any]:
    """The proxy's answer to the retrieval, as the continuation carried it."""
    if dialect == "chat":
        result = next(m for m in body["messages"] if m.get("tool_call_id") == "call_ccr")
        return json.loads(result["content"])
    if dialect == "responses":
        result = next(
            i
            for i in body["input"]
            if i.get("call_id") == "call_ccr" and i["type"] == "function_call_output"
        )
        return json.loads(result["output"])
    parts = body["contents"][-1]["parts"]
    return parts[0]["functionResponse"]["response"]


@pytest.mark.parametrize("dialect", sorted(DIALECTS))
def test_retrieval_is_served_in_stream_and_never_reaches_the_client(
    marker: str, dialect: str
) -> None:
    _, _, _, make_round, usage = DIALECTS[dialect]
    streams, sent = _turns(
        dialect,
        marker,
        [
            [
                make_round(
                    "Checking. ", [("call_ccr", "headroom_retrieve", {"hash": marker})], usage
                ),
                make_round("Line 2: E0425.", [], usage),
            ]
        ],
    )
    stream, (first, continuation) = streams[0], sent[0]

    assert "headroom_retrieve" in json.dumps(first.get("tools")), (
        "the tool is offered on a streaming turn"
    )
    assert "headroom_retrieve" not in stream
    assert _visible_text(dialect, stream) == "Checking. Line 2: E0425."
    assert _served(dialect, continuation)["original_content"] == ORIGINAL
    assert continuation.get("stream", True) is not False

    if dialect == "chat":
        finishes = [c for c in stream.split("\n\n") if '"finish_reason": "' in c]
        assert len(finishes) == 1 and '"finish_reason": "stop"' in finishes[0]
        assert stream.rstrip().endswith("data: [DONE]") and stream.count("[DONE]") == 1
        assert '"prompt_tokens": 200' in stream and '"completion_tokens": 14' in stream
    elif dialect == "responses":
        assert stream.count("event: response.created") == 1
        assert stream.count("event: response.completed") == 1
        completed = json.loads(stream.split("event: response.completed\ndata: ")[1].split("\n")[0])
        assert completed["response"]["usage"]["input_tokens"] == 200
        assert [i["type"] for i in completed["response"]["output"]] == ["message", "message"]
        indices = [
            json.loads(line[6:])["output_index"]
            for line in stream.splitlines()
            if line.startswith("data: ") and '"output_index"' in line
        ]
        assert sorted(set(indices)) == [0, 1]
    else:
        assert stream.count('"finishReason"') == 1
        assert '"promptTokenCount": 200' in stream
        model_turn = continuation["contents"][-2]
        assert model_turn["parts"][-1]["thoughtSignature"] == "sig-1", (
            "the signed call goes back as sent"
        )


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_continuation_round_over_the_buffer_cap_still_bills_its_usage(
    marker: str, dialect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import headroom.proxy.helpers as helpers

    outcomes: list[Any] = []
    monkeypatch.setattr(
        HeadroomProxy, "_record_request_outcome", AsyncMock(side_effect=outcomes.append)
    )
    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 20_000)
    _, _, _, make_round, usage = DIALECTS[dialect]
    padding = b": keep-alive\n\n" * 5_000
    _turns(
        dialect,
        marker,
        [
            [
                make_round("", [("call_ccr", "headroom_retrieve", {"hash": marker})], usage),
                padding + make_round("Line 2: E0425.", [], usage),
            ]
        ],
    )

    assert [outcome.output_tokens for outcome in outcomes] == [14]


@pytest.mark.parametrize("dialect", sorted(DIALECTS))
def test_tools_are_byte_identical_across_turns(marker: str, dialect: str) -> None:
    _, _, _, make_round, usage = DIALECTS[dialect]
    _, sent = _turns(dialect, marker, [[make_round("a", [], usage)], [make_round("b", [], usage)]])
    first, second = (json.dumps(turn[0]["tools"]) for turn in sent)
    assert "headroom_retrieve" in first
    assert first == second


@pytest.mark.parametrize("dialect", ["chat", "responses", "gemini"])
def test_a_client_call_next_to_a_retrieval_is_answered_not_run(
    marker: str, dialect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: list[tuple[str, int]] = []
    monkeypatch.setattr(
        "headroom.ccr.response_handler.note_server_retrieval",
        lambda found, client_calls: served.append((found, client_calls)),
    )
    _, _, _, make_round, usage = DIALECTS[dialect]
    calls = [
        ("call_bash", "Bash", {"command": "ls"}),
        ("call_ccr", "headroom_retrieve", {"hash": marker}),
    ]
    streams, sent = _turns(
        dialect,
        marker,
        [
            [
                make_round("x", calls, usage),
                make_round("y", [("call_bash2", "Bash", {"command": "make"})], usage),
            ]
        ],
    )
    stream, continuation = streams[0], sent[0][1]

    assert "headroom_retrieve" not in stream
    assert '"ls"' not in stream and "ls\\" not in stream, "the unrun client call stays hidden"
    assert "make" in stream, "the model's later call reaches the client"
    assert NOT_RUN_OUTPUT in json.dumps(continuation)
    assert served == [(marker, 1)], "telemetry counts the retrieval and the call beside it"
    if dialect == "chat":
        call_frames = [
            json.loads(line[6:]) for line in stream.splitlines() if '"tool_calls": [{' in line
        ]
        assert {
            tc["index"] for f in call_frames for tc in f["choices"][0]["delta"]["tool_calls"]
        } == {0}
    if dialect == "gemini":
        replies = continuation["contents"][-1]["parts"]
        assert [r["functionResponse"]["name"] for r in replies] == ["Bash", "headroom_retrieve"]


def test_unanswerable_stream_sends_the_original_and_logs_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    original = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "full output"}]
    sent = [
        original[0],
        {"role": "tool", "content": "out [9 lines compressed. hash=0123456789abcdef01234567]"},
    ]
    with caplog.at_level(logging.INFO, logger="headroom.ccr.unredeemable"):
        restored = restore_unredeemable_markers(
            sent, original, endpoint="/v1/chat/completions", request_id="r1"
        )
    assert restored == original
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1 and "/v1/chat/completions" in lines[0] and "full output" not in lines[0]


def test_chat_reasoning_is_replayed_with_the_retrieval_call(marker: str) -> None:
    """DeepSeek rejects a replayed tool-call turn without its reasoning_content."""
    usage = DIALECTS["chat"][4]
    first = _chat_round("x", [("call_ccr", "headroom_retrieve", {"hash": marker})], usage)
    thinking = _data(_chat_chunk({"reasoning_content": "check the log"}))
    first = first.replace(b"data: ", thinking + b"data: ", 1)
    _, sent = _turns("chat", marker, [[first, _chat_round("y", [], usage)]])
    assistant = sent[0][1]["messages"][-2]
    assert assistant["reasoning_content"] == "check the log"
    assert assistant["tool_calls"][0]["function"]["name"] == "headroom_retrieve"


def test_the_ccr_round_limit_fails_a_turn_left_on_a_retrieval(marker: str) -> None:
    usage = DIALECTS["chat"][4]
    retrieve = _chat_round("", [("call_ccr", "headroom_retrieve", {"hash": marker})], usage)
    streams, sent = _turns("chat", marker, [[retrieve, retrieve]], ccr_max_retrieval_rounds=1)
    stream = streams[0]
    assert len(sent[0]) == 2, "exactly one continuation within the configured limit"
    assert "headroom_retrieve" not in stream
    errors = [json.loads(line[6:])["error"] for line in stream.splitlines() if '"error"' in line]
    assert len(errors) == 1 and "ccr_max_retrieval_rounds=1" in errors[0]["message"]
    assert '"finish_reason": "stop"' not in stream, "an unanswered turn is not a success"
    assert "[DONE]" not in stream


def test_a_zero_round_limit_does_not_offer_retrieval_to_a_chat_stream(marker: str) -> None:
    usage = DIALECTS["chat"][4]
    _, sent = _turns("chat", marker, [[_chat_round("ok", [], usage)]], ccr_max_retrieval_rounds=0)
    (first,) = sent[0]
    assert [t["function"]["name"] for t in first["tools"]] == ["Bash"]


def test_a_responses_apply_patch_next_to_a_retrieval_reaches_the_client(marker: str) -> None:
    # The proxy cannot stand in for an apply_patch_call output, so the round is
    # not continued; the client still gets the patch, not an error.
    usage = DIALECTS["responses"][4]
    raw = _responses_round(
        "x",
        [
            ("call_patch", "patch", {"diff": "d"}),
            ("call_ccr", "headroom_retrieve", {"hash": marker}),
        ],
        usage,
    ).replace(
        b'"type": "function_call", "id": "fc_call_patch"',
        b'"type": "apply_patch_call", "id": "fc_call_patch"',
    )
    streams, sent = _turns("responses", marker, [[raw]])
    assert len(sent[0]) == 1
    assert "apply_patch_call" in streams[0]
    assert "event: error" not in streams[0] and "headroom_retrieve" not in streams[0]


@pytest.mark.parametrize("lookup_signed", [False, True], ids=["unsigned", "signed"])
@pytest.mark.parametrize("model", ["gemini-3-pro-preview", "gemini-2.5-flash"])
def test_an_exhausted_gemini_round_keeps_the_call_signature(
    marker: str, lookup_signed: bool, model: str
) -> None:
    # Hiding a signed retrieval would hand the client an unsigned first call,
    # which Gemini 3 rejects on replay: fail the turn instead. Gemini 2.5
    # replays an unsigned first call, so the client call is delivered.
    usage = DIALECTS["gemini"][4]
    retrieve = ("c1", "headroom_retrieve", {"hash": marker})
    mixed = _gemini_round("", [retrieve, ("c2", "lookup", {"q": "x"})], usage)
    if lookup_signed:
        mixed = mixed.replace(
            b'"args": {"q": "x"}}', b'"args": {"q": "x"}}, "thoughtSignature": "s2"'
        )
    streams, sent = _turns(
        "gemini",
        marker,
        [[_gemini_round("", [retrieve], usage), mixed]],
        path=f"/v1beta/models/{model}:streamGenerateContent?alt=sse",
        ccr_max_retrieval_rounds=1,
    )
    delivered = lookup_signed or model.startswith("gemini-2.5")
    assert len(sent[0]) == 2
    assert ("lookup" in streams[0]) is delivered
    assert ('"error"' in streams[0]) is not delivered


def test_a_responses_custom_call_next_to_a_retrieval_is_answered_not_run(marker: str) -> None:
    from headroom.proxy.retrieval_stream import ResponsesRetrievalFilter

    usage = DIALECTS["responses"][4]
    raw = _responses_round(
        "x",
        [("call_exec", "exec", {"cmd": "ls"}), ("call_ccr", "headroom_retrieve", {"hash": marker})],
        usage,
    ).replace(
        b'"type": "function_call", "id": "fc_call_exec"',
        b'"type": "custom_tool_call", "id": "fc_call_exec"',
    )
    flt = ResponsesRetrievalFilter()
    forwarded = b"".join(flt.feed(raw)) + b"".join(flt.release_held(drop_client_calls=True))
    assert b"call_exec" not in forwarded and b"headroom_retrieve" not in forwarded
    body = flt.continuation_body(
        {"input": [], "store": False},
        {
            "_openai_responses_tool_results": [
                {"type": "function_call_output", "call_id": "call_ccr"}
            ]
        },
    )
    assert body is not None
    assert {
        "type": "custom_tool_call_output",
        "call_id": "call_exec",
        "output": NOT_RUN_OUTPUT,
    } in body["input"]


def test_chat_continuation_chunks_keep_the_first_completion_id(marker: str) -> None:
    usage = DIALECTS["chat"][4]
    first = _chat_round("x", [("call_ccr", "headroom_retrieve", {"hash": marker})], usage)
    second = _chat_round("y", [], usage).replace(b'"chatcmpl-1"', b'"chatcmpl-2"')
    streams, _ = _turns("chat", marker, [[first, second]])
    assert "chatcmpl-2" not in streams[0] and "chatcmpl-1" in streams[0]


@pytest.mark.parametrize("no_candidates", [{}, {"candidates": []}], ids=["absent", "empty"])
def test_gemini_usage_only_frames_carry_the_turn_total(
    marker: str, no_candidates: dict[str, Any]
) -> None:
    from headroom.proxy.retrieval_stream import GeminiRetrievalFilter

    call = {"functionCall": {"name": "headroom_retrieve", "args": {"hash": marker}}}
    first = _data(
        {"candidates": [{"content": {"role": "model", "parts": [call]}, "finishReason": "STOP"}]}
    )
    first += _data(
        {**no_candidates, "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": None}}
    )
    flt = GeminiRetrievalFilter()
    assert flt.feed(first) == []
    assert flt.release_held(drop_client_calls=True) == []
    prior = flt.usage
    final = GeminiRetrievalFilter(continuation=True)
    text = {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
    usage_only = {**no_candidates, "usageMetadata": {"promptTokenCount": 250}}
    assert final.feed(_data({"candidates": [text]}) + _data(usage_only)) == []
    closing = b"".join(final.closing_frames(prior_usage=prior))
    assert b'"promptTokenCount": 350' in closing
    assert b'"promptTokenCount": 250' not in closing


def test_codex_nested_tools_body_is_offered_retrieval(
    marker: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Codex's default model (gpt-6.3-astra) sends no top-level tools: they
    # ride an `additional_tools` input item as `namespace` groups. The model
    # still gets headroom_retrieve, the carrier goes out as sent, and the
    # tools array is byte-stable across turns so the prompt cache holds.
    carrier = {
        "type": "additional_tools",
        "id": "at_1",
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": "functions",
                "tools": [{"type": "custom", "name": "exec"}],
            }
        ],
    }

    def codex_body(hash_key: str) -> dict[str, Any]:
        body = _responses_body(hash_key)
        del body["tools"]
        body["input"] = [
            carrier,
            {"type": "message", "role": "user", "content": "build it"},
            {"type": "custom_tool_call", "call_id": "t1", "name": "exec", "input": "make"},
            {
                "type": "custom_tool_call_output",
                "call_id": "t1",
                "output": f"build log <<ccr:{hash_key}>>",
            },
            {"type": "message", "role": "user", "content": "what was the error?"},
        ]
        return body

    path, headers, _, make_round, usage = DIALECTS["responses"]
    monkeypatch.setitem(DIALECTS, "responses", (path, headers, codex_body, make_round, usage))
    turn = [
        make_round("Checking. ", [("call_ccr", "headroom_retrieve", {"hash": marker})], usage),
        make_round("Line 2: E0425.", [], usage),
    ]
    streams, sent = _turns("responses", marker, [turn, turn])
    first, continuation = sent[0]
    assert [t["name"] for t in first["tools"]] == ["headroom_retrieve"]
    assert first["input"][0] == carrier
    assert "headroom_retrieve" not in streams[0]
    assert _served("responses", continuation)["original_content"] == ORIGINAL
    assert json.dumps(sent[1][0]["tools"]) == json.dumps(first["tools"])


_BIG_LOG = "\n".join(
    [
        f"2026-12-17 10:{i // 60:02d}:{i % 60:02d} INFO worker-{i % 7} batch {i} ok"
        for i in range(400)
    ]
    + ["2026-12-17 11:00:00 ERROR worker-3 batch 400 failed: E0425 unresolved name"]
    + [
        f"2026-12-17 11:{i // 60:02d}:{i % 60:02d} INFO worker-{i % 5} retry {i} ok"
        for i in range(400)
    ]
)


def _big_log_body(_: str) -> dict[str, Any]:
    body = _responses_body("unused")
    body["input"][2]["output"] = _BIG_LOG
    return body


@pytest.mark.parametrize(
    ("mutate", "rounds"),
    [
        (lambda body: {**body, "tool_choice": "none"}, 3),
        (lambda body: {k: v for k, v in body.items() if k != "tools"}, 3),
        (lambda body: body, 0),
        (lambda body: {**body, "previous_response_id": "resp_0"}, 3),
    ],
    ids=["tool_choice_none", "no_tools", "no_rounds", "stored_response"],
)
def test_responses_turn_that_cannot_retrieve_gets_original_items(
    marker: str, monkeypatch: pytest.MonkeyPatch, mutate: Any, rounds: int
) -> None:
    # tool_choice forbids the tool, a non-Codex body declares no tools, no
    # retrieval round is allowed, or the turn names a stored response and
    # cannot be continued: the model cannot redeem a marker, so the client's
    # items go out as sent.
    path, headers, _, make_round, usage = DIALECTS["responses"]
    monkeypatch.setitem(
        DIALECTS,
        "responses",
        (path, headers, lambda h: mutate(_big_log_body(h)), make_round, usage),
    )
    _, sent = _turns(
        "responses",
        marker,
        [[make_round("ok", [], usage)]],
        optimize=True,
        ccr_max_retrieval_rounds=rounds,
    )
    (first,) = sent[0]
    assert not body_carries_ccr_marker(first["input"])
    cannot_serve = rounds == 0 or "previous_response_id" in first
    offered = ["Bash"] if cannot_serve else ["Bash", "headroom_retrieve"]
    assert [t["name"] for t in first.get("tools") or []] in ([], offered)


@pytest.mark.parametrize(
    ("tool_choice", "rounds", "compressed"),
    [
        ("auto", 3, True),
        ("none", 3, False),
        ({"type": "function", "function": {"name": "Bash"}}, 3, False),
        ("auto", 0, False),
    ],
    ids=["offered", "tool_choice_none", "forced_other_function", "no_rounds"],
)
def test_chat_stream_keeps_markers_only_when_the_model_can_retrieve(
    marker: str, monkeypatch: pytest.MonkeyPatch, tool_choice: Any, rounds: int, compressed: bool
) -> None:
    def big_log_body(_: str) -> dict[str, Any]:
        body = _chat_body("unused")
        body["messages"][2]["content"] = _BIG_LOG
        return {**body, "tool_choice": tool_choice}

    path, headers, _, make_round, usage = DIALECTS["chat"]
    monkeypatch.setitem(DIALECTS, "chat", (path, headers, big_log_body, make_round, usage))
    _, sent = _turns(
        "chat",
        marker,
        [[make_round("ok", [], usage)]],
        optimize=True,
        ccr_max_retrieval_rounds=rounds,
    )
    (first,) = sent[0]
    assert body_carries_ccr_marker(first["messages"]) is compressed


@pytest.mark.parametrize(
    ("extra", "rounds", "compressed"),
    [
        ({}, 3, True),
        ({"toolConfig": {"functionCallingConfig": {"mode": "NONE"}}}, 3, False),
        ({"generationConfig": {"candidateCount": 2}}, 3, False),
        ({}, 0, False),
    ],
    ids=["offered", "calling_off", "two_candidates", "no_rounds"],
)
def test_gemini_stream_keeps_markers_only_when_the_model_can_retrieve(
    marker: str,
    monkeypatch: pytest.MonkeyPatch,
    extra: dict[str, Any],
    rounds: int,
    compressed: bool,
) -> None:
    # The proxy adds headroom_retrieve after the markers are checked, so the
    # check has to know whether this stream will get it.
    from types import SimpleNamespace

    from headroom.proxy.server import HeadroomProxy

    contents = [
        {"role": "user", "parts": [{"text": _BIG_LOG}]},
        {"role": "model", "parts": [{"text": "ok"}]},
        {"role": "user", "parts": [{"text": "what was the error?"}]},
    ]
    booked: list[int] = []
    original_stream = HeadroomProxy._stream_response

    async def cut_log(self: Any, request: Any, headers: Any, messages: Any, *a: Any, **k: Any):  # noqa: ANN202
        cut = f"build log <<ccr:{marker}>>"
        sent = [{**m, "content": cut} if m["content"] == _BIG_LOG else m for m in messages]
        count = k["tokenizer"].count_messages
        return SimpleNamespace(
            messages=sent,
            transforms_applied=["router:log"],
            tokens_before=count(messages),
            tokens_after=count(sent),
            waste_signals=None,
        )

    async def record_saved(self: Any, *args: Any, **kwargs: Any) -> Any:
        booked.append(args[8])
        return await original_stream(self, *args, **kwargs)

    monkeypatch.setattr(HeadroomProxy, "_gemini_apply_pipeline", cut_log)
    monkeypatch.setattr(HeadroomProxy, "_stream_response", record_saved)
    path, headers, _, make_round, usage = DIALECTS["gemini"]
    monkeypatch.setitem(
        DIALECTS,
        "gemini",
        (path, headers, lambda _h: {"contents": contents, **extra}, make_round, usage),
    )
    _, sent = _turns(
        "gemini",
        marker,
        [[make_round("ok", [], usage)]],
        optimize=True,
        ccr_max_retrieval_rounds=rounds,
    )
    (first,) = sent[0]
    assert body_carries_ccr_marker(first["contents"]) is compressed
    if compressed:
        assert "headroom_retrieve" in json.dumps(first["tools"])
        assert booked[0] > 0
    else:
        assert first["contents"] == contents
        assert booked == [0]


_FORBID_RETRIEVE = {"type": "function", "name": "Bash"}


@pytest.mark.parametrize(
    ("client_tool", "tool_choice", "config", "markers_stay"),
    [
        ("headroom_retrieve", None, {"ccr_handle_responses": False}, True),
        ("headroom_headroom_retrieve", None, {"ccr_handle_responses": False}, True),
        (None, None, {"ccr_handle_responses": False}, False),
        ("headroom_retrieve", _FORBID_RETRIEVE, {"ccr_handle_responses": False}, False),
        ("headroom_retrieve", _FORBID_RETRIEVE, {"ccr_max_retrieval_rounds": 0}, False),
    ],
    ids=[
        "client-tool-handler-off",
        "opencode-alias-handler-off",
        "bash-only-handler-off",
        "client-tool-forbidden-handler-off",
        "client-tool-forbidden-zero-rounds",
    ],
)
def test_responses_markers_stay_for_a_client_retrieval_tool_without_the_handler(
    marker: str,
    monkeypatch: pytest.MonkeyPatch,
    client_tool: str | None,
    tool_choice: Any,
    config: dict[str, Any],
    markers_stay: bool,
) -> None:
    # With no proxy retrieval, only the client's own allowed retrieval tool
    # (e.g. the OpenCode plugin) redeems markers; otherwise the original
    # items go out, as a marker would be a cut the model cannot undo.
    def body(h: str) -> dict[str, Any]:
        big = _big_log_body(h)
        out = dict(big)
        if client_tool:
            retrieve = {"type": "function", "name": client_tool, "parameters": {}}
            out["tools"] = [*big["tools"], retrieve]
        if tool_choice is not None:
            out["tool_choice"] = tool_choice
        return out

    from headroom.proxy.server import HeadroomProxy

    # A declared retrieval tool with the handler on takes the buffered JSON
    # path, which posts instead of streaming.
    posted: list[dict[str, Any]] = []

    async def buffered(self: Any, method: str, url: str, headers: Any, body: Any, **_kw: Any):  # noqa: ANN202
        posted.append(body)
        return httpx.Response(200, json={"id": "resp_1", "status": "completed", "output": []})

    monkeypatch.setattr(HeadroomProxy, "_retry_request", buffered)
    path, headers, _, make_round, usage = DIALECTS["responses"]
    monkeypatch.setitem(DIALECTS, "responses", (path, headers, body, make_round, usage))
    _, sent = _turns(
        "responses",
        marker,
        [[make_round("ok", [], usage)]],
        optimize=True,
        **config,
    )
    (first,) = sent[0] or posted
    assert body_carries_ccr_marker(first["input"]) is markers_stay


def test_responses_big_log_is_compressed_when_retrieval_is_offered(
    marker: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, headers, _, make_round, usage = DIALECTS["responses"]
    monkeypatch.setitem(DIALECTS, "responses", (path, headers, _big_log_body, make_round, usage))
    _, sent = _turns("responses", marker, [[make_round("ok", [], usage)]], optimize=True)
    (first,) = sent[0]
    assert body_carries_ccr_marker(first["input"]), first["input"][2]["output"][:300]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda body: {k: v for k, v in body.items() if k != "tools"} | {"input": 42},
        lambda body: {**body, "tool_choice": {"type": "allowed_tools", "tools": 5}},
        lambda body: {**body, "tools": [None, *body.get("tools", [])]},
    ],
    ids=["numeric_input", "numeric_allowed_tools", "null_tool_entry"],
)
@pytest.mark.parametrize(
    "config", [{}, {"ccr_handle_responses": False}], ids=["handler-on", "handler-off"]
)
def test_malformed_responses_fields_reach_upstream(
    marker: str, monkeypatch: pytest.MonkeyPatch, mutate: Any, config: dict[str, Any]
) -> None:
    # Field validation is the provider's job: the proxy forwards, never 500s.
    path, headers, make_body, make_round, usage = DIALECTS["responses"]
    monkeypatch.setitem(
        DIALECTS, "responses", (path, headers, lambda h: mutate(make_body(h)), make_round, usage)
    )
    _, sent = _turns("responses", marker, [[make_round("ok", [], usage)]], **config)
    assert len(sent[0]) == 1


@pytest.mark.parametrize(
    ("tool_choice", "allowed"),
    [
        (None, True),
        ("auto", True),
        ("required", True),
        ("none", False),
        ({"type": "function", "name": "Bash"}, False),
        ({"type": "custom", "name": "exec"}, False),
        ({"type": "web_search"}, False),
        ({"type": "function", "name": "headroom_retrieve"}, True),
        (
            {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "function", "name": "Bash"}],
            },
            False,
        ),
        ({"type": "function", "function": {"name": "Bash"}}, False),
        ({"type": "function", "function": {"name": "headroom_retrieve"}}, True),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "headroom_retrieve"}}],
                },
            },
            True,
        ),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "Bash"}}],
                },
            },
            False,
        ),
    ],
)
def test_tool_choice_gates_retrieval(tool_choice: Any, allowed: bool) -> None:
    # A turn whose tool_choice excludes headroom_retrieve gets its original
    # items back instead of markers the model cannot redeem.
    tools = [
        {"type": "function", "name": "Bash"},
        {"type": "function", "name": "headroom_retrieve"},
    ]
    assert retrieval_tool_offered(tools, tool_choice) is allowed


@pytest.mark.parametrize("optimize", [False, True])
@pytest.mark.parametrize(
    ("dialect", "tools"),
    [
        ("chat", 5),
        ("chat", {"a": 1}),
        ("responses", 5),
        ("responses", {"a": 1}),
        ("gemini", 5),
        ("gemini", [None]),
        ("gemini", ["x"]),
        ("gemini", [{"functionDeclarations": None}]),
        ("gemini", [{"functionDeclarations": 5}]),
    ],
)
def test_malformed_tools_reach_upstream_as_sent(
    marker: str, monkeypatch: pytest.MonkeyPatch, dialect: str, tools: Any, optimize: bool
) -> None:
    path, headers, make_body, make_round, usage = DIALECTS[dialect]
    monkeypatch.setitem(
        DIALECTS,
        dialect,
        (path, headers, lambda h: {**make_body(h), "tools": tools}, make_round, usage),
    )
    _, sent = _turns(dialect, marker, [[make_round("ok", [], usage)]], optimize=optimize)
    assert sent[0][0]["tools"] == tools


@pytest.mark.parametrize("dialect", sorted(DIALECTS))
def test_a_bypassed_stream_is_not_given_the_tool(
    marker: str, monkeypatch: pytest.MonkeyPatch, dialect: str
) -> None:
    path, headers, make_body, make_round, usage = DIALECTS[dialect]
    bypass = {**headers, "x-headroom-bypass": "true"}
    monkeypatch.setitem(DIALECTS, dialect, (path, bypass, make_body, make_round, usage))
    _, sent = _turns(dialect, marker, [[make_round("ok", [], usage)]])
    assert sent[0][0].get("tools") == make_body(marker).get("tools")
