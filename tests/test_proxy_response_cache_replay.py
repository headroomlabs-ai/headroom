"""Regression tests for #3019 — a response-cache hit must not hand the client
an unusable HTTP 200.

Three separate defects met to produce the reported failure:

1. The cached entry stores the *producing* upstream's response headers
   verbatim. Replaying ``transfer-encoding: chunked`` onto a fresh
   fixed-length response makes the client parse plain JSON as chunked frames
   (RFC 9112 §6.1: Transfer-Encoding overrides Content-Length), so it reads an
   empty body out of a 200.
2. The Anthropic ``cache.set`` had no ``stream`` gate while ``cache.get`` did,
   and the cache key has no ``stream`` component — so a buffered-CCR turn
   (client asked for ``stream: true``, upstream forced to ``stream: false``)
   could store a response that a later non-streaming caller was served.
3. Nothing logged the hit, and the PERF line rendered no ``cached=`` field, so
   a served-from-cache turn was indistinguishable from a turn that died.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.cache.backends import InMemoryBackend  # noqa: E402
from headroom.cache.compression_store import (  # noqa: E402
    get_compression_store,
    reset_compression_store,
)
from headroom.ccr.tool_injection import create_ccr_tool_definition  # noqa: E402
from headroom.proxy.helpers import sanitize_forwarded_response_headers  # noqa: E402
from headroom.proxy.models import CacheEntry  # noqa: E402
from headroom.proxy.outcome import RequestOutcome, emit_request_outcome  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402


class _CapturingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def messages(self) -> list[str]:
        return [record.getMessage() for record in self.records]


@pytest.fixture
def proxy_log_capture():
    """Capture ``headroom.proxy`` records.

    A direct handler keeps this fixture isolated from unrelated propagation
    mutations elsewhere in the suite.
    """
    target = logging.getLogger("headroom.proxy")
    handler = _CapturingHandler()
    previous_level = target.level
    target.addHandler(handler)
    target.setLevel(logging.INFO)
    try:
        yield handler
    finally:
        target.removeHandler(handler)
        target.setLevel(previous_level)


# --------------------------------------------------------------------------
# 1. The shared header sanitiser
# --------------------------------------------------------------------------


class TestSanitizeForwardedResponseHeaders:
    def test_drops_every_wire_framing_header(self):
        cleaned = sanitize_forwarded_response_headers(
            {
                "content-encoding": "gzip",
                "content-length": "412",
                "transfer-encoding": "chunked",
                "connection": "keep-alive",
                "keep-alive": "timeout=5",
                "server": "cloudflare",
                "request-id": "req_abc",
                "anthropic-ratelimit-requests-remaining": "42",
            }
        )
        assert cleaned == {
            "request-id": "req_abc",
            "anthropic-ratelimit-requests-remaining": "42",
        }

    def test_matches_case_insensitively_but_preserves_surviving_casing(self):
        cleaned = sanitize_forwarded_response_headers(
            {"Transfer-Encoding": "chunked", "Request-Id": "req_abc"}
        )
        assert cleaned == {"Request-Id": "req_abc"}

    def test_drops_headers_named_by_connection_and_hop_by_hop_fields(self):
        """Connection-local headers must not leak past the ``Connection`` header (#4265)."""
        headers = httpx.Headers(
            [
                ("Connection", "X-Upstream-Hop, upgrade"),
                ("Connection", "X-Second-Hop, Keep-Alive"),
                ("X-Upstream-Hop", "1"),
                ("X-Second-Hop", "2"),
                ("Upgrade", "h2c"),
                ("TE", "trailers"),
                ("Trailer", "Digest"),
                ("X-Request-ID", "req_abc"),
            ]
        )
        snapshot = list(headers.multi_items())

        assert sanitize_forwarded_response_headers(headers) == {"x-request-id": "req_abc"}
        assert list(headers.multi_items()) == snapshot

    def test_extra_names_are_dropped_too(self):
        cleaned = sanitize_forwarded_response_headers(
            {"content-type": "text/event-stream", "request-id": "req_abc"},
            "content-type",
        )
        assert cleaned == {"request-id": "req_abc"}

    def test_accepts_httpx_headers(self):
        cleaned = sanitize_forwarded_response_headers(
            httpx.Headers({"transfer-encoding": "chunked", "request-id": "req_abc"})
        )
        assert "transfer-encoding" not in cleaned
        assert cleaned["request-id"] == "req_abc"


# --------------------------------------------------------------------------
# 2. Replaying a poisoned cache entry
# --------------------------------------------------------------------------


def _cache_config() -> ProxyConfig:
    return ProxyConfig(
        optimize=False,
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        image_optimize=False,
    )


_CACHED_BODY = json.dumps(
    {
        "id": "msg_cached",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "served from cache"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
).encode()


def _poisoned_entry() -> CacheEntry:
    """A cache entry carrying the producing upstream's wire framing."""
    return CacheEntry(
        response_body=_CACHED_BODY,
        response_headers={
            "transfer-encoding": "chunked",
            "content-length": "999999",
            "content-encoding": "gzip",
            "connection": "keep-alive",
            "content-type": "text/event-stream",
            "request-id": "req_from_the_producing_turn",
        },
        created_at=datetime.now(),
        ttl_seconds=3600,
    )


def test_cache_hit_replays_a_body_the_client_can_actually_read(proxy_log_capture):
    """The replayed 200 must carry no stale framing and an intact JSON body."""
    with patch("headroom.proxy.server.AnyLLMBackend"):
        app = create_app(_cache_config())
        with TestClient(app) as client:
            proxy = client.app.state.proxy
            proxy.cache.get = AsyncMock(return_value=_poisoned_entry())
            proxy._retry_request = AsyncMock(
                side_effect=AssertionError("a cache hit must not contact the upstream")
            )

            resp = client.post(
                "/v1/messages",
                headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

    assert resp.status_code == 200
    # The body survived intact — this is what an empty 200 looked like.
    assert resp.json()["content"][0]["text"] == "served from cache"

    replayed = {key.lower(): value for key, value in resp.headers.items()}
    # None of the producing turn's framing may ride along.
    assert "transfer-encoding" not in replayed
    assert "content-encoding" not in replayed
    assert "connection" not in replayed
    # content-type is the caller's, not the producing turn's (#2952).
    assert replayed["content-type"] == "application/json"
    # content-length describes THIS body, not the stored one.
    assert replayed["content-length"] == str(len(_CACHED_BODY))
    # Non-framing upstream metadata still passes through.
    assert replayed["request-id"] == "req_from_the_producing_turn"

    # The hit is no longer silent, and the PERF line marks it as cache-served.
    messages = proxy_log_capture.messages()
    assert any("RESPONSE-CACHE-HIT" in message for message in messages)
    assert any(" PERF " in message and "cached=1" in message for message in messages)


# --------------------------------------------------------------------------
# 3. A buffered-CCR turn must not populate the cache
# --------------------------------------------------------------------------


def _ccr_cache_config() -> ProxyConfig:
    return ProxyConfig(
        optimize=False,
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=True,
        ccr_handle_responses=True,
        ccr_context_tracking=False,
        image_optimize=False,
    )


def test_buffered_ccr_turn_does_not_write_the_response_cache():
    """A client ``stream: true`` turn is converted to a buffered ``stream:
    false`` upstream call. Its reply is shaped by that flip plus CCR tool
    injection, and the cache key has no ``stream`` component — so storing it
    would let a later non-streaming caller be served a response built for a
    request it never made (#3019).
    """
    upstream_response = {
        "id": "msg_buffered",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "buffered reply"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }

    # The buffered conversion needs a marker retrieval could actually expand;
    # a resident `headroom_retrieve` alone keeps the request streaming (#3071).
    reset_compression_store()
    store = get_compression_store(backend=InMemoryBackend())
    marker = store.store(
        original=json.dumps({"earlier": "tool output"}),
        compressed="{}",
        original_item_count=1,
    )

    with patch("headroom.proxy.server.AnyLLMBackend"):
        app = create_app(_ccr_cache_config())
        with TestClient(app) as client:
            proxy = client.app.state.proxy
            proxy._stream_response = AsyncMock(
                side_effect=AssertionError("buffered CCR must not take the live stream path")
            )
            proxy.cache.set = AsyncMock()
            forwarded_bodies: list[dict] = []

            async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
                forwarded_bodies.append(json.loads(json.dumps(body)))
                return httpx.Response(200, json=upstream_response)

            proxy._retry_request = _fake_retry  # type: ignore[assignment]

            resp = client.post(
                "/v1/messages",
                headers={
                    "x-api-key": "test-key",
                    "anthropic-version": "2023-06-01",
                    "accept": "text/event-stream",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "stream": True,
                    "tools": [create_ccr_tool_definition("anthropic")],
                    "messages": [
                        {"role": "user", "content": f"hello (earlier at <<ccr:{marker}>>)"}
                    ],
                },
            )

    assert resp.status_code == 200, resp.text
    # The conversion really happened — otherwise this test proves nothing.
    # Buffered: the request streams upstream and the proxy folds the reply.
    assert forwarded_bodies and forwarded_bodies[0]["stream"] is True
    # ...and nothing was written to the response cache.
    proxy.cache.set.assert_not_awaited()
    reset_compression_store()


# --------------------------------------------------------------------------
# 3b. A resolved CCR reply is cached resolved; an unresolved one is not cached
# --------------------------------------------------------------------------


_OPENAI_CCR_ORIGINAL = "row 1: the original uncompressed rows\nrow 2: more of them"


def _openai_completion(message: dict, finish_reason: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


def _openai_retrieve_reply(hash_key: str) -> dict:
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "headroom_retrieve", "arguments": json.dumps({"hash": hash_key})},
    }
    return _openai_completion(
        {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
    )


def _openai_final_reply() -> dict:
    return _openai_completion({"role": "assistant", "content": "there are 2 rows"}, "stop")


def _post_openai_ccr_twice(
    upstream: list,
    hash_key: str,
    memory_handler=None,  # noqa: ANN001
    statuses=(200, 200),
) -> tuple[list, int]:
    """POST the same non-streaming chat request twice; return both replies and the upstream call count."""
    remaining = list(upstream)
    sent: list[dict] = []

    async def _retry(method, url, headers, body, *args, **kwargs):  # noqa: ANN001
        sent.append(json.loads(json.dumps(body)))
        status, payload = remaining.pop(0)
        return httpx.Response(status, json=payload, headers={"content-type": "application/json"})

    request = {
        "model": "gpt-4o",
        "messages": [
            {
                "role": "user",
                "content": f"how many rows? [2 items compressed to 0. Retrieve more: hash={hash_key}]",
            }
        ],
    }
    if memory_handler is not None:
        # Memory tools are only injected into a request that declares tools.
        request["tools"] = [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
        ]
    replies = []
    with patch("headroom.proxy.server.AnyLLMBackend"):
        app = create_app(_ccr_cache_config())
        with TestClient(app) as client:
            client.app.state.proxy._retry_request = _retry
            if memory_handler is not None:
                client.app.state.proxy.memory_handler = memory_handler
            for status in statuses:
                resp = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer test-key"},
                    json=request,
                )
                assert resp.status_code == status, resp.text
                reply = resp.json()
                replies.append(reply["choices"][0]["message"] if status == 200 else reply)
    return replies, len(sent)


def _store_openai_ccr_original() -> str:
    reset_compression_store()
    return get_compression_store(backend=InMemoryBackend()).store(
        original=_OPENAI_CCR_ORIGINAL,
        compressed="[2 items compressed to 0]",
        original_item_count=2,
        compressed_item_count=0,
    )


def test_openai_cache_replays_the_ccr_resolved_reply():
    """The first caller got the answer after retrieval; so must the second.

    The cache used to keep the upstream body from before retrieval ran, so an
    identical request was answered with a bare ``headroom_retrieve`` tool call
    the client never declared, and no upstream call.
    """
    hash_key = _store_openai_ccr_original()
    try:
        # Request 1 takes two upstream calls (tool call, then the continuation).
        replies, upstream_calls = _post_openai_ccr_twice(
            [(200, _openai_retrieve_reply(hash_key)), (200, _openai_final_reply())], hash_key
        )
    finally:
        reset_compression_store()

    assert upstream_calls == 2, "request 2 should be a cache hit"
    assert replies[0]["content"] == "there are 2 rows"
    assert replies[1] == replies[0]
    assert not replies[1].get("tool_calls")


def test_openai_cache_does_not_store_a_reply_still_asking_for_retrieval():

    hash_key = _store_openai_ccr_original()
    try:
        replies, upstream_calls = _post_openai_ccr_twice(
            [
                (200, _openai_retrieve_reply(hash_key)),
                (500, {"error": {"message": "boom"}}),  # request 1: continuation fails
                (200, _openai_retrieve_reply(hash_key)),
                (200, _openai_final_reply()),  # request 2: goes upstream and resolves
            ],
            hash_key,
            statuses=(200, 200),
        )
    finally:
        reset_compression_store()

    assert replies[0]["tool_calls"][0]["function"]["name"] == "headroom_retrieve"
    assert upstream_calls == 4, "request 2 must reach the upstream, not the cache"
    assert replies[1]["content"] == "there are 2 rows"


def test_openai_json_array_error_is_forwarded_not_502():
    """A 4xx whose JSON body is an array reaches the client unchanged.

    ``resp_json`` is then a list; the unresolved-CCR check must not call the
    dict-only tool-call extractor on it, or the turn becomes a generic 502.
    """
    reset_compression_store()
    error_body = [{"message": "invalid tool schema"}]

    async def _retry(method, url, headers, body, *args, **kwargs):  # noqa: ANN001
        return httpx.Response(422, json=error_body, headers={"content-type": "application/json"})

    try:
        with patch("headroom.proxy.server.AnyLLMBackend"):
            app = create_app(_ccr_cache_config())
            with TestClient(app) as client:
                client.app.state.proxy._retry_request = _retry
                resp = client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer test-key"},
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                )
    finally:
        reset_compression_store()

    assert resp.status_code == 422, resp.text
    assert resp.json() == error_body


_MEMORY_TOOLS = ("memory_save", "memory_search")


class _OpenAIMemoryHandler:
    """Just enough of the memory handler to run injected OpenAI memory tools."""

    def __init__(self) -> None:
        self.config = type(
            "MemoryConfig",
            (),
            {"inject_context": False, "inject_tools": True, "project_root_override": ""},
        )()
        self.initialized = False
        self.backend = None
        self.executed: list[str] = []

    def is_project_unresolved(self, request_context):  # noqa: ANN001
        return False

    def compute_memory_tool_definitions(self, provider: str) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {"name": name, "parameters": {"type": "object"}},
            }
            for name in _MEMORY_TOOLS
        ]

    def get_beta_headers(self) -> dict[str, str]:
        return {}

    @staticmethod
    def _memory_calls(response: dict) -> list[dict]:
        message = (response.get("choices") or [{}])[0].get("message") or {}
        return [
            call
            for call in message.get("tool_calls") or []
            if call.get("function", {}).get("name") in _MEMORY_TOOLS
        ]

    def has_memory_tool_calls(self, response: dict, provider: str) -> bool:
        return bool(self._memory_calls(response))

    async def handle_memory_tool_calls(self, response, user_id, provider, **kwargs):  # noqa: ANN001
        results = []
        for call in self._memory_calls(response):
            self.executed.append(call["function"]["name"])
            results.append({"role": "tool", "tool_call_id": call["id"], "content": "ok"})
        return results


def test_openai_cache_replays_the_final_reply_after_memory_continuation():
    hash_key = _store_openai_ccr_original()
    memory_call = {
        "id": "call_mem",
        "type": "function",
        "function": {"name": "memory_search", "arguments": json.dumps({"query": "rows"})},
    }
    memory_reply = _openai_completion(
        {"role": "assistant", "content": None, "tool_calls": [memory_call]}, "tool_calls"
    )
    one_request = [
        (200, _openai_retrieve_reply(hash_key)),  # model asks for the rows
        (200, memory_reply),  # CCR continuation: model now calls a memory tool
        (200, _openai_final_reply()),  # memory continuation succeeds
    ]
    handler = _OpenAIMemoryHandler()
    try:
        replies, upstream_calls = _post_openai_ccr_twice(
            one_request, hash_key, memory_handler=handler
        )
    finally:
        reset_compression_store()

    assert upstream_calls == 3
    assert handler.executed == ["memory_search"]
    assert replies[0] == _openai_final_reply()["choices"][0]["message"]
    assert replies[1] == replies[0]


# --------------------------------------------------------------------------
# 4. The PERF line marks a cache-served turn
# --------------------------------------------------------------------------


class _Metrics:
    async def record_request(self, **kwargs):
        return None

    async def record_failed(self, provider):
        return None


class _Handler:
    def __init__(self):
        self.metrics = _Metrics()
        self.cost_tracker = None
        self.logger = None


def _perf_line(capture: _CapturingHandler) -> str:
    for message in capture.messages():
        if " PERF " in message:
            return message
    raise AssertionError("no PERF log line captured")


def _outcome(*, from_response_cache: bool) -> RequestOutcome:
    return RequestOutcome(
        request_id="req-1",
        provider="anthropic",
        model="claude-sonnet-4-6",
        original_tokens=0,
        optimized_tokens=0,
        output_tokens=0,
        tokens_saved=0,
        attempted_input_tokens=0,
        from_response_cache=from_response_cache,
    )


def test_perf_line_marks_a_response_cache_hit(proxy_log_capture):
    asyncio.run(emit_request_outcome(_Handler(), _outcome(from_response_cache=True)))
    assert "cached=1" in _perf_line(proxy_log_capture)


def test_perf_line_is_unchanged_for_an_ordinary_turn(proxy_log_capture):
    """Appended only on a hit, so existing PERF parsers see no new field."""
    asyncio.run(emit_request_outcome(_Handler(), _outcome(from_response_cache=False)))
    assert "cached=" not in _perf_line(proxy_log_capture)


def test_perf_analyzer_reads_the_cached_field():
    from headroom.perf.analyzer import _parse_kv

    parsed = _parse_kv("model=claude-sonnet-4-6 transforms=none client=claude cached=1")
    assert parsed["cached"] == "1"
    # ``transforms=`` is parsed last and swallows the rest of the line, so the
    # new trailing field has to survive that split the way ``client=`` does.
    assert parsed["client"] == "claude"
    assert parsed["transforms"] == "none"
    assert parsed["model"] == "claude-sonnet-4-6"


@pytest.mark.parametrize("seeded", [False, True])
def test_openai_cache_cannot_leak_retrieval_after_an_in_place_hook(seeded, ccr_marker):
    from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook

    class Hook:
        async def on_response(self, ctx, response, call_model):
            response["choices"] = _openai_final_reply()["choices"]

    app = create_app(_ccr_cache_config())
    proxy = app.state.proxy
    proxy._retry_request = AsyncMock(
        return_value=httpx.Response(200, json=_openai_retrieve_reply("abc"))
    )
    request = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": ccr_marker[0]}],
    }
    headers = {"Authorization": "Bearer test-key"}
    try:
        with TestClient(app) as client:
            if seeded:
                handler, proxy.ccr_response_handler = proxy.ccr_response_handler, None
                response = client.post("/v1/chat/completions", headers=headers, json=request)
                assert response.status_code == 200, response.text
                assert "headroom_retrieve" in response.text
                proxy.ccr_response_handler = handler

            register_turn_hook(Hook())
            for _ in range(2):
                response = client.post("/v1/chat/completions", headers=headers, json=request)
                assert response.status_code == 200, response.text
                assert response.json()["choices"] == _openai_final_reply()["choices"]
    finally:
        clear_turn_hooks()

    assert proxy._retry_request.await_count == (2 if seeded else 1)


def test_openai_memory_continuation_does_not_freeze_original_live_history(monkeypatch):
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    config = _ccr_cache_config()
    config.cache_enabled = False
    config.mode = "cache"
    app = create_app(config)
    proxy = app.state.proxy
    memory = _OpenAIMemoryHandler()
    first = _openai_completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "memory_call",
                    "type": "function",
                    "function": {"name": "memory_search", "arguments": '{"query":"rows"}'},
                }
            ],
        },
        "tool_calls",
    )
    first["usage"]["prompt_tokens"] = 1100
    continued = _openai_final_reply()
    continued["usage"]["prompt_tokens"] = 10_000
    proxy._retry_request = AsyncMock(
        side_effect=[
            httpx.Response(200, json=payload)
            for payload in (first, continued, _openai_final_reply())
        ]
    )
    capture = proxy._record_request_outcome = AsyncMock()
    frozen = []
    original = PrefixCacheTracker.get_frozen_message_count

    def get_frozen(tracker):
        count = original(tracker)
        frozen.append(count)
        return count

    monkeypatch.setattr(PrefixCacheTracker, "get_frozen_message_count", get_frozen)
    messages = [
        {"role": "user", "content": "prefix " * 200},
        {"role": "assistant", "content": "words " * 1000},
        {"role": "user", "content": "find my notes"},
    ]
    with TestClient(app) as client:
        proxy.memory_handler = memory
        for history in (
            messages,
            [
                *messages,
                {"role": "assistant", "content": "found them"},
                {"role": "user", "content": "continue"},
            ],
        ):
            response = client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-key"},
                json={
                    "model": "gpt-4o",
                    "messages": history,
                    "tools": [create_ccr_tool_definition("openai")],
                },
            )
            assert response.status_code == 200, response.text

    assert memory.executed == ["memory_search"]
    assert proxy._retry_request.await_count == 3
    assert capture.await_count == 2
    assert capture.await_args_list[0].args[0].provider_input_tokens == 11_100
    assert frozen == [0, 1]


@pytest.mark.parametrize("inline", [False, True])
def test_openai_cache_replays_inline_resolution(inline, ccr_marker):
    _, hash_key = ccr_marker
    marker = f"<<ccr:{hash_key} 2_rows_offloaded>>"
    config = _ccr_cache_config()
    config.ccr_resolve_markers_inline = inline
    app = create_app(config)
    proxy = app.state.proxy
    reply = _openai_completion({"role": "assistant", "content": marker}, "stop")
    proxy._retry_request = AsyncMock(return_value=httpx.Response(200, json=reply))
    request = {"model": "gpt-4o", "messages": [{"role": "user", "content": "show rows"}]}
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(
                "/v1/chat/completions", headers={"Authorization": "Bearer test-key"}, json=request
            )
            assert response.status_code == 200
            content = response.json()["choices"][0]["message"]["content"]
            assert content == ('["first row", "second row"]' if inline else marker)
    proxy._retry_request.assert_awaited_once()


@pytest.mark.parametrize("inject", [False, True])
def test_openai_cache_replays_client_owned_retrieval(inject, ccr_marker):
    marker, hash_key = ccr_marker
    config = _ccr_cache_config()
    config.ccr_inject_tool = inject
    app = create_app(config)
    proxy = app.state.proxy
    reply = _openai_retrieve_reply(hash_key)
    proxy._retry_request = AsyncMock(return_value=httpx.Response(200, json=reply))
    request = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": marker}],
        "tools": [create_ccr_tool_definition("openai")],
    }
    with TestClient(app) as client:
        for _ in range(2):
            response = client.post(
                "/v1/chat/completions", headers={"Authorization": "Bearer test-key"}, json=request
            )
            assert response.status_code == 200, response.text
            assert response.json()["choices"] == reply["choices"]
    proxy._retry_request.assert_awaited_once()
