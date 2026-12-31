"""A stream that breaks still says when the provider last used the cache.

Its turn is not recorded, but a cache read or write it reported is, at the time
it was reported. A stream that reported none counts from when it started
answering, except on Anthropic's own API, which reports cache use first.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.backends.base import StreamEvent  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

HEADERS = {
    "x-api-key": "k",
    "authorization": "Bearer k",
    "anthropic-version": "2023-06-01",
    "x-headroom-session-id": "s",
}
FULL = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 4000}
READ = {"cache_read_input_tokens": 4000, "cache_creation_input_tokens": 0}
ZERO = {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


class _Clock:
    """A clock that can be moved, only in the modules that time cache use.

    Not ``time.time`` itself: a module first imported during a test could keep it.
    Real time does not move it, so a slow run cannot change an idle time.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.start, self.offset = time.time(), 0.0
        shifted = SimpleNamespace(**{**vars(time), "time": self.now})
        monkeypatch.setattr("headroom.cache.prefix_tracker.time", shifted)
        monkeypatch.setattr("headroom.proxy.handlers.streaming.time", shifted)

    def now(self) -> float:
        return self.start + self.offset


def _anthropic(usage: dict[str, Any], final: dict[str, Any] | None = None) -> list[dict]:
    message = {"id": "m", "type": "message", "role": "assistant", "content": [], "model": "m"}
    return [
        {"type": "message_start", "message": {**message, "usage": {"input_tokens": 9, **usage}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "ok"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 3, **(final or {})},
        },
        {"type": "message_stop"},
    ]


def _chat(usage: dict[str, Any] | None) -> list[dict]:
    chunk = {"id": "c", "object": "chat.completion.chunk", "model": "gpt-4o"}
    text = {**chunk, "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]}
    stop = {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return [{**text, "usage": usage} if usage else text, stop]


def _frame(event: dict) -> bytes:
    name = f"event: {event['type']}\n" if "type" in event else ""
    return f"{name}data: {json.dumps(event)}\n\n".encode()


class _Harness:
    """One proxy whose upstream plays ``plan``: events, then a stall, then a break."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, route: str, url: str | None) -> None:
        self.clock = _Clock(monkeypatch)
        self.plan: tuple[list[Any], float, bool] = ([], 0, False)
        self.status = 200
        self.chat = route.startswith("chat")
        backend = route.endswith("backend")
        config = ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            retry_max_attempts=1,
            **({"anthropic_api_url": url} if url else {}),
            **({"backend": "anyllm", "anyllm_provider": "openai"} if backend else {}),
        )
        with patch("headroom.proxy.server.AnyLLMBackend", return_value=self._backend()):
            self.app = create_app(config)
        self.proxy = self.app.state.proxy

    async def _play(self, encode):  # noqa: ANN001, ANN202
        events, stall, breaks = self.plan
        for event in events:
            if isinstance(event, int):  # a stall between two events
                self.clock.offset += event
            elif callable(event):  # something that happens between two events
                await event()
            else:
                yield encode(event)
        self.clock.offset += stall
        if breaks:
            raise httpx.ReadError("broke")
        if self.chat:
            yield "data: [DONE]\n\n" if encode is not _frame else b"data: [DONE]\n\n"

    def _backend(self) -> MagicMock:
        def _events(body, headers):  # noqa: ANN001, ANN202
            return self._play(lambda e: StreamEvent(event_type=e["type"], data=e, raw_sse=None))

        def _chunks(body, headers):  # noqa: ANN001, ANN202
            return self._play(lambda e: _frame(e).decode())

        backend = MagicMock(stream_message=_events, stream_openai_message=_chunks)
        backend.name = "litellm"
        backend.map_model_id = MagicMock(side_effect=lambda model: model)
        backend.supports_model = MagicMock(return_value=True)
        return backend

    def __enter__(self) -> _Harness:
        # Loopback: /v1/compress and /v1/usage answer nobody else.
        self.client = TestClient(self.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
        self.client.__enter__()
        harness = self

        class _Body(httpx.AsyncByteStream):
            async def __aiter__(self):  # noqa: ANN204
                async for frame in harness._play(_frame):
                    yield frame

        class _Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):  # noqa: ANN001, ANN202
                await request.aread()
                headers = {"content-type": "text/event-stream"}
                if harness.replies:
                    return harness.replies.pop(0)
                return httpx.Response(harness.status, headers=headers, stream=_Body())

        self.proxy.http_client = httpx.AsyncClient(transport=_Transport())
        self.proxy.http_client_h1 = None
        self.replies: list[httpx.Response] = []
        self.statuses: list[int] = []
        real = self.proxy._record_request_outcome

        async def _record(outcome):  # noqa: ANN001, ANN202
            self.statuses.append(outcome.status_code)
            return await real(outcome)

        self.proxy._record_request_outcome = _record
        return self

    def __exit__(self, *exc: object) -> None:
        self.client.__exit__(None, None, None)

    def send(
        self, events: list[Any], *, stall: float = 0, breaks: bool = False, ttl: str = "5m"
    ) -> str:
        self.plan = (events, stall, breaks)
        body: dict[str, Any] = {
            "model": "gpt-4o" if self.chat else "claude-sonnet-4-6",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": "hello"}],
        }
        path = "/v1/chat/completions" if self.chat else "/v1/messages"
        if not self.chat:
            body["cache_control"] = {"type": "ephemeral", "ttl": ttl}
        response = self.client.post(path, headers=HEADERS, json=body)
        assert response.status_code == 200, response.text
        return response.text

    def post(self, *replies: httpx.Response, **extra: Any) -> int:
        """A buffered request; ``replies`` answer it and its continuations in turn."""
        self.replies = list(replies)
        body = {
            "model": "gpt-4o" if self.chat else "claude-sonnet-4-6",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hello"}],
            **extra,
        }
        path = "/v1/chat/completions" if self.chat else "/v1/messages"
        status = self.client.post(path, headers=HEADERS, json=body).status_code
        assert not self.replies, "every scripted reply was asked for"
        return status

    def idle(self) -> int:
        """Idle seconds the next request would see, to the nearest ten."""
        (tracker,) = self.proxy.session_tracker_store._trackers.values()
        since = tracker._last_cache_activity
        assert since is not None
        return round((self.clock.now() - since) / 10) * 10

    @property
    def tracker(self):  # noqa: ANN202
        (tracker,) = self.proxy.session_tracker_store._trackers.values()
        return tracker


CHAT_USAGE = {
    "prompt_tokens": 5000,
    "completion_tokens": 1,
    "prompt_tokens_details": {"cached_tokens": 4900},
}
GATEWAY = "https://gateway.example"
ERROR = {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
CHAT_ERROR = {"error": {"message": "x", "code": 429}}


def _message(usage: dict[str, Any], *blocks: dict[str, Any]) -> httpx.Response:
    reply = {"id": "m", "type": "message", "role": "assistant", "model": "m"}
    reply["content"] = list(blocks) or [{"type": "text", "text": "ok"}]
    reply["stop_reason"] = "tool_use" if blocks else "end_turn"
    reply["usage"] = {"input_tokens": 9, "output_tokens": 1, **usage}
    return httpx.Response(200, json=reply)


def _cut(*more: dict[str, Any]) -> httpx.Response:
    """An event stream that reports a read, then ends early."""
    events = [*_anthropic(READ)[:3], *more]
    headers = {"content-type": "text/event-stream"}
    return httpx.Response(200, headers=headers, content=b"".join(map(_frame, events)))


REFUSED = {"status_code": 400, "json": ERROR}


@pytest.mark.parametrize(
    ("route", "url", "sent", "idle"),
    [
        # A read it reported counts from the report, not from the break.
        ("direct", None, _anthropic(READ)[:1], 930),
        ("backend", None, _anthropic(READ)[:1], 930),
        ("chat backend", None, _chat(CHAT_USAGE)[:1], 930),
        ("chat direct", None, _chat(CHAT_USAGE)[:1], 930),
        # Reported none, by an upstream that may not have got to it.
        ("backend", None, _anthropic({})[:3], 930),
        ("backend", None, _anthropic(ZERO)[:3], 930),
        ("chat backend", None, _chat(None)[:1], 930),
        ("chat direct", None, _chat(None)[:1], 930),
        ("direct", GATEWAY, _anthropic(ZERO)[:3], 930),
        ("direct", GATEWAY, [], 930),
        # Repeating a count is not another use; a later stall changes nothing.
        ("direct", None, [_anthropic(READ)[0], 900, _anthropic(READ, READ)[4]], 930),
        # First reported after a stall: from the report, not the first answer.
        ("chat backend", None, [_chat(None)[0], 900, _chat(CHAT_USAGE)[0]], 30),
        # Anthropic itself: only a confirmed read or write counts.
        ("direct", None, _anthropic(ZERO)[:3], 1130),
        ("direct", None, [], 1130),
        # A backend that failed before answering used no cache.
        ("backend", None, [], 1130),
        ("chat backend", None, [], 1130),
        ("backend", None, [_anthropic({})[0], ERROR], 1130),
        # Nor did an upstream that answered with an error.
        ("chat backend", None, [CHAT_ERROR], 1130),
        ("chat direct", None, [CHAT_ERROR], 1130),
        ("direct", GATEWAY, [ERROR], 1130),
    ],
)
def test_a_broken_stream_counts_from_its_cache_use(
    monkeypatch: pytest.MonkeyPatch, route: str, url: str | None, sent: list[dict], idle: int
) -> None:
    with _Harness(monkeypatch, route, url) as h:
        h.send(_chat(CHAT_USAGE) if h.chat else _anthropic(FULL))
        turn, ttl = h.tracker._turn_state(), h.tracker._last_turn_cache_ttl_seconds
        h.clock.offset += 200
        stalled = 900 in sent
        h.send(sent, stall=0 if stalled else 900, breaks=True, ttl="1h")
        h.clock.offset += 30
        assert h.idle() == idle
        assert h.tracker._turn_state() == turn  # the broken turn is not recorded
        assert h.tracker._last_turn_cache_ttl_seconds == ttl
        assert h.statuses == [200, 502]


@pytest.mark.parametrize(
    ("route", "usage", "idle"),
    [
        ("backend", {}, 100),  # LiteLLM leaves out counters that are both 0
        ("backend", {"cache_read_input_tokens": 0}, 100),  # no write counter
        ("backend", ZERO, 300),
        ("direct", ZERO, 300),
        ("direct", {}, 100),
    ],
)
def test_a_finished_stream_without_cache_counts_is_not_a_miss(
    monkeypatch: pytest.MonkeyPatch, route: str, usage: dict[str, Any], idle: int
) -> None:
    with _Harness(monkeypatch, route, GATEWAY if route == "direct" else None) as h:
        h.send(_anthropic(FULL))
        h.clock.offset += 200
        h.send(_anthropic(usage))
        h.clock.offset += 100
        assert h.idle() == idle


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reported", [False, True])
def test_a_backend_reply_from_litellm_without_cache_use(
    monkeypatch: pytest.MonkeyPatch, stream: bool, reported: bool
) -> None:
    """The real mapping of a LiteLLM usage that shows no cache use."""

    from headroom.backends.base import BackendResponse
    from headroom.backends.litellm import _anthropic_usage_from_litellm

    raw = SimpleNamespace(prompt_tokens=9000, completion_tokens=3)
    usage = {**_anthropic_usage_from_litellm(raw), **(ZERO if reported else {})}
    with _Harness(monkeypatch, "backend", None) as h:
        h.send(_anthropic(FULL))
        h.clock.offset += 200
        if stream:
            h.send(_anthropic({}, usage))
        else:
            reply = {
                "id": "m",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": usage,
            }

            async def _send(body, headers):  # noqa: ANN001, ANN202
                return BackendResponse(body=reply)

            h.proxy.anthropic_backend.send_message = _send
            body = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hello"}],
            }
            response = h.client.post("/v1/messages", headers=HEADERS, json=body)
            assert response.status_code == 200, response.text
        h.clock.offset += 100
        assert h.idle() == (300 if reported else 100)


@pytest.mark.parametrize("status", [302, 400])
@pytest.mark.parametrize("path", ["/v1/messages", "/v1/chat/completions"])
def test_a_refused_buffered_request_does_not_restart_the_clock(
    monkeypatch: pytest.MonkeyPatch, path: str, status: int
) -> None:
    """Its error body has no cache counters; that is a refusal, not unknown use."""
    route = "chat direct" if "chat" in path else "direct"
    with _Harness(monkeypatch, route, None) as h:
        h.send(_chat(CHAT_USAGE) if h.chat else _anthropic(FULL))
        h.clock.offset += 200

        assert h.post(httpx.Response(status, json=ERROR)) == status
        h.clock.offset += 100
        assert h.idle() == 300


def test_a_redirect_is_not_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    with _Harness(monkeypatch, "direct", GATEWAY) as h:
        h.send(_anthropic(FULL))
        h.clock.offset += 200
        h.status = 302
        h.send([], breaks=True)
        h.clock.offset += 100
        assert h.idle() == 300


@pytest.mark.parametrize(
    ("route", "usage", "idle"),
    [
        ("direct", {}, 100),
        ("direct", {"cache_read_input_tokens": 0}, 100),
        ("direct", ZERO, 300),
        # An OpenAI-shaped stream that does report its writes.
        ("chat backend", {"cached_tokens": 0, "cache_write_tokens": 0}, 300),
    ],
)
def test_a_finished_reply_needs_both_counters_to_be_a_miss(
    monkeypatch: pytest.MonkeyPatch, route: str, usage: dict[str, Any], idle: int
) -> None:
    with _Harness(monkeypatch, route, None) as h:
        h.send(_chat(CHAT_USAGE) if h.chat else _anthropic(FULL))
        h.clock.offset += 200
        if h.chat:
            h.send(
                _chat({"prompt_tokens": 9, "completion_tokens": 1, "prompt_tokens_details": usage})
            )
        else:
            assert h.post(_message(usage)) == 200
        h.clock.offset += 100
        assert h.idle() == idle


@pytest.mark.parametrize("route", ["turn", "session"])
def test_relayed_zero_counts_are_a_miss(monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """``/v1/compress`` callers relay their usage by turn or by session."""
    relayed = {"input_tokens": 10, **ZERO}
    with _Harness(monkeypatch, "direct", None) as h:

        def _call(path: str, **body: Any) -> dict[str, Any]:
            response = h.client.post(path, headers=HEADERS, json=body)
            assert response.status_code == 200, response.text
            return response.json()

        def _compress() -> dict[str, Any]:
            return _call(
                "/v1/compress",
                model="claude-sonnet-4-6",
                messages=[{"role": "user", "content": "hello"}],
                config={"session_id": "s"},
                **({"gateway": {"can_relay_response": True}} if route == "turn" else {}),
            )

        _compress()
        _call("/v1/usage", session_id="s", usage={"input_tokens": 10, **FULL})
        h.clock.offset += 200
        turn = _compress()
        if route == "turn":
            _call("/v1/compress/response", turn_id=turn["turn_id"], usage=relayed)
        else:
            _call("/v1/usage", session_id="s", usage=relayed)
        h.clock.offset += 100
        assert h.idle() == 300


MEMORY_CALL = {"type": "tool_use", "id": "t1", "name": "memory_search", "input": {}}


@pytest.fixture
def retrieve_call():  # noqa: ANN201
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import get_compression_store, reset_compression_store

    reset_compression_store()
    store = get_compression_store(backend=InMemoryBackend())
    key = store.store("the original", "short", original_tokens=9, compressed_tokens=1)
    yield {"type": "tool_use", "id": "t1", "name": "headroom_retrieve", "input": {"hash": key}}
    reset_compression_store()


class _Memory:
    """Answers ``memory_search``; the real handler needs a store."""

    initialized, backend = False, None
    config = SimpleNamespace(inject_context=False, inject_tools=True, project_root_override="")

    def is_project_unresolved(self, context: Any) -> bool:
        return False

    def compute_memory_tool_definitions(self, provider: str) -> list[dict[str, Any]]:
        return [{"name": "memory_search", "input_schema": {"type": "object"}}]

    def get_beta_headers(self) -> dict[str, str]:
        return {}

    def has_memory_tool_calls(self, response: dict[str, Any], provider: str) -> bool:
        return MEMORY_CALL in response["content"]

    async def handle_memory_tool_calls(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]


@pytest.mark.parametrize("url", [None, GATEWAY])
@pytest.mark.parametrize("more", [[], [ERROR]])
def test_a_buffered_reply_that_ends_early_keeps_its_read(
    monkeypatch: pytest.MonkeyPatch, url: str | None, more: list[dict]
) -> None:
    with _Harness(monkeypatch, "direct", url) as h:
        h.send(_anthropic(FULL))
        h.clock.offset += 200
        assert h.post(_cut(*more)) == 502
        h.clock.offset += 100
        assert h.idle() == 100


@pytest.mark.parametrize("reads", ["first", "first, cut", "continuation, cut"])
@pytest.mark.parametrize("kind", ["ccr", "ccr as stream", "memory", "hook"])
def test_a_buffered_read_survives_a_failed_turn(
    monkeypatch: pytest.MonkeyPatch,
    retrieve_call: dict[str, Any],
    kind: str,
    reads: str,
) -> None:
    """Either the first call reads the cache and ends early or has its
    continuation refused, or the continuation reads it and ends early."""
    from headroom.ccr.tool_injection import create_ccr_tool_definition
    from headroom.proxy import turn_hooks

    extra: dict[str, Any] = {}
    call = [retrieve_call]
    if "ccr" in kind:
        marker = f"compressed at <<ccr:{retrieve_call['input']['hash']}>>"
        use = {"type": "tool_use", "id": "b1", "name": "Bash", "input": {}}
        extra = {
            "stream": "stream" in kind,
            "tools": [create_ccr_tool_definition("anthropic")],
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": [use]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "b1", "content": marker}],
                },
            ],
        }
    with _Harness(monkeypatch, "direct", None) as h:
        if kind == "memory":
            call = [MEMORY_CALL]
            h.proxy.memory_handler = _Memory()
            monkeypatch.setitem(HEADERS, "x-headroom-user-id", "u1")
        # Without the marker: the turn that brings it in is the one buffered.
        h.post(_message(FULL), **{**extra, "messages": [{"role": "user", "content": "hello"}]})
        if kind == "hook":
            call = []

            class _Redrive:
                name = "redrive"

                def on_request(self, ctx: Any) -> None:
                    return None

                async def on_response(self, ctx: Any, response: Any, call_model: Any) -> Any:
                    return await call_model(ctx.messages)

            turn_hooks.register_turn_hook(_Redrive())
        h.clock.offset += 200
        try:
            if reads == "first, cut":
                h.post(_cut(), **extra)
            elif reads == "continuation, cut":
                h.post(_message(ZERO, *call), _cut(), **extra)
            else:
                h.post(_message(READ, *call), httpx.Response(**REFUSED), **extra)
        finally:
            turn_hooks.clear_turn_hooks()
        h.clock.offset += 100
        assert h.idle() == 100


def test_a_broken_continuation_round_counts_from_its_own_read(
    monkeypatch: pytest.MonkeyPatch, retrieve_call: dict[str, Any]
) -> None:
    """A streamed turn: round one misses, round two reads, stalls and breaks."""
    from headroom.ccr.tool_injection import create_ccr_tool_definition

    start, block, _, stop, delta, end = _anthropic(ZERO)
    arguments = {"type": "input_json_delta", "partial_json": json.dumps(retrieve_call["input"])}
    first = [
        start,
        {**block, "content_block": {**retrieve_call, "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": arguments},
        stop,
        {**delta, "delta": {"stop_reason": "tool_use"}},
        end,
    ]
    ask = {"role": "user", "content": f"see <<ccr:{retrieve_call['input']['hash']}>>"}
    then = [ask, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "why?"}]
    extra = {"stream": True, "tools": [create_ccr_tool_definition("anthropic")]}
    with _Harness(monkeypatch, "direct", None) as h:
        h.post(_message(FULL), messages=[ask], **extra)
        h.clock.offset += 200
        round_one = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b"".join(map(_frame, first)),
        )
        h.plan = (_anthropic(READ)[:3], 900, True)
        assert h.post(round_one, messages=then, **extra) == 200
        h.clock.offset += 30
        assert h.idle() == 930
        assert h.statuses == [200, 502]


def test_a_broken_chat_retrieval_round_counts_from_its_own_read(
    monkeypatch: pytest.MonkeyPatch, retrieve_call: dict[str, Any]
) -> None:
    """Both rounds read the cache; the second then stalls and breaks."""
    function = {"name": "headroom_retrieve", "arguments": json.dumps(retrieve_call["input"])}
    call = {"index": 0, "id": "t1", "type": "function", "function": function}
    text, stop = _chat(CHAT_USAGE)
    asks = {**text, "choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
    stop["choices"][0]["finish_reason"] = "tool_calls"
    marker = f"compressed at <<ccr:{retrieve_call['input']['hash']}>>"
    use = {"id": "b1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": None, "tool_calls": [use]},
        {"role": "tool", "tool_call_id": "b1", "content": marker},
    ]
    bash = {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object"}}}
    with _Harness(monkeypatch, "chat", None) as h:

        async def _round_two() -> None:
            h.plan = (_chat(CHAT_USAGE)[:1], 900, True)

        h.plan = ([asks, 100, stop, _round_two], 0, False)
        assert h.post(stream=True, tools=[bash], messages=messages) == 200
        h.clock.offset += 30
        assert h.idle() == 930
        assert h.statuses == [502]


@pytest.mark.parametrize("dialect", ["chat", "gemini"])
def test_a_client_that_leaves_a_retrieval_round_keeps_its_read(
    monkeypatch: pytest.MonkeyPatch, retrieve_call: dict[str, Any], dialect: str
) -> None:
    """The client hangs up on the frame that came with the round's cache read."""
    import asyncio

    from headroom.cache.prefix_tracker import PrefixCacheTracker
    from headroom.proxy.handlers.streaming import _new_round_state
    from headroom.proxy.retrieval_stream import retrieval_filter_for

    arguments = retrieve_call["input"]
    question = {"role": "user", "content": "hello"}
    if dialect == "chat":
        function = {"name": "headroom_retrieve", "arguments": json.dumps(arguments)}
        call = {"index": 0, "id": "t1", "type": "function", "function": function}
        text, stop = _chat(CHAT_USAGE)
        asks = {**text, "choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
        done = {**stop, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
        first = _frame(asks) + _frame(done) + b"data: [DONE]\n\n"
        body: dict[str, Any] = {"model": "gpt-4o", "messages": [question]}
    else:

        def _candidate(part: dict[str, Any]) -> dict[str, Any]:
            content = {"role": "model", "parts": [part]}
            return {"candidates": [{"content": content, "finishReason": "STOP", "index": 0}]}

        first = _frame(
            _candidate({"functionCall": {"name": "headroom_retrieve", "args": arguments}})
        )
        usage = {"promptTokenCount": 5000, "cachedContentTokenCount": 4900}
        text = {**_candidate({"text": "ok"}), "usageMetadata": usage}
        del text["candidates"][0]["finishReason"]  # that frame is held to the end
        body = {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}

    proxy = create_app(ProxyConfig(cache_enabled=False)).state.proxy
    second = httpx.Response(200, content=_frame(text))
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: second))
    proxy.http_client = client
    monkeypatch.setattr(proxy, "_select_streaming_client", lambda url: client)
    tracker = PrefixCacheTracker("openai" if dialect == "chat" else "gemini")
    withheld = retrieval_filter_for(dialect, "m")
    assert withheld is not None
    list(withheld.feed(first))

    async def _leave() -> None:
        frames = proxy._continue_retrieval_stream(
            withheld,
            url="https://upstream.example/v1",
            outbound_headers={},
            outbound_bytes=json.dumps(body).encode(),
            provider="openai" if dialect == "chat" else "gemini",
            stream_state=_new_round_state(dialect),
            request_id="r",
            prefix_tracker=tracker,
        )
        async for frame in frames:
            if b'"ok"' in frame:
                break
        else:
            pytest.fail("round two never reached the client")
        await frames.aclose()

    asyncio.run(_leave())
    assert tracker._last_cache_activity is not None


def _delta(**delta: Any) -> Any:
    fields = {"content": None, "tool_calls": None, "reasoning_content": None, **delta}
    choice = SimpleNamespace(delta=SimpleNamespace(**fields), finish_reason=None, index=0)
    return SimpleNamespace(choices=[choice], usage=None, model_dump=lambda **kw: {"choices": []})


def _real_backend(
    monkeypatch: pytest.MonkeyPatch, name: str, *chunks: Any, refuses: bool = False
) -> Any:
    """A real backend whose upstream sends ``chunks`` and then breaks,
    or refuses the call."""
    from headroom.backends import anyllm, litellm

    async def _stream() -> Any:
        for chunk in chunks:
            if callable(chunk):  # something that happens between two chunks
                chunk()
            else:
                yield chunk
        raise RuntimeError("broke")

    async def _acompletion(**kwargs: Any) -> Any:
        if refuses:
            raise RuntimeError("429 rate limited")
        return _stream()

    if name != "anyllm":
        monkeypatch.setattr(litellm, "acompletion", _acompletion)
        return litellm.LiteLLMBackend(provider=name)
    backend = object.__new__(anyllm.AnyLLMBackend)
    backend.provider, backend.api_key, backend.api_base = "openai", None, None
    backend.llm = MagicMock(acompletion=_acompletion)
    return backend


@pytest.mark.parametrize("route", ["backend", "chat backend"])
@pytest.mark.parametrize("name", ["bedrock", "openrouter", "anyllm"])
@pytest.mark.parametrize("refuses", [True, False])
def test_a_translating_backend_that_is_refused_used_no_cache(
    monkeypatch: pytest.MonkeyPatch, name: str, route: str, refuses: bool
) -> None:
    """Upstream refuses the call or fails before its first chunk; the real
    backends have sent ``message_start`` by then."""
    with _Harness(monkeypatch, route, None) as h:
        h.send(_chat(CHAT_USAGE) if h.chat else _anthropic(FULL))
        h.clock.offset += 200
        h.proxy.anthropic_backend = _real_backend(monkeypatch, name, refuses=refuses)
        h.send([])
        h.clock.offset += 100
        assert h.idle() == 300
        assert h.statuses == [200, 502]


@pytest.mark.parametrize("held", ["thinking", "tool call"])
@pytest.mark.parametrize("name", ["bedrock", "openrouter", "anyllm"])
def test_a_break_while_the_backend_holds_chunks_back_counts_as_use(
    monkeypatch: pytest.MonkeyPatch, name: str, held: str
) -> None:
    """Upstream answered, though the client got nothing past ``message_start``."""
    call = SimpleNamespace(
        index=0, id="t1", function=SimpleNamespace(name="read", arguments='{"a":')
    )
    delta = {"tool_calls": [call]} if held == "tool call" else {"reasoning_content": "hmm"}
    with _Harness(monkeypatch, "backend", None) as h:
        h.send(_anthropic(FULL))
        h.clock.offset += 200

        def _stall() -> None:
            h.clock.offset += 50

        chunks = (_delta(**delta), _stall, _delta(**delta))
        h.proxy.anthropic_backend = _real_backend(monkeypatch, name, *chunks)
        body = h.send([])
        h.clock.offset += 100
        assert h.idle() == 150  # from the first chunk
        assert h.statuses == [200, 502]
        events = [line for line in body.splitlines() if line.startswith("event: ")]
        assert events == ["event: ping", "event: message_start", "event: error"]


@pytest.mark.parametrize("breaks", [False, True])
@pytest.mark.parametrize("ttl", ["5m", "1h"])
@pytest.mark.parametrize("later", ["5m", "1h", None])
def test_the_ttl_belongs_to_the_newest_confirmed_use(
    monkeypatch: pytest.MonkeyPatch, later: str | None, ttl: str, breaks: bool
) -> None:
    """A write finishes or breaks after a later one has finished."""
    with _Harness(monkeypatch, "direct", None) as h:

        async def _concurrent_turn() -> None:
            import asyncio

            async def _post() -> None:
                plan, h.plan = h.plan, (_anthropic(FULL), 0, False)
                transport = httpx.ASGITransport(app=h.app)
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://127.0.0.1"
                ) as client:
                    body = {
                        "model": "claude-sonnet-4-6",
                        "max_tokens": 16,
                        "stream": True,
                        "messages": [{"role": "user", "content": "hello"}],
                        "cache_control": {"type": "ephemeral", "ttl": later},
                    }
                    reply = await client.post("/v1/messages", headers=HEADERS, json=body)
                    assert reply.status_code == 200
                h.plan = plan

            await asyncio.create_task(_post())

        h.send(_anthropic(READ), ttl="5m")
        first, *rest = _anthropic(FULL)
        events = [first, *([_concurrent_turn] if later else []), *([] if breaks else rest)]
        h.send(events, breaks=breaks, ttl=ttl)
        # Alone, a broken write is confirmed use like any other.
        newest = later or ttl
        assert h.tracker._last_turn_cache_ttl_seconds == {"5m": 300, "1h": 3600}[newest]


@pytest.mark.parametrize("bad", ["12", None, 7.5, [1], {}, -4000, float("inf"), float("nan")])
def test_a_malformed_count_is_not_cache_use(bad: object) -> None:
    from headroom.cache.prefix_tracker import PrefixCacheTracker
    from headroom.proxy.handlers.streaming import _note_cache_use

    tracker = PrefixCacheTracker("anthropic")
    _note_cache_use(tracker, dict.fromkeys(ZERO, bad))
    assert tracker._last_cache_activity is None


def test_unreported_use_never_moves_the_clock_back_or_the_ttl() -> None:
    """A stream that started first, with caching off, and reported nothing breaks
    after a later read."""
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    tracker = PrefixCacheTracker("anthropic")
    tracker._pending_turn_cache_ttl_seconds = 3600
    tracker.record_cache_activity(4000, 0)
    tracker._pending_turn_cache_ttl_seconds = None
    read_at = tracker._last_cache_activity
    assert read_at is not None
    tracker.record_cache_activity(0, 0, at=read_at - 100)
    assert tracker._last_cache_activity == read_at
    assert tracker._last_turn_cache_ttl_seconds == 3600


@pytest.mark.parametrize("end", [b"\n\n", b"\r\n\r\n", b"\r\r"])
@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize("shape", ["reported last", "zero", "absent", "one huge event"])
def test_a_large_chunk_of_events_is_not_rescanned_for_each_one(
    monkeypatch: pytest.MonkeyPatch, shape: str, continuation: bool, end: bytes
) -> None:
    """Scanning what is left again for every event blocked the event loop for seconds."""
    from headroom.cache.prefix_tracker import PrefixCacheTracker
    from headroom.proxy import sse_byte_buffer_policy as policy

    first, opened, delta, *rest = _anthropic({} if shape == "absent" else ZERO)
    if shape == "reported last":
        rest[1]["usage"].update(READ)
    deltas = [delta] * 2000
    if shape == "one huge event":
        deltas = [{**delta, "delta": {"type": "text_delta", "text": "x" * 200_000}}]
    newline = end[: len(end) // 2]
    body = b"".join(
        newline.join([b"event: " + e["type"].encode(), b"data: " + json.dumps(e).encode()]) + end
        for e in [first, opened, *deltas, *rest]
    )

    scanned = 0
    real = policy.find_sse_event_terminator

    def _count(buffer: bytearray, start: int = 0) -> tuple[int, int] | None:
        nonlocal scanned
        scanned += len(buffer) - start
        return real(buffer, start)

    monkeypatch.setattr(policy, "find_sse_event_terminator", _count)
    headers = {"content-type": "text/event-stream"}
    tracker = PrefixCacheTracker("anthropic")
    with _Harness(monkeypatch, "direct", None) as h:
        if continuation:  # two chunks that split an event
            state: dict[str, Any] = {"sse_buffer": bytearray()}
            for part in (body[: len(body) // 2], body[len(body) // 2 :]):
                h.proxy._note_sse_cache_use(tracker, state, part)
        else:
            reply = httpx.Response(200, headers=headers, content=body)
            h.proxy._note_reply_cache_use(tracker, reply)
    assert 0 < scanned <= 2 * len(body)
    assert (tracker._last_cache_activity is not None) == (shape == "reported last")
