"""The proxy's own follow-up requests on an Anthropic message thread.

A thread keeps the conversation upstream. A request names the reply it
continues (``thread.previous_message_id``) and sends only new messages, and
each reply can be continued once. The proxy answers its own tools with a
follow-up request, which used to repeat the client's ``previous_message_id``.
The API refuses that, so the call went to a client without such a tool: Claude
Code answers "No such tool available: headroom_retrieve".

The client has to be able to go on afterwards. A streamed reply shows it the
first reply's ID, which the follow-up has used, so the proxy continues from the
latest one.

``_ThreadApi`` stands in for the API and refuses what a thread refuses.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.cache.backends import InMemoryBackend  # noqa: E402
from headroom.cache.compression_store import (  # noqa: E402
    get_compression_store,
    reset_compression_store,
)
from headroom.ccr.tool_injection import create_ccr_tool_definition  # noqa: E402
from headroom.proxy import helpers  # noqa: E402
from headroom.proxy.anthropic_wire import (  # noqa: E402
    LatestReplies,
    build_continuation_body,
    fold_anthropic_stream,
    render_anthropic_sse_response,
)
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402
from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook  # noqa: E402

RETRIEVE = "headroom_retrieve"
MEMORY = "memory_save"
LOOKUP = "hook_lookup"
ORIGINAL = "line 2: the error the model needs"
STORED_REPLY = "msg_stored"
TOOLS = [
    create_ccr_tool_definition("anthropic"),
    *(
        {"name": name, "description": name, "input_schema": {"type": "object"}}
        for name in ("Bash", "Read", LOOKUP)
    ),
]


class _ThreadApi:
    """Answers with ``replies`` in turn, each a list of the tools it calls."""

    def __init__(self, marker: str, *replies: list[str]) -> None:
        self.sent: list[dict[str, Any]] = []
        self.refused: list[str] = []
        # The text of a reply, by its number, where the default will not do.
        self.texts: dict[int, str] = {}
        self._marker = marker
        self._replies = list(replies)
        # The tool calls of each stored reply, which its continuation must answer.
        self._calls: dict[str, set[str]] = {STORED_REPLY: set()}
        self._continued: set[str] = set()
        self._tools: Any = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.sent.append(body)
        refusal = self._refusal(body)
        if refusal:
            self.refused.append(refusal)
            error = {"type": "invalid_request_error", "message": refusal}
            return httpx.Response(400, json={"type": "error", "error": error})

        number = len(self.sent)
        names = self._replies.pop(0)
        content = [
            {
                "type": "tool_use",
                "id": f"toolu_{number}_{name}",
                "name": name,
                "input": {"hash": self._marker} if name == RETRIEVE else {"n": number},
            }
            for name in names
        ]
        reply = {
            "id": f"msg_{number}",
            "type": "message",
            "role": "assistant",
            "model": "claude-test",
            "content": [
                {"type": "text", "text": self.texts.get(number, f"Reply {number}.")},
                *content,
            ],
            "stop_reason": "tool_use" if names else "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        self._calls[reply["id"]] = {block["id"] for block in content}
        if not body.get("stream"):
            return httpx.Response(200, json=reply)
        return httpx.Response(
            200,
            content=b"".join(render_anthropic_sse_response(reply)),
            headers={"content-type": "text/event-stream"},
        )

    def _refusal(self, body: dict[str, Any]) -> str | None:
        thread = body.get("thread") or {}
        if thread.get("type") != "continue":
            return None
        previous = thread["previous_message_id"]
        if previous not in self._calls:
            return "thread_not_found"
        if previous in self._continued:
            return "thread_already_continued"
        self._tools = self._tools or body.get("tools")
        if "tools" in body and body["tools"] != self._tools:
            return "thread_fingerprint_mismatch: tools"
        first = body["messages"][0]
        results = first["content"] if isinstance(first["content"], list) else []
        answered = {block.get("tool_use_id") for block in results} - {None}
        if first["role"] != "user" or answered != self._calls[previous]:
            return "tool_use blocks and tool_result blocks do not match"
        self._continued.add(previous)
        return None


class _MemoryHandler:
    """The parts of the memory handler a request uses, with one tool."""

    initialized = False
    backend = None
    config = type(
        "Config",
        (),
        {"inject_context": False, "inject_tools": True, "project_root_override": ""},
    )()

    def is_project_unresolved(self, request_context: Any) -> bool:
        return False

    def compute_memory_tool_definitions(self, provider: str) -> list[dict[str, Any]]:
        return [{"name": MEMORY, "description": MEMORY, "input_schema": {"type": "object"}}]

    def get_beta_headers(self) -> dict[str, str]:
        return {}

    def has_memory_tool_calls(self, response: dict[str, Any], provider: str) -> bool:
        return any(block.get("name") == MEMORY for block in response["content"])

    async def handle_memory_tool_calls(
        self, response: dict[str, Any], user_id: str, provider: str, **kwargs: Any
    ) -> list[dict[str, Any]]:
        return [
            {"type": "tool_result", "tool_use_id": block["id"], "content": '{"status": "saved"}'}
            for block in response["content"]
            if block.get("name") == MEMORY
        ]


class _LookupHook:
    """A turn hook that answers its own tool until the model stops calling it."""

    name = "lookup"

    async def on_response(self, ctx: Any, response: dict[str, Any], call_model: Any) -> Any:
        messages = list(ctx.messages)
        while calls := [b for b in response["content"] if b.get("name") == LOOKUP]:
            result = {"type": "tool_result", "tool_use_id": calls[0]["id"], "content": "found"}
            messages += [
                {"role": "assistant", "content": response["content"]},
                {"role": "user", "content": [result]},
            ]
            response = await call_model(messages)
        return response


@pytest.fixture
def marker() -> Iterator[str]:
    """A marker the proxy owns, with its original in the compression store."""
    reset_compression_store()
    store = get_compression_store(backend=InMemoryBackend())
    try:
        yield store.store(original=ORIGINAL, compressed="{}", original_item_count=1)
    finally:
        reset_compression_store()


@contextmanager
def _proxy_before(api: _ThreadApi) -> Iterator[TestClient]:
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_context_tracking=False,
        image_optimize=False,
        memory_tool_receipts="off",
    )
    with TestClient(create_app(config)) as client:
        client.app.state.proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(api))
        yield client


def _post(
    client: TestClient, previous: str, content: Any, key: str = "test-key", **fields: Any
) -> httpx.Response:
    """Continue the thread from ``previous`` as the client does."""
    body = {
        "model": "claude-test",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": content}],
        "thread": {"type": "continue", "previous_message_id": previous},
        **fields,
    }
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "x-headroom-user-id": "user-1",
    }
    return client.post("/v1/messages", headers=headers, json=body)


def _send(client: TestClient, previous: str, content: Any, **fields: Any) -> dict[str, Any]:
    """Like ``_post``, for a request that must be accepted; return its reply."""
    response = _post(client, previous, content, **fields)
    assert response.status_code == 200, response.text
    if not fields.get("stream"):
        return response.json()
    reply = fold_anthropic_stream(response.content)
    assert reply is not None and reply["type"] == "message", response.text
    return reply


def _called(reply: dict[str, Any]) -> list[str]:
    return [block["name"] for block in reply["content"] if block["type"] == "tool_use"]


def _results(reply: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"type": "tool_result", "tool_use_id": block["id"], "content": "ran"}
        for block in reply["content"]
        if block["type"] == "tool_use"
    ]


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "json"])
@pytest.mark.parametrize(
    "replies",
    [
        pytest.param([[RETRIEVE], []], id="alone"),
        pytest.param([[RETRIEVE, "Bash", "Read"], ["Read"]], id="before-client-tools"),
        pytest.param([["Bash", RETRIEVE], ["Bash"]], id="after-a-client-tool"),
        pytest.param([[RETRIEVE, "Bash"], [RETRIEVE, "Read"], ["Bash"]], id="two-rounds"),
    ],
)
def test_a_retrieval_continues_from_the_reply_that_called_it(
    marker: str, replies: list[list[str]], stream: bool
) -> None:
    api = _ThreadApi(marker, *replies, [])
    with _proxy_before(api) as client:
        reply = _send(client, STORED_REPLY, f"see <<ccr:{marker}>>", stream=stream, tools=TOOLS)
        follow_ups = api.sent[1:]
        _send(client, reply["id"], _results(reply) or "go on", stream=stream, tools=TOOLS)

    assert api.refused == []
    assert _called(reply) == replies[-1]
    assert [body["thread"]["previous_message_id"] for body in follow_ups] == [
        f"msg_{number}" for number in range(1, len(replies))
    ]
    for calls, body in zip(replies, follow_ups, strict=False):
        [message] = body["messages"]
        served = {block["tool_use_id"].split("_", 2)[2]: block for block in message["content"]}
        assert ORIGINAL in served.pop(RETRIEVE)["content"]
        assert sorted(served) == sorted(name for name in calls if name != RETRIEVE)
        assert all(block["is_error"] for block in served.values())


def test_a_request_that_leaves_out_tools_keeps_leaving_them_out(marker: str) -> None:
    """The thread holds the tools, and an empty list would replace them."""
    api = _ThreadApi(marker, [RETRIEVE], [])
    with _proxy_before(api) as client:
        reply = _send(client, STORED_REPLY, "what was the error?")

    assert api.refused == []
    assert _called(reply) == []
    assert "tools" not in api.sent[1]


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "json"])
def test_a_memory_call_continues_from_the_reply_that_made_it(marker: str, stream: bool) -> None:
    api = _ThreadApi(marker, [MEMORY], ["Bash"], [])
    with _proxy_before(api) as client:
        client.app.state.proxy.memory_handler = _MemoryHandler()
        reply = _send(client, STORED_REPLY, "remember this", stream=stream, tools=TOOLS)
        _send(client, reply["id"], _results(reply), stream=True, tools=TOOLS)

    assert api.refused == []
    assert _called(reply) == ["Bash"]
    assert [body["thread"]["previous_message_id"] for body in api.sent] == [
        STORED_REPLY,
        "msg_1",
        "msg_2",
    ]


@pytest.mark.parametrize("fields", [{}, {"thread": {"type": "create"}}], ids=["continue", "create"])
@pytest.mark.parametrize(
    "replies",
    [
        pytest.param([[RETRIEVE], ["Bash"]], id="retrieval"),
        pytest.param([[RETRIEVE, "Bash"], ["Bash"]], id="retrieval-and-client-tool"),
        pytest.param([[MEMORY], [RETRIEVE], ["Bash"]], id="two-rounds"),
    ],
)
def test_the_client_goes_on_after_a_follow_up_inside_its_stream(
    marker: str, replies: list[list[str]], fields: dict[str, Any]
) -> None:
    """The stream has shown the first reply's ID before the model calls a tool.

    A marker from an earlier turn keeps the turn streaming, so the first turn
    here only introduces it.
    """
    api = _ThreadApi(marker, [], *replies, [])
    question = f"see <<ccr:{marker}>>"
    with _proxy_before(api) as client:
        client.app.state.proxy.memory_handler = _MemoryHandler()
        first = _send(client, STORED_REPLY, question, stream=True, tools=TOOLS)
        reply = _send(client, first["id"], question, stream=True, tools=TOOLS, **fields)
        _send(client, reply["id"], _results(reply), stream=True, tools=TOOLS)

    assert api.refused == []
    assert _called(reply) == ["Bash"]
    assert reply["id"] == "msg_2"
    assert api.sent[-1]["thread"]["previous_message_id"] == f"msg_{len(replies) + 1}"


def test_the_client_goes_on_after_a_follow_up_over_the_buffer_cap(
    marker: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the cap the proxy does not keep the reply, but still needs its ID."""
    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 4096)
    api = _ThreadApi(marker, [MEMORY], [], [])
    api.texts[2] = "x" * 4096
    with _proxy_before(api) as client:
        client.app.state.proxy.memory_handler = _MemoryHandler()
        reply = _send(client, STORED_REPLY, "remember this", stream=True, tools=TOOLS)
        _send(client, reply["id"], "go on", stream=True, tools=TOOLS)

    assert api.refused == []
    assert reply["id"] == "msg_1"
    assert api.sent[-1]["thread"]["previous_message_id"] == "msg_2"


@pytest.mark.parametrize(
    ("replies", "texts"),
    [
        pytest.param([[MEMORY], [MEMORY]], {2: "x" * 4096}, id="over-the-buffer-cap"),
        pytest.param([[MEMORY], [MEMORY, "Bash"]], {}, id="beside-a-client-tool"),
        pytest.param([[MEMORY]] * 5, {}, id="round-limit"),
    ],
)
def test_a_follow_up_that_leaves_a_call_open_is_not_remembered(
    marker: str,
    monkeypatch: pytest.MonkeyPatch,
    replies: list[list[str]],
    texts: dict[int, str],
) -> None:
    """The client can't answer a call it never saw.

    With the old ID it gets ``thread_already_continued``, and clients answer
    that with the whole conversation.
    """
    monkeypatch.setattr(helpers, "MAX_SSE_BUFFER_SIZE", 4096)
    api = _ThreadApi(marker, *replies)
    api.texts = texts
    with _proxy_before(api) as client:
        client.app.state.proxy.memory_handler = _MemoryHandler()
        reply = _send(client, STORED_REPLY, "remember this", stream=True, tools=TOOLS)
        _post(client, reply["id"], _results(reply) or "go on", stream=True, tools=TOOLS)

    assert len(api.sent) == len(replies) + 1
    assert api.refused == ["thread_already_continued"]


def test_another_login_does_not_get_the_latest_reply(marker: str) -> None:
    api = _ThreadApi(marker, [MEMORY], ["Bash"])
    with _proxy_before(api) as client:
        client.app.state.proxy.memory_handler = _MemoryHandler()
        reply = _send(client, STORED_REPLY, "remember this", stream=True, tools=TOOLS)
        _post(client, reply["id"], _results(reply), key="other-key", stream=True, tools=TOOLS)

    assert api.sent[-1]["thread"]["previous_message_id"] == reply["id"]


def test_a_request_with_a_null_thread_goes_out_as_it_is(marker: str) -> None:
    api = _ThreadApi(marker, [])
    with _proxy_before(api) as client:
        _send(client, STORED_REPLY, "hello", thread=None)

    assert api.sent[0]["thread"] is None


def test_only_the_last_turns_are_remembered() -> None:
    login = {"x-api-key": "test-key"}
    latest_replies = LatestReplies()
    for number in range(LatestReplies.MAX_TURNS + 1):
        latest_replies.remember(login, f"msg_{number}", f"msg_{number}_later")

    oldest, next_oldest = (
        {"thread": {"type": "continue", "previous_message_id": f"msg_{number}"}}
        for number in range(2)
    )
    assert not latest_replies.apply(login, oldest)
    assert latest_replies.apply(login, next_oldest)
    assert oldest["thread"]["previous_message_id"] == "msg_0"
    assert next_oldest["thread"]["previous_message_id"] == "msg_1_later"


def test_each_call_of_a_turn_hook_continues_from_the_latest_reply(marker: str) -> None:
    api = _ThreadApi(marker, [LOOKUP], [LOOKUP], ["Bash"])
    register_turn_hook(_LookupHook())
    try:
        with _proxy_before(api) as client:
            reply = _send(client, STORED_REPLY, "look it up", tools=TOOLS)
    finally:
        clear_turn_hooks()

    assert api.refused == []
    assert _called(reply) == ["Bash"]
    assert [body["thread"]["previous_message_id"] for body in api.sent] == [
        STORED_REPLY,
        "msg_1",
        "msg_2",
    ]


QUESTION = {"role": "user", "content": "q"}
CALL = {"type": "tool_use", "id": "toolu_1", "name": RETRIEVE, "input": {}}
RESULT = {"type": "tool_result", "tool_use_id": "toolu_1", "content": "text"}
REPLY = {"id": "msg_1", "content": [CALL]}
CONTINUE = {"type": "continue", "previous_message_id": STORED_REPLY}
ANSWERED = [
    QUESTION,
    {"role": "assistant", "content": [CALL]},
    {"role": "user", "content": [RESULT]},
]


@pytest.mark.parametrize(
    ("thread", "messages"),
    [
        pytest.param(None, ANSWERED, id="no-thread"),
        pytest.param({"type": "create"}, ANSWERED, id="new-thread"),
        pytest.param("continue", ANSWERED, id="malformed-thread"),
        pytest.param(CONTINUE, [QUESTION, QUESTION], id="hook-asks-again"),
        pytest.param(
            CONTINUE,
            [QUESTION, {"role": "assistant", "content": "rewritten"}, QUESTION],
            id="hook-rewrote-the-reply",
        ),
    ],
)
def test_any_other_follow_up_sends_its_messages_as_they_are(
    thread: Any, messages: list[dict[str, Any]]
) -> None:
    body = {"model": "claude-test", "messages": [QUESTION], "thread": thread}
    assert build_continuation_body(body, messages, REPLY) == {**body, "messages": messages}


def test_an_unrun_call_is_answered_before_a_plain_text_message() -> None:
    body = {"messages": [QUESTION], "thread": CONTINUE}
    messages = [QUESTION, {"role": "assistant", "content": []}, QUESTION]

    follow_up = build_continuation_body(body, messages, REPLY)

    [message] = follow_up["messages"]
    assert [block["type"] for block in message["content"]] == ["tool_result", "text"]
    assert message["content"][0]["tool_use_id"] == "toolu_1"
    assert body["thread"] is CONTINUE and messages[-1] is QUESTION
