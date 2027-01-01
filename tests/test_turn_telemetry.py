"""Per-turn beacon telemetry, from a request on the wire to the session event.

The proxy tests run the real app against a scripted provider and read the
event the beacon would send, so they cover the whole path: the handler hooks,
the Rust reader behind ``headroom._core.turn_features``, the fold into the
session, and the wire encoding.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy import turn_telemetry  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402
from headroom.telemetry import session as S  # noqa: E402
from headroom.telemetry import turns as T  # noqa: E402
from tests.test_beacon_gzip import _Recorder  # noqa: E402

# Lower case and unlike anything Headroom writes, so one case-folded search of
# the wire finds it however it was carried.
CANARY = "zq7canary"

ANTHROPIC = {"x-api-key": f"sk-ant-{CANARY}key", "anthropic-version": "2023-06-01"}
OPENAI = {"authorization": f"Bearer sk-{CANARY}key"}


def job_log(lines: int = 3000) -> str:
    """A long, regular tool result with a few errors in it: one the proxy folds."""
    return "\n".join(
        f"2026-11-30T10:{n // 60 % 60:02d}:{n % 60:02d}Z "
        + (
            f"ERROR worker-{n % 7} batch {n} failed in /srv/{CANARY}logs: timeout after 30s"
            if n % 97 == 0
            else f"INFO worker-{n % 7} processed batch {n} in {20 + n % 13}ms"
        )
        for n in range(1, lines + 1)
    )


def tool_use(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def tool_result(call_id: str, content: Any) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


class Provider:
    """A scripted model API behind the proxy. Keeps every body it was sent."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self._replies: list[list[dict[str, Any]]] = []
        # Cached tokens the next Anthropic replies report as read.
        self.cache_read = 2_000

    def will_reply(self, *content: dict[str, Any]) -> None:
        """Queue the content of the next Anthropic reply."""
        self._replies.append(list(content))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        # A real provider takes far longer to answer than the request takes to
        # read. This one answers at once, so it waits for the reader instead.
        turn_telemetry.drain()
        body = json.loads(request.content)
        self.sent.append(body)
        path = request.url.path
        if path.endswith("/chat/completions"):
            return httpx.Response(200, json=self._chat_completion(body))
        if path.endswith("/responses"):
            return httpx.Response(200, json=self._response(body))
        text = {"type": "text", "text": f"{CANARY}completion"}
        content = self._replies.pop(0) if self._replies else [text]
        message = {
            "id": f"msg_{CANARY}response",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": content,
            "stop_reason": "tool_use"
            if any(b["type"] == "tool_use" for b in content)
            else "end_turn",
            "stop_sequence": None,
            "usage": {
                "input_tokens": 12,
                "cache_read_input_tokens": self.cache_read,
                "cache_creation_input_tokens": 300,
                "output_tokens": 40,
            },
        }
        if body.get("stream"):
            return httpx.Response(
                200, content=_sse(message), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=message)

    @staticmethod
    def _chat_completion(body: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{CANARY}",
            "object": "chat.completion",
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"{CANARY}completion"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 40,
                "total_tokens": 940,
                "prompt_tokens_details": {"cached_tokens": 512},
            },
        }

    @staticmethod
    def _response(body: dict[str, Any]) -> dict[str, Any]:
        text = {"type": "output_text", "text": f"{CANARY}completion"}
        return {
            "id": f"resp_{CANARY}",
            "object": "response",
            "status": "completed",
            "model": body["model"],
            "output": [{"type": "message", "role": "assistant", "content": [text]}],
            "usage": {
                "input_tokens": 900,
                "output_tokens": 40,
                "total_tokens": 940,
                "input_tokens_details": {"cached_tokens": 512},
            },
        }


def _sse(message: dict[str, Any]) -> bytes:
    """An Anthropic message as the event stream a streaming client reads."""
    start = {**message, "content": [], "stop_reason": None}
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": start})
    ]
    for index, block in enumerate(message["content"]):
        if block["type"] == "text":
            opening = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block["text"]}
        else:
            opening = {**block, "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        start_event = {"type": "content_block_start", "index": index, "content_block": opening}
        events += [
            ("content_block_start", start_event),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": index}),
        ]
    events += [
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                "usage": {"output_tokens": message["usage"]["output_tokens"]},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode()


@pytest.fixture
def beacon(monkeypatch):
    """The beacon on, with nothing left over from another test.

    The endpoint is a closed loopback port: a test that reads the event takes
    it from the aggregator, and nothing can reach the real collector.
    """
    from headroom.cache.backends import InMemoryBackend
    from headroom.cache.compression_store import get_compression_store, reset_compression_store

    monkeypatch.setenv("HEADROOM_BEACON", "on")
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    monkeypatch.setenv("HEADROOM_TELEMETRY_ENDPOINT", "http://127.0.0.1:9/v1/logs")
    monkeypatch.setattr(S, "_aggregator", None)
    T.reset_conversations()
    reset_compression_store()
    get_compression_store(backend=InMemoryBackend())
    yield
    turn_telemetry.drain()
    T.reset_conversations()
    reset_compression_store()


@pytest.fixture
def sink(beacon, monkeypatch):
    """A loopback collector the beacon posts to. Yields the bodies it received."""
    server = HTTPServer(("127.0.0.1", 0), _Recorder)
    server.box = {"events": [], "encodings": [], "wire_bytes": [], "refused": 0, "over": 0}  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    monkeypatch.setenv("HEADROOM_TELEMETRY_ENDPOINT", f"http://{host!s}:{port}/v1/logs")
    yield server.box["events"]  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()


def proxy(provider: Provider) -> TestClient:
    """The real proxy, compressing, with `provider` as every upstream."""
    app = create_app(
        ProxyConfig(
            optimize=True,
            mode="token",
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
            image_optimize=False,
            ccr_context_tracking=False,
        )
    )
    app.state.proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    return TestClient(app)


def session_event() -> dict[str, Any]:
    """Close the live beacon session and return the event it would send."""
    rows: list[dict[str, Any]] = []
    S.get_session_aggregator().flush_all(emit=rows.append)
    return rows[-1]


# ---------------------------------------------------------------------------
# privacy
# ---------------------------------------------------------------------------


def test_nothing_from_a_request_reaches_the_beacon(sink):
    """The canary: every place a request can carry text, a path, a name or an
    id carries one here, through all four wired paths, and none may be on the
    wire. The event must still describe all four turns, so an empty payload
    cannot pass."""
    provider = Provider()
    client = proxy(provider)
    home = f"/home/{CANARY}user"
    custom = f"{CANARY}_tool"
    mcp = f"mcp__{CANARY}srv__lookup"
    schema = {"type": "object", "properties": {f"{CANARY}_prop": {"type": "string"}}}
    conversation = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 256,
        "metadata": {"user_id": f"user_{CANARY}meta_account__session_{CANARY}"},
        "system": [
            {
                "type": "text",
                "text": f"You are {CANARY}system. cwd: {home}/project",
                # A lifetime the reader does not know must come out as `other`.
                "cache_control": {"type": "ephemeral", "ttl": f"{CANARY}ttl"},
            }
        ],
        "tools": [
            {"name": custom, "description": f"{CANARY}description", "input_schema": schema},
            {"name": mcp, "description": f"{CANARY}description", "input_schema": schema},
        ],
        "messages": [
            {"role": "user", "content": f"Fix {CANARY}prompt in {home}/app.py"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": f"{CANARY}thinking",
                        "signature": f"{CANARY}signature",
                    },
                    {"type": "text", "text": f"{CANARY}assistant"},
                    tool_use(f"toolu_{CANARY}1", "Read", file_path=f"{home}/app.py"),
                    tool_use(
                        f"toolu_{CANARY}2",
                        "Bash",
                        command=f"curl https://{CANARY}host.example/v1?token={CANARY}secret",
                    ),
                    tool_use(f"toolu_{CANARY}3", mcp, query=f"{CANARY}query"),
                    tool_use(f"toolu_{CANARY}4", custom, **{f"{CANARY}_prop": f"{CANARY}value"}),
                ],
            },
            {
                "role": "user",
                "content": [
                    tool_result(f"toolu_{CANARY}1", f"def {CANARY}function(): pass"),
                    tool_result(f"toolu_{CANARY}2", [{"type": "text", "text": f"{CANARY}output"}]),
                    tool_result(f"toolu_{CANARY}3", job_log()),
                    tool_result(f"toolu_{CANARY}4", f"{CANARY}result"),
                ],
            },
        ],
    }
    function = {"name": custom, "description": f"{CANARY}description", "parameters": schema}
    chat = {
        "model": "gpt-4o",
        "user": f"{CANARY}enduser",
        "tools": [{"type": "function", "function": function}],
        "messages": [
            {"role": "system", "content": f"{CANARY}system"},
            {"role": "user", "content": f"{CANARY}prompt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{CANARY}1",
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": f'{{"command": "cat {home}/.env"}}',
                        },
                    },
                    {
                        "id": f"call_{CANARY}2",
                        "type": "function",
                        "function": {
                            "name": custom,
                            "arguments": f'{{"url": "https://{CANARY}host.example"}}',
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": f"call_{CANARY}1", "content": f"KEY={CANARY}secret"},
            {"role": "tool", "tool_call_id": f"call_{CANARY}2", "content": job_log()},
        ],
    }
    responses = {
        "model": "gpt-4o",
        "instructions": f"{CANARY}instructions",
        "prompt_cache_key": f"{CANARY}cachekey",
        "metadata": {"ticket": f"{CANARY}ticket"},
        "tools": [{"type": "function", **function}],
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": f"{CANARY}prompt"}]},
            {
                "type": "reasoning",
                "id": f"rs_{CANARY}",
                "summary": [{"type": "summary_text", "text": f"{CANARY}summary"}],
                "encrypted_content": f"{CANARY}encrypted",
            },
            {
                "type": "function_call",
                "call_id": f"call_{CANARY}3",
                "name": custom,
                "arguments": f'{{"path": "{home}/notes.md"}}',
            },
            {"type": "function_call_output", "call_id": f"call_{CANARY}3", "output": job_log()},
        ],
    }
    agent = {"user-agent": f"claude-cli/2.1.0 (external, cli) {CANARY}agent"}
    request_id = {"x-request-id": f"{CANARY}requestid"}
    for path, headers, body in (
        ("/v1/messages", {**ANTHROPIC, **agent, **request_id}, conversation),
        ("/v1/messages", {**ANTHROPIC, **agent}, {**conversation, "stream": True}),
        ("/v1/chat/completions", {**OPENAI, **request_id}, chat),
        ("/v1/responses", OPENAI, responses),
    ):
        response = client.post(path, headers=headers, json=body)
        assert response.status_code == 200, response.text
        assert CANARY in response.text, "the provider's reply did not come back"
    assert CANARY in json.dumps(provider.sent[0]), "the request was not forwarded"

    built: list[dict[str, Any]] = []

    def post(payload: dict[str, Any]) -> None:
        built.append(payload)
        S._post_blocking(payload)

    S.get_session_aggregator().flush_all(emit=post)

    turns = built[-1]["turns"]
    assert (turns["n"], turns["dropped"], turns["compared"]) == (4, 0, 4)
    assert turns["markers_emitted"] >= 1, "no canary-bearing result was folded"
    assert {row["tool"] for row in turns["tools"]} == {"read", "bash", "mcp", "other"}
    assert len(turns["rows"]["data"]) == 4

    assert len(sink) == 1, "the event did not reach the collector"
    wire = json.dumps(sink).lower()
    assert '"turns"' in wire
    assert CANARY not in wire


@pytest.mark.parametrize("switch", ["HEADROOM_BEACON=off", "DO_NOT_TRACK=1", "HEADROOM_OFFLINE=1"])
def test_every_beacon_switch_stops_turn_capture(beacon, monkeypatch, switch):
    name, _, value = switch.partition("=")
    monkeypatch.setenv(name, value)

    tags: dict[str, Any] = {}
    turn_telemetry.begin_turn(tags, dialect="anthropic", inbound=b"{}", model="claude-sonnet-4-6")
    assert tags == {}, "a request was captured with the beacon switched off"

    body = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert proxy(Provider()).post("/v1/messages", headers=ANTHROPIC, json=body).status_code == 200
    assert S._aggregator is None, "an outcome was buffered with the beacon switched off"


# ---------------------------------------------------------------------------
# what a conversation reports
# ---------------------------------------------------------------------------


def test_a_conversation_reports_parallel_calls_a_fold_and_its_late_retrievals(beacon):
    """Six turns of one agent conversation:

    1  a prompt                       the model asks for three tools at once
    2  three results, one large       the proxy folds the large one behind a marker
    3  one result
    4  one result                     the model retrieves the fold through the
                                      client's own MCP server, and greps
    5  the two results                the model retrieves again through the
                                      proxy's tool, and globs: the proxy serves
                                      it and the model re-issues the glob
    6  one result                     done
    """
    provider = Provider()
    client = proxy(provider)
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Why did the nightly job fail?"}]

    def turn(*reply: dict[str, Any]) -> None:
        """Send the conversation so far; append what the client saw come back."""
        provider.will_reply(*reply)
        body = {"model": "claude-sonnet-4-6", "max_tokens": 256, "messages": messages}
        response = client.post("/v1/messages", headers=ANTHROPIC, json=body)
        assert response.status_code == 200, response.text
        messages.append({"role": "assistant", "content": response.json()["content"]})

    def results(*contents: str) -> None:
        calls = [b for b in messages[-1]["content"] if b["type"] == "tool_use"]
        assert len(calls) == len(contents)
        messages.append(
            {
                "role": "user",
                "content": [
                    tool_result(c["id"], text) for c, text in zip(calls, contents, strict=True)
                ],
            }
        )

    turn(
        tool_use("t1", "Read", file_path="/repo/ci.yml"),
        tool_use("t2", "Bash", command="git log -3"),
        tool_use("t3", "mcp__ci__get_job_log", job="nightly"),
    )
    results("jobs:\n  nightly:\n    runs-on: linux", "abc123 fix retry", job_log())
    turn(tool_use("t4", "Edit", file_path="/repo/ci.yml", old_string="a", new_string="b"))
    marker = re.search(r"hash=([a-f0-9]{24})", json.dumps(provider.sent[-1]))
    assert marker, "the proxy did not fold the job log behind a marker"
    results("edited")
    turn(tool_use("t5", "Read", file_path="/repo/retry.py"))
    results("def retry(): ...")
    turn(
        tool_use("t6", "mcp__headroom__headroom_retrieve", hash=marker.group(1)),
        tool_use("t7", "Grep", pattern="timeout"),
    )
    results("(the original log)", "retry.py:8: timeout = 30")
    # The proxy answers the retrieval itself and asks the model again.
    provider.will_reply(
        tool_use("t8", "headroom_retrieve", hash=marker.group(1)),
        tool_use("t9", "Glob", pattern="**/*.yml"),
    )
    turn(tool_use("t9", "Glob", pattern="**/*.yml"))
    assert [b["name"] for b in messages[-1]["content"]] == ["Glob"]
    results("ci.yml")
    turn({"type": "text", "text": "The nightly job timed out; the retry is fixed."})

    event = session_event()
    turns = event["turns"]
    assert (turns["n"], turns["dropped"], turns["compared"]) == (6, 0, 6)
    # The marker's hash matched the retrievals to their fold. It stays here.
    assert marker.group(1) not in json.dumps(event)

    # Parallelism: tool calls in the assistant turn each request answers.
    assert turns["hist"]["tool_calls"] == {
        "edges": [1, 2, 3, 4, 6, 8, 16],
        "counts": [1, 3, 1, 1, 0, 0, 0, 0],
    }
    assert {row["tool"]: row["n"] for row in turns["tools"]} == {
        "read": 2,
        "bash": 1,
        "mcp": 1,
        "edit": 1,
        "retrieve": 1,
        "grep": 1,
        "glob": 1,
    }

    # Compression: eight new tool results, one of them cut behind a marker.
    folds = {row["class"]: row for row in turns["folds"]}
    assert sum(row["n"] for row in folds.values()) == 8
    cut = folds["lossy_retrievable"]
    assert cut["n"] == 1 and cut["tokens_out"] * 10 < cut["tokens_in"]
    assert turns["markers_emitted"] == 1

    # Retrieval: the marker went out on turn 2. The client ran the first
    # retrieval for the response to turn 4, two turns later; the proxy served
    # the second on turn 5, three turns later. Each rode with one other call.
    assert turns["retrieval"] == {
        "n": 2,
        "client": 1,
        "server": 1,
        "lag_edges": [1, 2, 3, 5, 9, 17, 33],
        "by": [
            {
                "class": "lossy_retrievable",
                "n": 2,
                "rode_along": 2,
                "lag_unknown": 0,
                "lag": [0, 0, 1, 1, 0, 0, 0, 0],
            }
        ],
    }
    assert turns["stop"] == [{"reason": "end_turn", "n": 1}, {"reason": "tool_use", "n": 5}]

    # One sampled row per turn, and the retrieval turn sampled a second time.
    rows = turns["rows"]
    fields = rows["fields"].split(".")
    assert (rows["seen"], len(rows["data"]), rows["retrieval_seen"]) == (6, 6, 1)
    retrieval = dict(zip(fields, map(int, rows["retrieval_data"][0].split(".")), strict=True))
    assert retrieval["family"] == T.MODEL_FAMILIES.index("sonnet")
    assert (retrieval["tool_calls"], retrieval["new_results"]) == (2, 2)
    assert (retrieval["retrievals"], retrieval["others"], retrieval["lag"]) == (2, 1, 2)
    assert retrieval["fold"] == T.FOLD_CLASSES.index("lossy_retrievable")
    assert retrieval["flags"] == T.FLAG_COMPARED | T.FLAG_SERVER_RETRIEVAL | T.FLAG_LAG_KNOWN
    assert all(re.fullmatch(r"\d{1,3}(\.\d{1,3})*", row) for row in rows["data"])


def test_a_request_survives_a_body_the_reader_rejects(beacon, monkeypatch, caplog):
    """Telemetry never costs a request: the turn is counted as dropped. And a
    parser's message quotes what it choked on, so it is not what gets logged."""
    import headroom._core as core

    def reject(inbound: bytes, outbound: bytes, dialect: str) -> dict[str, Any]:
        raise ValueError(f'invalid type: string "{CANARY}", expected a request')

    monkeypatch.setattr(core, "turn_features", reject)
    headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
    body = {
        "model": "claude-sonnet-4-6",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with caplog.at_level(logging.DEBUG, logger="headroom.proxy.turn_telemetry"):
        response = proxy(Provider()).post("/v1/messages", headers=headers, json=body)
        event = session_event()

    assert response.status_code == 200, response.text
    assert event["session"]["turns"] == 1
    assert (event["turns"]["n"], event["turns"]["dropped"]) == (0, 1)
    assert "request body not read (ValueError)" in caplog.text
    assert CANARY not in caplog.text.lower()


def _begin(body: bytes = b'{"messages": []}', **kwargs: Any) -> turn_telemetry.TurnCapture:
    tags: dict[str, Any] = {}
    turn_telemetry.begin_turn(tags, dialect="anthropic", inbound=body, model="m", **kwargs)
    return tags[T.TURN_TAG]


def test_a_request_nothing_was_forwarded_for_is_skipped_not_dropped(beacon, monkeypatch):
    """A response-cache hit or a translated backend sends no body through the
    forwarder, and a body past the read limit is not read. Neither is a
    failure to describe a turn, which is what `dropped` counts."""
    never_forwarded = _begin()
    read = _begin()
    read.note_forwarded_body(b'{"messages": []}')
    monkeypatch.setattr(turn_telemetry, "COMPRESSION_BODY_MAX_BYTES", 8)
    oversized = _begin()
    oversized.note_forwarded_body(b'{"messages": []}')
    turn_telemetry.drain()

    assert (never_forwarded.skipped, oversized.skipped, read.skipped) == (True, True, False)
    assert never_forwarded.observation(()) is None and read.observation(()) is not None


def test_queued_reads_are_bounded_by_the_bytes_they_hold(beacon, monkeypatch):
    """Eight queued reads of 16 MB bodies would pin a quarter of a gigabyte
    behind a stalled reader. The bytes are budgeted, not only the jobs."""
    import headroom._core as core

    release = threading.Event()
    real = core.turn_features

    def stalled(inbound: bytes, outbound: bytes, dialect: str) -> dict[str, Any]:
        release.wait(5)
        return real(inbound, outbound, dialect)

    monkeypatch.setattr(core, "turn_features", stalled)
    body = b'{"messages": [' + b" " * 1000 + b"]}"
    monkeypatch.setattr(turn_telemetry, "MAX_PENDING_BYTES", 2 * len(body))
    captures = [_begin(body) for _ in range(4)]
    for capture in captures:
        capture.note_forwarded_body(body)
    release.set()
    turn_telemetry.drain()

    described = [capture.observation(()) is not None for capture in captures]
    assert described == [True, True, False, False]
    assert not any(capture.skipped for capture in captures)


def test_retrievals_served_in_one_request_are_kept_to_a_bound(beacon):
    capture = _begin()
    for index in range(500):
        capture.note_server_retrieval(f"{index:024x}", 0)
    capture.note_forwarded_body(b'{"messages": []}')
    turn_telemetry.drain()

    assert len(capture.observation(()).server_retrievals) == turn_telemetry.MAX_SERVER_RETRIEVALS


def test_a_responses_turn_keeps_its_conversation_when_no_savings_are_booked(beacon):
    """The outcome names a conversation only for a turn whose savings are
    booked against one. A short turn that changes nothing still belongs to
    its conversation, or its idle gap and retrieval lag are lost."""
    client = proxy(Provider())
    body = {"model": "gpt-4o", "input": [{"role": "user", "content": "hi"}]}
    for _ in range(2):
        response = client.post(
            "/v1/responses", headers={**OPENAI, "session_id": "thread-1"}, json=body
        )
        assert response.status_code == 200, response.text

    gap = session_event()["turns"]["gap"]
    assert sum(gap["hits"]) + sum(gap["misses"]) == 1


@pytest.mark.parametrize(("second", "first_turns", "gaps"), [("alpha", 1, 1), ("beta", 2, 0)])
def test_a_responses_conversation_id_is_scoped_to_its_tenant(beacon, second, first_turns, gaps):
    """Two tenants may name their conversations alike: neither one's turn is
    timed or compared against the other's."""
    client = proxy(Provider())
    body = {"model": "gpt-4o", "input": [{"role": "user", "content": "hi"}]}
    for tenant in ("alpha", second):
        headers = {**OPENAI, "session_id": "thread-1", "X-Headroom-Tenant-ID": tenant}
        response = client.post("/v1/responses", headers=headers, json=body)
        assert response.status_code == 200, response.text

    turns = session_event()["turns"]
    assert turns["n"] == 2
    assert turns["cold"] == [{"event": "first_turn", "n": first_turns}]
    assert sum(turns["gap"]["hits"]) + sum(turns["gap"]["misses"]) == gaps


def test_an_unread_responses_turn_still_moves_its_tenants_conversation(beacon, monkeypatch):
    """A turn the reader drops falls back to the outcome's savings key. Scoped
    to the tenant like a read turn's name, it moves the same conversation's
    idle clock: the turn one second after it is a one-second gap."""
    client = proxy(Provider())
    clock = time.time
    ahead = [0.0]
    monkeypatch.setattr(time, "time", lambda: clock() + ahead[0])
    headers = {**OPENAI, "session_id": "thread-1", "X-Headroom-Tenant-ID": "alpha"}
    body = {
        "model": "gpt-4o",
        "input": [
            {"role": "user", "content": "check the job"},
            {"type": "function_call", "call_id": "call_1", "name": "logs", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": job_log()},
        ],
    }

    def ask(at: float) -> None:
        ahead[0] = at
        response = client.post("/v1/responses", headers=headers, json=body)
        assert response.status_code == 200, response.text

    ask(100.0)
    with monkeypatch.context() as full:
        full.setattr(turn_telemetry, "MAX_PENDING", 0)
        ask(180.0)
    ask(181.0)
    turns = session_event()["turns"]
    idle = [hit + miss for hit, miss in zip(turns["gap"]["hits"], turns["gap"]["misses"])]

    assert (turns["n"], turns["dropped"]) == (2, 1)
    assert idle[T.bucket(T.TURN_GAP_EDGES_S, 1.0)] == 1 and sum(idle) == 1, idle


class SlowProvider(Provider):
    """A provider that takes from the request's arrival to `last` on the
    shared clock `ahead` to answer. A streamed reply's first event leaves at
    `first`, its terminal event at `last`; a buffered reply leaves whole at
    `last`. `window` is None for an answer at once."""

    def __init__(self, ahead: list[float]) -> None:
        super().__init__()
        self.ahead = ahead
        self.window: tuple[float, float] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        window, self.window = self.window, None
        body = json.loads(request.content)
        if window is None or not body.get("stream"):
            response = super().__call__(request)
            if window is not None:
                self.ahead[0] = window[1]
            return response
        turn_telemetry.drain()
        self.sent.append(body)
        if request.url.path.endswith("/responses"):
            done = self._response(body)
            opening = {"type": "response.created", "response": {**done, "status": "in_progress"}}
            events = [
                f"event: response.created\ndata: {json.dumps(opening)}\n\n",
                "event: response.completed\ndata: "
                + json.dumps({"type": "response.completed", "response": done})
                + "\n\n",
            ]
        else:
            done = self._chat_completion(body)
            chunk = {"id": done["id"], "object": "chat.completion.chunk", "model": body["model"]}
            delta = {"index": 0, "delta": {"role": "assistant", "content": "ok"}}
            finish = {"index": 0, "delta": {}, "finish_reason": "stop"}
            events = [
                f"data: {json.dumps({**chunk, 'choices': [delta]})}\n\n",
                f"data: {json.dumps({**chunk, 'choices': [finish], 'usage': done['usage']})}"
                "\n\ndata: [DONE]\n\n",
            ]
        first, last = window
        ahead = self.ahead

        async def stream() -> Any:
            ahead[0] = first
            yield events[0].encode()
            ahead[0] = last
            yield events[1].encode()

        return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})


def _three_turns(monkeypatch, path: str, stream: bool, *, drop_middle: bool) -> list[int]:
    """Three compressed turns of one tenant's conversation, by the clock: the
    first at 0, the second arriving at 100 and taking until 180 with its first
    event at 101, the third at 181. Returns the idle-gap histogram."""
    ahead = [0.0]
    provider = SlowProvider(ahead)
    client = proxy(provider)
    clock = time.time
    monkeypatch.setattr(time, "time", lambda: clock() + ahead[0])
    headers = {**OPENAI, "session_id": "thread-1", "X-Headroom-Tenant-ID": "alpha"}
    if path == "/v1/responses":
        body: dict[str, Any] = {
            "model": "gpt-4o",
            "input": [
                {"role": "user", "content": "check the job"},
                {"type": "function_call", "call_id": "call_1", "name": "logs", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_1", "output": job_log()},
            ],
        }
    else:
        call = {"id": "call_1", "type": "function", "function": {"name": "logs", "arguments": "{}"}}
        body = {
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "check the job"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": job_log()},
            ],
        }

    def ask(at: float, streamed: bool = False) -> None:
        ahead[0] = at
        response = client.post(path, headers=headers, json={**body, "stream": streamed})
        assert response.status_code == 200, response.text
        response.read()

    ask(0.0)
    provider.window = (101.0, 180.0)
    with monkeypatch.context() as full:
        if drop_middle:
            full.setattr(turn_telemetry, "MAX_PENDING", 0)
        ask(100.0, stream)
    ask(181.0)
    turns = session_event()["turns"]
    assert (turns["n"], turns["dropped"]) == ((2, 1) if drop_middle else (3, 0)), turns
    return [hit + miss for hit, miss in zip(turns["gap"]["hits"], turns["gap"]["misses"])]


@pytest.mark.parametrize("stream", [True, False], ids=["streamed", "buffered"])
@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions"])
def test_a_dropped_read_moves_the_conversation_as_a_described_turn_would(
    beacon, monkeypatch, path, stream
):
    """A turn the reader drops falls back to the outcome's key and timings.
    It must move the conversation exactly as the same turn described would:
    the same conversation, and its idle clock set to when the provider
    refreshed the cache (the first event of a stream, the completion of a
    buffered reply). The third turn then sees the same gap either way."""
    dropped = _three_turns(monkeypatch, path, stream, drop_middle=True)
    S._aggregator = None
    T.reset_conversations()
    described = _three_turns(monkeypatch, path, stream, drop_middle=False)

    # Described, the second turn adds its own gap from the first.
    second = [0] * len(described)
    second[T.bucket(T.TURN_GAP_EDGES_S, 100.0)] = 1
    assert sum(dropped) == 1, dropped
    assert dropped == [d - s for d, s in zip(described, second)], (dropped, described)
    # A streamed reply's first event dates the refresh: 101, 80 s before the
    # third turn. A buffered one is dated by its completion at 180.
    idle = 80.0 if stream else 1.0
    assert dropped[T.bucket(T.TURN_GAP_EDGES_S, idle)] == 1, dropped


def test_the_capture_reports_the_cache_lifetime_the_forwarded_request_asks_for(beacon):
    def observed(dialect: str, body: dict[str, Any]) -> Any:
        tags: dict[str, Any] = {}
        raw = json.dumps(body).encode()
        turn_telemetry.begin_turn(tags, dialect=dialect, inbound=raw, model="m")
        tags[T.TURN_TAG].note_forwarded_body(raw, "https://api.anthropic.com/v1/messages")
        turn_telemetry.drain()
        return tags[T.TURN_TAG].observation(())

    def text(ttl: str | None) -> dict[str, Any]:
        control = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
        return {"type": "text", "text": "hi", "cache_control": control}

    def messages(*blocks: dict[str, Any]) -> dict[str, Any]:
        return {"system": "rules", "messages": [{"role": "user", "content": list(blocks)}]}

    hour = observed("anthropic", messages(text(None), text("1h")))
    five = observed("anthropic", messages(text(None)))
    none = observed("anthropic", {"messages": [{"role": "user", "content": "hi"}]})
    chat = observed("openai_chat", {"messages": [{"role": "user", "content": "hi"}]})

    assert (hour.ttl, hour.breakpoints, hour.endpoint) == ("1h", 2, "anthropic")
    assert (five.ttl, none.ttl, chat.ttl) == ("5m", "none", "implicit")
    assert hour.system_digest and hour.system_digest == five.system_digest
    assert (none.system_digest, hour.model) == (0, "m")


@pytest.mark.parametrize(
    ("url", "kind"),
    [
        ("https://api.anthropic.com/v1/messages", "anthropic"),
        ("https://bedrock-runtime.us-east-1.amazonaws.com/model/x/invoke", "bedrock"),
        ("https://us-central1-aiplatform.googleapis.com/v1/projects/p", "vertex"),
        ("https://aiplatform.googleapis.com/v1/projects/p", "vertex"),
        ("https://s3.us-east-1.amazonaws.com/bucket", "other"),
        ("https://generativelanguage.googleapis.com/v1beta/models", "other"),
        ("https://api.openai.com/v1/responses", "openai"),
        ("https://acme.openai.azure.com/openai/deployments/d", "azure"),
        (f"https://llm.{CANARY}.internal/v1/messages", "other"),
        ("https://notanthropic.com.evil.example/v1", "other"),
        ("", "other"),
    ],
)
def test_an_upstream_url_is_reduced_to_the_kind_of_endpoint(url, kind):
    """A gateway's host name can be a company's own. Only the kind is kept."""
    assert turn_telemetry.endpoint_kind(url) == kind


def test_the_capture_keeps_the_numbers_of_a_cache_attribution(beacon):
    from headroom.cache.prefix_tracker import MISS_UNKNOWN, CacheMissAttribution

    capture = _begin()
    capture.note_cache_attribution(
        CacheMissAttribution(
            is_miss=True,
            reason=MISS_UNKNOWN,
            cache_ttl_seconds=300,
            expected_cached_tokens=9_000,
        )
    )
    capture.note_forwarded_body(b'{"messages": []}')
    turn_telemetry.drain()
    seen = capture.observation(())

    assert (seen.cache_miss, seen.expected_cached, seen.cache_ttl_s) == ("unknown", 9_000, 300)


def test_a_conversation_reports_its_cache_lifetimes_and_what_was_read(beacon):
    """Through the real proxy: a one-hour and a five-minute breakpoint, the
    endpoint kind, and the share of the expected cache the provider read."""
    provider = Provider()
    client = proxy(provider)

    def ask(ttl: str, turns: int) -> None:
        control = {"type": "ephemeral", "ttl": ttl}
        messages: list[dict[str, Any]] = []
        for index in range(turns):
            messages.append(
                {"role": "user", "content": [{"type": "text", "text": f"question {ttl} {index}"}]}
            )
            body = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 64,
                "system": [
                    {"type": "text", "text": f"rules {ttl} " * 400, "cache_control": control}
                ],
                "messages": messages,
            }
            response = client.post("/v1/messages", headers=ANTHROPIC, json=body)
            assert response.status_code == 200, response.text
            messages.append({"role": "assistant", "content": response.json()["content"]})

    ask("1h", 3)
    ask("5m", 2)
    event = session_event()
    turns = event["turns"]

    assert turns["n"] == 5
    assert {row["ttl"]: row["n"] for row in turns["ttl"]} == {"1h": 3, "5m": 2}
    # The client's breakpoint on the system prompt, and the one the proxy
    # adds on the history: the forwarded request is what is described.
    assert turns["hist"]["breakpoints"]["counts"][2] == 5
    assert "hour" not in turns
    assert {row["event"]: row["n"] for row in turns["cold"]} == {"first_turn": 2}
    assert sum(turns["gap_ratio"]["hits"]) == 3, "every later turn has a lifetime and a gap"
    assert sum(turns["shared_gap"]["hits"]) == 3
    assert sum(turns["read_ratio"]["counts"]) >= 1, "no turn had an expected cache"
    assert len(turns["endpoint"]) == 1


def test_an_early_eviction_and_an_expiry_are_told_apart_through_the_proxy(beacon, monkeypatch):
    """Ten idle minutes, then a turn that reads nothing from the cache. For a
    conversation that asked for a one-hour cache that is an early eviction;
    for one that asked for five minutes it is the lifetime running out."""
    provider = Provider()
    client = proxy(provider)
    clock = time.time
    ahead = [0.0]
    monkeypatch.setattr(time, "time", lambda: clock() + ahead[0])

    def conversation(ttl: str) -> Any:
        control = {"type": "ephemeral", "ttl": ttl}
        system = [{"type": "text", "text": f"rules {ttl} " * 400, "cache_control": control}]
        messages: list[dict[str, Any]] = []

        def ask() -> None:
            messages.append({"role": "user", "content": [{"type": "text", "text": f"and {ttl}?"}]})
            body = {
                "model": "claude-sonnet-4-6",
                "max_tokens": 64,
                "system": system,
                "messages": messages,
            }
            response = client.post("/v1/messages", headers=ANTHROPIC, json=body)
            assert response.status_code == 200, response.text
            messages.append({"role": "assistant", "content": response.json()["content"]})

        return ask

    hour, five = conversation("1h"), conversation("5m")
    hour(), hour(), five(), five()
    ahead[0] = 600.0
    provider.cache_read = 0
    hour(), five()
    turns = session_event()["turns"]
    ratio = turns["gap_ratio"]

    assert turns["n"] == 6
    # 600 s is a sixth of an hour and twice five minutes.
    assert ratio["misses"] == [1, 0, 0, 0, 0, 1]
    assert ratio["early"] == [1, 0, 0, 0, 0, 0], "only the one-hour request was evicted early"
    assert ratio["hits"] == [2, 0, 0, 0, 0, 0]
    assert sum(turns["gap"]["misses"]) == 2


def test_a_conversation_that_switches_model_is_still_the_same_conversation(beacon):
    """The proxy keeps its cache tracker per model and system prompt. The turn
    after a switch must read as a switch, not as a new conversation."""
    client = proxy(Provider())
    messages: list[dict[str, Any]] = []
    for model in ("claude-sonnet-4-6", "claude-sonnet-4-6", "claude-opus-4-6"):
        messages.append({"role": "user", "content": [{"type": "text", "text": "next"}]})
        body = {"model": model, "max_tokens": 64, "system": "rules", "messages": messages}
        response = client.post("/v1/messages", headers=ANTHROPIC, json=body)
        assert response.status_code == 200, response.text
        messages.append({"role": "assistant", "content": response.json()["content"]})
    turns = session_event()["turns"]

    assert {row["event"]: row["n"] for row in turns["cold"]} == {
        "first_turn": 1,
        "model_switch": 1,
    }
    assert sum(turns["gap"]["hits"]) == 2


def test_cache_state_is_keyed_by_the_model_that_was_forwarded(beacon):
    """A router may send another model than the client asked for. The cache
    state and the family a sampled row names follow the one that was sent."""

    def observed(forwarded: dict[str, Any]) -> Any:
        tags: dict[str, Any] = {}
        asked = json.dumps({"model": "claude-sonnet-4-6", "messages": []}).encode()
        turn_telemetry.begin_turn(
            tags, dialect="anthropic", inbound=asked, model="claude-sonnet-4-6"
        )
        tags[T.TURN_TAG].note_forwarded_body(json.dumps(forwarded).encode())
        turn_telemetry.drain()
        return tags[T.TURN_TAG].observation(())

    routed = observed({"model": "claude-opus-4-6", "messages": []})
    unnamed = observed({"messages": []})

    assert (routed.model, routed.family) == ("claude-opus-4-6", "opus")
    # A body that names no model (the model is in the URL): what was asked.
    assert (unnamed.model, unnamed.family) == ("claude-sonnet-4-6", "sonnet")

    from tests.test_beacon_schema_v2 import emit, turn_outcome

    row = emit(turn_outcome(routed))["turns"]["rows"]["data"][0].split(".")
    assert T.MODEL_FAMILIES[int(row[T.ROW_FIELDS.index("family")])] == "opus"


def test_a_buffered_openai_chat_turn_gets_its_cache_attribution(beacon, monkeypatch):
    """The attribution used to run only for the TTL learner, off by default,
    so an OpenAI turn never knew how much cache to expect."""
    monkeypatch.delenv("HEADROOM_CACHE_TTL_LEARN", raising=False)
    seen: list[Any] = []
    note = turn_telemetry.TurnCapture.note_cache_attribution
    monkeypatch.setattr(
        turn_telemetry.TurnCapture,
        "note_cache_attribution",
        lambda self, attribution: (seen.append(attribution), note(self, attribution))[1],
    )
    client = proxy(Provider())
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    for _ in range(2):
        response = client.post("/v1/chat/completions", headers=OPENAI, json=body)
        assert response.status_code == 200, response.text

    assert len(seen) == 2
    assert session_event()["turns"]["n"] == 2


def test_a_conversation_is_named_by_tenant_and_every_block_of_its_first_message():
    from headroom.proxy.tenant_key import get_current_tenant_key, set_request_tenant_key

    def named(*blocks: Any) -> str:
        first = {"role": "user", "content": list(blocks)}
        later = {"role": "user", "content": "more"}
        tenant = get_current_tenant_key()
        return turn_telemetry.first_message_conversation({"messages": [first, later]}, tenant)

    def image(data: str) -> dict[str, Any]:
        return {"type": "image", "source": {"type": "base64", "data": data}}

    text = {"type": "text", "text": "hi"}
    assert named(image("aaaa")) != named(image("bbbb")), "attachments tell conversations apart"
    assert named(text) == named({**text, "cache_control": {"type": "ephemeral"}})
    assert named(text) == named({"text": "hi", "type": "text"})
    assert CANARY not in named({"type": "text", "text": CANARY})
    plain = named(text)
    set_request_tenant_key("another-tenant")
    try:
        assert named(text) != plain, "the same prompt under another tenant is another conversation"
    finally:
        set_request_tenant_key(None)


def test_naming_a_conversation_reads_a_bounded_part_of_a_large_attachment(monkeypatch):
    """It runs for every turn of the conversation, on the one telemetry
    thread: an eight-megabyte attachment must cost what a paragraph does."""
    import hashlib

    fed: list[int] = []
    real = hashlib.sha256

    class Counting:
        def __init__(self, data: bytes = b"") -> None:
            self._digest = real(data)
            fed.append(len(data))

        def update(self, data: bytes) -> None:
            fed.append(len(data))
            self._digest.update(data)

        def hexdigest(self) -> str:
            return self._digest.hexdigest()

    monkeypatch.setattr(turn_telemetry.hashlib, "sha256", Counting)

    def named(data: str, blocks: int = 1) -> str:
        image = {"type": "image", "source": {"type": "base64", "data": data}}
        first = {"role": "user", "content": [image] * blocks}
        return turn_telemetry.first_message_conversation({"messages": [first]}, "global")

    megabytes = "A" * (8 * 1024 * 1024)
    name = named(megabytes)

    assert sum(fed) < 16 * 1024, f"{sum(fed):,} bytes hashed for one attachment"
    assert name != named(megabytes + "A"), "a different length is a different attachment"
    assert name != named("B" + megabytes[1:]) and name != named(megabytes[:-1] + "B")
    fed.clear()
    named(megabytes, blocks=5_000)
    assert sum(fed) < 512 * 1024, f"{sum(fed):,} bytes hashed for 5,000 attachments"


def test_the_request_hook_never_names_the_conversation(beacon, monkeypatch):
    """Naming reads message content, so it belongs to the read job. The hooks
    a request runs through must not call it: not when the beacon is off, not
    when the capture is skipped, not when the reader's queue is full."""
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    raw = json.dumps(body).encode()
    calls: list[str] = []

    def name(arrived: Any) -> str:
        calls.append(threading.current_thread().name)
        return turn_telemetry.first_message_conversation(arrived, "tenant")

    def begin() -> dict[str, Any]:
        tags: dict[str, Any] = {}
        turn_telemetry.begin_turn(
            tags, dialect="anthropic", inbound=raw, model="m", conversation=name
        )
        return tags

    # The beacon is off: no capture at all.
    monkeypatch.setenv("HEADROOM_BEACON", "off")
    assert T.TURN_TAG not in begin()
    monkeypatch.setenv("HEADROOM_BEACON", "on")

    # The capture is skipped: no body is ever forwarded for it.
    skipped = begin()[T.TURN_TAG]
    turn_telemetry.drain()
    assert skipped.skipped and skipped.conversation is None

    # The reader's queue is full: the request is not read, so not named.
    monkeypatch.setattr(turn_telemetry, "MAX_PENDING", 0)
    unread = begin()[T.TURN_TAG]
    unread.note_forwarded_body(raw)
    turn_telemetry.drain()
    assert unread.observation(()) is None and unread.conversation is None
    monkeypatch.undo()
    assert calls == [], "the conversation was named for a request that was never read"

    # Read: named once, by the job, with the name the function gives.
    monkeypatch.setenv("HEADROOM_BEACON", "on")
    capture = begin()[T.TURN_TAG]
    assert calls == [], "begin_turn named the conversation on the request path"
    capture.note_forwarded_body(raw)
    turn_telemetry.drain()
    assert len(calls) == 1 and calls[0] != threading.current_thread().name
    assert capture.conversation == turn_telemetry.first_message_conversation(body, "tenant")


def test_the_proxy_names_a_conversation_only_on_the_telemetry_thread(beacon, monkeypatch):
    """Through the real handler: the name is worked out off the request path,
    and is the one the tenant and the first message give."""
    seen: list[tuple[str, str]] = []
    real = turn_telemetry.first_message_conversation

    def recording(body: Any, tenant: str) -> str:
        named = real(body, tenant)
        seen.append((threading.current_thread().name, named))
        return named

    monkeypatch.setattr(turn_telemetry, "first_message_conversation", recording)
    client = proxy(Provider())
    first = {"role": "user", "content": [{"type": "text", "text": "hello there"}]}
    body = {"model": "claude-sonnet-4-6", "max_tokens": 64, "messages": [first]}
    assert client.post("/v1/messages", headers=ANTHROPIC, json=body).status_code == 200
    turn_telemetry.drain()

    assert len(seen) == 1
    thread, named = seen[0]
    assert thread != threading.current_thread().name and "telemetry" in thread
    assert named == real({"messages": [first]}, "global")
    assert session_event()["turns"]["n"] == 1


def test_a_conversation_keeps_its_name_when_the_proxy_trims_its_opening_message(
    beacon, monkeypatch
):
    """The name comes from what the client sent, so a turn whose opening
    message the proxy trimmed before forwarding is still the same
    conversation."""
    names: list[str] = []
    real = turn_telemetry.first_message_conversation

    def recording(body: Any, tenant: str) -> str:
        names.append(real(body, tenant))
        return names[-1]

    monkeypatch.setattr(turn_telemetry, "first_message_conversation", recording)
    provider = Provider()
    client = proxy(provider)
    headers = {**ANTHROPIC, "x-headroom-keep-last-turns": "1"}
    messages: list[dict[str, Any]] = []
    for turn in range(3):
        if messages:
            messages.append({"role": "assistant", "content": f"answer {turn}"})
        messages.append({"role": "user", "content": f"question {turn}"})
        body = {"model": "claude-sonnet-4-6", "max_tokens": 64, "messages": messages}
        assert client.post("/v1/messages", headers=headers, json=body).status_code == 200
        turn_telemetry.drain()

    # The proxy did trim the opening message from what it forwarded.
    assert provider.sent[-1]["messages"][0] != messages[0]
    assert len(names) == 3 and len(set(names)) == 1


class _FinishesWhenFirstAsked:
    """A read that is still running the first time anyone asks, and finished
    from then on: the worker completing while the beacon folds the turn."""

    def __init__(self, future: Any) -> None:
        self._future = future
        self._asked = False

    def done(self) -> bool:
        asked, self._asked = self._asked, True
        return asked and bool(self._future.done())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._future, name)


def test_a_read_finishing_while_the_turn_is_folded_never_moves_it_to_another_conversation(
    beacon,
):
    """Two turns of one conversation, with no savings key on the outcome. The
    second turn's read finishes in the middle of the fold. It is either
    described under the conversation the read named, or dropped; never filed
    as the first turn of the conversation the outcome's fallback names."""
    first = {"role": "user", "content": "hello there"}
    bodies = [
        {"model": "claude-sonnet-4-6", "messages": [first]},
        {
            "model": "claude-sonnet-4-6",
            "messages": [first, {"role": "assistant", "content": "hi"}, first],
        },
    ]
    captures = []
    for body in bodies:
        raw = json.dumps(body).encode()
        capture = _begin(
            raw, conversation=lambda parsed: turn_telemetry.first_message_conversation(parsed, "t")
        )
        capture.note_forwarded_body(raw, "https://api.anthropic.com/v1/messages")
        captures.append(capture)
    turn_telemetry.drain()
    captures[1]._future = _FinishesWhenFirstAsked(captures[1]._future)

    for capture in captures:
        S.record_outcome(SimpleNamespace(tags={T.TURN_TAG: capture}))
    turns = session_event()["turns"]

    assert (turns["n"], turns["dropped"]) == (1, 1)
    assert {row["event"]: row["n"] for row in turns["cold"]} == {"first_turn": 1}


# ---------------------------------------------------------------------------
# the Worker's fixture
# ---------------------------------------------------------------------------


def test_the_workers_sample_event_has_the_turns_section_the_client_sends():
    """deploy/beacon/test-rollup.mjs proves the Worker stores every field of
    sample-event.json. That only covers `turns` while the sample has the
    fields this client sends, so a field added here has to be added there."""
    from headroom.cli.telemetry import _sample_payload

    def plain(value: dict[str, Any]) -> Any:
        if "kvlistValue" in value:
            return {kv["key"]: plain(kv["value"]) for kv in value["kvlistValue"]["values"]}
        if "arrayValue" in value:
            return [plain(item) for item in value["arrayValue"]["values"]]
        return next(iter(value.values()))

    def fields(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: fields(item) for key, item in value.items()}
        return [fields(value[0])] if isinstance(value, list) and value else type(value).__name__

    path = Path(__file__).resolve().parents[1] / "deploy/beacon/sample-event.json"
    record = json.loads(path.read_text())["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]
    sample = plain(record["body"])["turns"]
    sent = plain(S._any_value(_sample_payload()["turns"]))
    assert fields(sample) == fields(sent), (
        "deploy/beacon/sample-event.json is out of date: replace its `turns` entry with the "
        "one from `headroom telemetry --json` and teach deploy/beacon/worker.js the new field"
    )


# ---------------------------------------------------------------------------
# the doors that hold their capture themselves
# ---------------------------------------------------------------------------


def _codex_session(frames: list[dict[str, Any]], events: list[dict[str, Any]]) -> None:
    """Run the real WebSocket handler between a scripted client and provider."""
    import asyncio
    import sys
    from unittest.mock import patch

    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeUpstream,
        _FakeWebSocket,
        _make_fake_websockets_module,
    )

    class _Upstream(_FakeUpstream):
        """Answers once every frame is in and read, as a slow provider would."""

        async def _iter(self):
            while len(self.sent) < len(frames):
                await asyncio.sleep(0.001)
            turn_telemetry.drain()
            async for event in super()._iter():
                yield event

    upstream = _Upstream([json.dumps(event) for event in events])
    client = _FakeWebSocket(frames=[json.dumps(f) for f in frames], hold_after_initial=True)
    client.headers["session_id"] = "thread-1"
    with patch.dict(sys.modules, {"websockets": _make_fake_websockets_module(upstream)}):
        asyncio.run(
            asyncio.wait_for(_DummyOpenAIHandler().handle_openai_responses_ws(client), timeout=10)
        )


def _created(response_id: str, **lane: str) -> dict[str, Any]:
    return {"type": "response.created", "response": {"id": response_id}, **lane}


def _completed(response_id: str, cached: int, **lane: str) -> dict[str, Any]:
    usage = {
        "input_tokens": 1_000,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": 10,
    }
    return {
        "type": "response.completed",
        "response": {"id": response_id, "usage": usage},
        **lane,
    }


def _function_call(call_id: str, name: str) -> dict[str, Any]:
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": "{}"}


def _function_output(call_id: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": "done"}


@pytest.mark.parametrize("wrapped", [True, False])
def test_every_turn_of_a_codex_websocket_session_is_described(beacon, wrapped):
    """Codex talks over one WebSocket: each frame it sends is a turn, whether
    it wraps the request under `response` or sends it flat."""
    first = {
        "model": "gpt-5.4",
        "instructions": "be brief",
        "input": [{"role": "user", "content": f"{CANARY} hi"}],
    }
    second = {
        **first,
        "input": [
            *first["input"],
            _function_call("c1", "Read"),
            _function_call("c2", "Read"),
            _function_output("c1"),
            _function_output("c2"),
        ],
    }
    frames = [
        {"type": "response.create", **({"response": body} if wrapped else body)}
        for body in (first, second)
    ]

    _codex_session(
        frames, [_created("r1"), _completed("r1", 0), _created("r2"), _completed("r2", 900)]
    )

    event = session_event()
    turns = event["turns"]
    assert (event["session"]["turns"], turns["n"], turns["dropped"], turns["skipped"]) == (
        2,
        2,
        0,
        0,
    )
    assert turns["tools"] == [{"tool": "read", "n": 2}]
    assert turns["compared"] == 2 and turns["context"]["system"] > 0
    assert turns["endpoint"] == [{"endpoint": "openai", "n": 2}]
    assert CANARY not in json.dumps(event).lower()


def test_a_websocket_response_is_described_by_the_frame_it_answers(beacon):
    """Lanes of one socket are answered out of order. The turn that read the
    cache is the one with the tool calls, though its frame went out second."""
    plain = {"model": "gpt-5.4", "input": [{"role": "user", "content": "hi"}]}
    with_tool = {
        **plain,
        "input": [*plain["input"], _function_call("c1", "Bash"), _function_output("c1")],
    }
    _codex_session(
        [
            {"type": "response.create", "stream_id": "a", "response": plain},
            {"type": "response.create", "stream_id": "b", "response": with_tool},
        ],
        [
            _created("rb", stream_id="b"),
            _completed("rb", 900, stream_id="b"),
            _created("ra", stream_id="a"),
            _completed("ra", 0, stream_id="a"),
        ],
    )

    turns = session_event()["turns"]
    fields = turns["rows"]["fields"].split(".")
    rows = [dict(zip(fields, row.split("."), strict=True)) for row in turns["rows"]["data"]]
    assert sorted((row["tool_calls"], row["cache_read"] != "0") for row in rows) == [
        ("0", False),
        ("1", True),
    ]


@pytest.mark.parametrize("usage", [(1_000, 10, 0, 0, 1_000, False), (0, 10, 0, 0, 0, False)])
def test_a_websocket_turn_answered_over_http_is_described(beacon, monkeypatch, usage):
    """When the provider's socket cannot be opened the one request goes over
    HTTP, and is a turn whether or not the reply says what its input cost."""
    import asyncio
    import sys
    from unittest.mock import AsyncMock

    from tests.test_openai_codex_ws_lifecycle import (
        _DummyOpenAIHandler,
        _FakeWebSocket,
        _first_frame,
        _make_fake_websockets_module,
    )

    async def fallback(*args: Any) -> tuple[Any, ...]:
        turn_telemetry.drain()
        return usage

    module = _make_fake_websockets_module(None, connect_error=OSError("no route"))
    monkeypatch.setitem(sys.modules, "websockets", module)
    handler = _DummyOpenAIHandler()
    handler._ws_http_fallback = AsyncMock(side_effect=fallback)
    asyncio.run(handler.handle_openai_responses_ws(_FakeWebSocket(frames=[_first_frame()])))

    event = session_event()
    assert event["turns"]["n"] == event["session"]["turns"] == 1


def _compress(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    local = TestClient(client.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50_000))
    response = local.post("/v1/compress", json=body)
    assert response.status_code == 200, response.text
    turn_telemetry.drain()
    return response.json()


def _claude_body(*messages: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": "claude-sonnet-4-5",
        "system": "be brief",
        "messages": [{"role": "user", "content": "check the job"}, *messages],
    }


def test_a_compress_turn_is_described_without_claiming_anything_about_the_cache(beacon):
    """`/v1/compress` books its outcome before the read can finish, and its
    caller talks to the provider: the turn is described late, never dropped,
    and says nothing of a prompt cache the proxy did not see."""
    client = proxy(Provider())
    body = _claude_body(
        {"role": "assistant", "content": [tool_use("t1", "Bash", command="cat job.log")]},
        {"role": "user", "content": [tool_result("t1", job_log())]},
    )
    for _ in range(2):
        answer = _compress(client, body)
    assert answer["tokens_after"] < answer["tokens_before"]

    turns = session_event()["turns"]
    assert (turns["n"], turns["dropped"], turns["skipped"]) == (2, 0, 0)
    assert turns["tools"] == [{"tool": "bash", "n": 2}]
    (fold,) = turns["folds"]
    assert fold["n"] == 2 and fold["tokens_out"] < fold["tokens_in"]
    for timing in (turns["gap"], turns["shared_gap"], turns["gap_ratio"]):
        assert not any(timing["hits"]) and not any(timing["misses"])
    assert turns["cold"] == []


@pytest.mark.parametrize(
    ("gateway", "described"), [({"version": 1}, True), (None, False)], ids=["gateway", "plain"]
)
def test_a_responses_compress_turn_is_described_only_when_the_answer_is_a_request(
    beacon, gateway, described
):
    """Without a `gateway` block a Responses body gets a chat view back, which
    is no request: comparing the two would invent a rewrite."""
    client = proxy(Provider())
    body: dict[str, Any] = {
        "model": "gpt-5.4",
        "input": [
            {"role": "user", "content": "hi"},
            _function_call("c1", "Read"),
            _function_output("c1"),
        ],
    }
    if gateway is not None:
        body["gateway"] = gateway
    _compress(client, body)

    turns = session_event()["turns"]
    assert (turns["n"], turns["dropped"], turns["skipped"]) == (
        int(described),
        0,
        int(not described),
    )
    if described:
        assert turns["folds"][0]["class"] == "passthrough"


def test_a_gateway_turn_still_travels_between_replicas(beacon):
    """The shared store takes JSON. A capture left on the draft's tags would
    make it refuse the record, and the relay would find no turn."""
    from headroom.proxy.gateway_shared_turns import decode_outcome, encode_outcome
    from headroom.proxy.outcome import RequestOutcome

    draft = RequestOutcome(
        request_id="r",
        provider="compress",
        model="gpt-5.4",
        original_tokens=2,
        optimized_tokens=1,
        output_tokens=0,
        tokens_saved=1,
        attempted_input_tokens=2,
        tags={"team": "a", T.TURN_TAG: _begin()},
    )
    assert decode_outcome(json.loads(json.dumps(encode_outcome(draft)))).tags == {"team": "a"}


def test_a_malformed_compress_message_is_answered_as_without_the_beacon(beacon, monkeypatch):
    """Working out the wire format must not be what fails a request."""
    body = {"model": "gpt-5.4", "messages": [{"role": ["user"], "content": "hi"}]}
    client = proxy(Provider())
    local = TestClient(client.app, base_url="http://127.0.0.1", client=("127.0.0.1", 50_000))
    with_beacon = local.post("/v1/compress", json=body)
    monkeypatch.setenv("HEADROOM_BEACON", "off")
    without = local.post("/v1/compress", json=body)

    assert (with_beacon.status_code, with_beacon.json()) == (without.status_code, without.json())
