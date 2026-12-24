"""Request-body forwarding through the ASGI compression middleware."""

import asyncio
import json
import logging

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from headroom.integrations import _compress_backend as compress_backend
from headroom.integrations.asgi import CompressionMiddleware
from headroom.offline import OfflineEgressBlocked


@pytest.mark.parametrize("compress", [True, False])
def test_forwarded_length_matches_request_body(monkeypatch, compress):
    async def downstream(request: Request):
        body = await request.body()
        return JSONResponse(
            {
                "declared_length": int(request.headers["content-length"]),
                "received_length": len(body),
                "messages": json.loads(body)["messages"],
            }
        )

    original = [{"role": "tool", "content": "Repeated build output\n" * 200}]
    compressed = [{"role": "tool", "content": "Build output"}]
    monkeypatch.setattr(
        CompressionMiddleware,
        "_local_compress",
        lambda *_: {"messages": compressed, "tokens_saved": 100} if compress else None,
    )
    app = Starlette(routes=[Route("/v1/chat/completions", downstream, methods=["POST"])])
    app.add_middleware(CompressionMiddleware)
    request_body = json.dumps({"model": "gpt-4o", "messages": original}).encode()

    with TestClient(app) as client:
        response = client.post("/v1/chat/completions", content=request_body)

    response.raise_for_status()
    observed = response.json()
    assert observed["declared_length"] == observed["received_length"]
    assert observed["messages"] == (compressed if compress else original)
    if compress:
        assert observed["received_length"] < len(request_body)
        assert response.headers["x-headroom-compressed"] == "true"
    else:
        assert observed["received_length"] == len(request_body)


@pytest.mark.asyncio
async def test_streamed_request_updates_mixed_case_content_length(monkeypatch):
    original = [{"role": "tool", "content": "Repeated build output\n" * 200}]
    compressed = [{"role": "tool", "content": "Build output"}]
    monkeypatch.setattr(
        CompressionMiddleware,
        "_local_compress",
        lambda *_: {"messages": compressed, "tokens_saved": 100},
    )
    request_body = json.dumps({"model": "gpt-4o", "messages": original}).encode()
    split = len(request_body) // 2
    chunks = iter(
        [
            {"type": "http.request", "body": request_body[:split], "more_body": True},
            {"type": "http.request", "body": request_body[split:], "more_body": False},
        ]
    )
    headers = [(b"Content-Length", str(len(request_body)).encode()), (b"x-request-id", b"123")]
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": headers}
    sent = []

    async def receive():
        return next(chunks)

    async def send(message):
        sent.append(message)

    async def downstream(forwarded_scope, forwarded_receive, forwarded_send):
        request = await forwarded_receive()
        body = request["body"]
        assert request["more_body"] is False
        assert json.loads(body)["messages"] == compressed
        assert len(body) < len(request_body)
        assert forwarded_scope["headers"] == [
            (b"Content-Length", str(len(body)).encode()),
            (b"x-request-id", b"123"),
        ]
        await forwarded_send({"type": "http.response.start", "status": 204})
        await forwarded_send({"type": "http.response.body", "body": b""})

    await CompressionMiddleware(downstream)(scope, receive, send)

    assert headers[0] == (b"Content-Length", str(len(request_body)).encode())
    assert (b"x-headroom-compressed", b"true") in sent[0]["headers"]


def _echo_app() -> Starlette:
    async def downstream(request: Request):
        return JSONResponse({"received": len(await request.body())})

    return Starlette(routes=[Route("/v1/messages", downstream, methods=["POST"])])


def _post(app, body: bytes) -> int:
    return (
        TestClient(app, raise_server_exceptions=False)
        .post("/v1/messages", content=body)
        .status_code
    )


@pytest.mark.parametrize(
    "body",
    [b"[1]", b'"x"', b"null", b"nope", b'{"a":"\xff"}'],
    ids=["array", "string", "null", "not-json", "not-utf8"],
)
def test_body_that_is_not_an_object_reaches_the_app(body):
    # The wrapped app decides what a bad body means; the middleware never answers 500 for it.
    assert _post(_echo_app(), body) == 200
    assert _post(CompressionMiddleware(_echo_app()), body) == 200


class _FakeClient:
    def __init__(self, respond):
        self._respond = respond

    async def post(self, *args, **kwargs):
        return self._respond()


def _raise(exc: Exception):
    def respond():
        raise exc

    return respond


@pytest.mark.parametrize(
    "respond",
    [
        _raise(httpx.ConnectError("refused")),
        _raise(httpx.ReadTimeout("timeout")),
        lambda: httpx.Response(200, json=[1]),
        lambda: httpx.Response(503),
    ],
    ids=["connect-error", "read-timeout", "list-body", "http-503"],
)
def test_cloud_failure_forwards_the_request_uncompressed(monkeypatch, respond):
    monkeypatch.setattr(compress_backend, "guard_egress", lambda *args, **kwargs: None)
    body = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}).encode()
    middleware = CompressionMiddleware(
        _echo_app(), api_key="hdr_test", api_url="http://127.0.0.1:9"
    )
    middleware._client = _FakeClient(respond)

    assert _post(middleware, body) == 200


def test_offline_refusal_is_not_swallowed(monkeypatch):
    # OfflineEgressBlocked is a BaseException on purpose: fail-open must not hide an air-gap refusal.
    def refuse(*args, **kwargs):
        raise OfflineEgressBlocked("blocked")

    monkeypatch.setattr(compress_backend, "guard_egress", refuse)
    body = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}).encode()
    middleware = CompressionMiddleware(_echo_app(), api_key="hdr_test")
    scope = {"type": "http", "method": "POST", "path": "/v1/messages", "headers": []}

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        raise AssertionError("request must not be forwarded")

    with pytest.raises(OfflineEgressBlocked):
        asyncio.run(middleware(scope, receive, send))


@pytest.mark.parametrize("exc_type", [ValueError, AttributeError, RuntimeError])
def test_failed_compression_logs_no_payload_text(monkeypatch, caplog, exc_type):
    # The fail-open handlers log metadata only, even at DEBUG: neither the exception text
    # (which can quote the body) nor the request body may reach a log record.
    canary = "sk-canary-0123456789"

    def boom(*args):
        raise exc_type(f"cannot compress {canary}")

    monkeypatch.setattr(CompressionMiddleware, "_local_compress", boom)
    body = json.dumps({"model": "gpt-4o", "messages": [{"role": "user", "content": canary}]})
    middleware = CompressionMiddleware(_echo_app())

    with caplog.at_level(logging.DEBUG, logger="headroom"):
        assert _post(middleware, body.encode()) == 200

    records = [r for r in caplog.records if r.name == "headroom.integrations.asgi"]
    assert records, "the fail-open handler should still log that it forwarded the request"
    for record in records:
        assert canary not in record.getMessage()
        assert canary not in repr(record.args)
        assert record.exc_info is None
