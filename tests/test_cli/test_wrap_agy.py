"""Tests for `headroom wrap agy` and its local Cloud Code intercept front."""

from __future__ import annotations

import asyncio
import ssl
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main
from headroom.providers.antigravity import mitm

# --------------------------------------------------------------------------- host rules


@pytest.mark.parametrize(
    "host",
    [
        "cloudcode-pa.googleapis.com",
        "daily-cloudcode-pa.googleapis.com",
        "daily-cloudcode-pa.sandbox.googleapis.com",
        "DAILY-CLOUDCODE-PA.GOOGLEAPIS.COM.",
    ],
)
def test_cloudcode_hosts_are_intercepted(host: str) -> None:
    assert mitm.is_intercepted_host(host)


@pytest.mark.parametrize(
    "host",
    ["oauth2.googleapis.com", "play.googleapis.com", "aicode.googleapis.com", "example.com"],
)
def test_other_hosts_are_tunneled(host: str) -> None:
    assert not mitm.is_intercepted_host(host)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://daily-cloudcode-pa.googleapis.com", True),
        ("https://cloudcode-pa.googleapis.com/", True),
        ("http://daily-cloudcode-pa.googleapis.com", False),
        ("https://evil.example.com", False),
        ("https://daily-cloudcode-pa.googleapis.com/v1internal:x", False),
        ("https://user@daily-cloudcode-pa.googleapis.com", False),
        ("https://cloudcode-pa.googleapis.com.evil.com", False),
    ],
)
def test_upstream_override_allowlist(url: str, allowed: bool) -> None:
    assert mitm.is_allowed_cloudcode_upstream(url) is allowed


# --------------------------------------------------------------------------- handler override


def test_cloudcode_handler_honors_valid_upstream_override() -> None:
    from headroom.proxy.handlers.gemini import GeminiHandlerMixin

    handler = GeminiHandlerMixin()
    assert (
        handler._resolve_cloudcode_base_url(True, "https://daily-cloudcode-pa.googleapis.com")
        == "https://daily-cloudcode-pa.googleapis.com"
    )
    # Invalid override falls back to the existing routing.
    assert handler._resolve_cloudcode_base_url(True, "https://evil.example.com") == (
        "https://daily-cloudcode-pa.sandbox.googleapis.com"
    )
    assert handler._resolve_cloudcode_base_url(True) == (
        "https://daily-cloudcode-pa.sandbox.googleapis.com"
    )


# --------------------------------------------------------------------------- CLI


def test_wrap_help_lists_agy() -> None:
    result = CliRunner().invoke(main, ["wrap", "--help"])
    assert result.exit_code == 0, result.output
    assert "agy" in result.output


def test_wrap_agy_prepare_only_exits_cleanly() -> None:
    result = CliRunner().invoke(main, ["wrap", "agy", "--prepare-only"])
    assert result.exit_code == 0, result.output


def test_build_agy_launch_env_sets_proxy_and_ca(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.pem"
    env, display = wrap_mod._build_agy_launch_env(
        {
            "PATH": "x",
            "HTTP_PROXY": "http://corp:3128",
            "https_proxy": "http://corp:3128",
            "NO_PROXY": "localhost,.googleapis.com,10.0.0.1",
        },
        4242,
        bundle,
    )
    assert env["HTTPS_PROXY"] == "http://127.0.0.1:4242"
    assert env["AGY_CA_CERT"] == str(bundle)
    assert "HTTP_PROXY" not in env and "https_proxy" not in env
    assert env["NO_PROXY"] == "localhost,10.0.0.1"
    assert env["PATH"] == "x"
    assert any("HTTPS_PROXY" in line for line in display)


def test_wrap_agy_launches_agy_with_front(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HEADROOM_HOME", str(tmp_path))
    monkeypatch.setattr(wrap_mod, "_require_binary", lambda *a, **k: "agy")
    stopped: list[bool] = []

    class FakeFront:
        port = 4321

        def read_stats(self) -> dict[str, int]:
            return {"compressed_calls": 2, "fallbacks": 0, "direct_calls": 5, "tunnels": 1}

        def stop(self) -> None:
            stopped.append(True)

    front_calls: list[tuple[Any, ...]] = []

    def fake_start(*args: Any, **kwargs: Any) -> FakeFront:
        front_calls.append(args)
        return FakeFront()

    monkeypatch.setattr(mitm, "start_front_process", fake_start)
    captured: dict[str, Any] = {}

    def fake_launch(**kwargs: Any) -> None:
        args, env, display = kwargs["configure_launch"](8787, ("-p", "hi"), {"PATH": "x"}, [])
        captured.update(kwargs, args=args, env=env, display=display)

    with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch):
        result = CliRunner().invoke(main, ["wrap", "agy", "--", "-p", "hi"])

    assert result.exit_code == 0, result.output
    assert captured["agent_type"] == "antigravity"
    assert captured["binary"] == "agy"
    assert captured["args"] == ("-p", "hi")
    assert front_calls[0][0] == "http://127.0.0.1:8787"
    assert captured["env"]["HTTPS_PROXY"] == "http://127.0.0.1:4321"
    assert Path(captured["env"]["AGY_CA_CERT"]).is_file()
    assert "agy front: 2 model calls via Headroom" in result.output
    assert stopped == [True]


# --------------------------------------------------------------------------- end to end front


async def _fake_http_server(
    responses: list[dict[str, Any]], body: bytes
) -> tuple[asyncio.AbstractServer, int]:
    """Plain HTTP server that records requests and replies with a fixed SSE body."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        headers = {
            k.lower(): v.strip() for k, _, v in (ln.partition(":") for ln in lines[1:] if ln)
        }
        req_body = await reader.readexactly(int(headers.get("content-length", "0")))
        responses.append({"line": lines[0], "headers": headers, "body": req_body})
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            + f"content-length: {len(body)}\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _agy_like_request(front_port: int, ca_file: Path, path: str, body: bytes) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", front_port)
    host = "daily-cloudcode-pa.googleapis.com"
    writer.write(f"CONNECT {host}:443 HTTP/1.1\r\nHost: {host}:443\r\n\r\n".encode())
    await writer.drain()
    assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
    ctx = ssl.create_default_context(cafile=str(ca_file))
    await writer.start_tls(ctx, server_hostname=host)
    writer.write(
        f"POST {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer t\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n".encode()
        + body
    )
    await writer.drain()
    data = await reader.read()
    writer.close()
    return data


def _dechunk(raw: bytes) -> tuple[bytes, bytes]:
    head, _, rest = raw.partition(b"\r\n\r\n")
    out = b""
    while rest:
        size_s, _, rest = rest.partition(b"\r\n")
        size = int(size_s, 16)
        if size == 0:
            break
        out += rest[:size]
        rest = rest[size + 2 :]
    return head, out


def test_front_routes_model_calls_through_headroom(tmp_path: Path) -> None:
    ca = mitm.ensure_ca(tmp_path / "ca")
    sse = b'data: {"response": {"candidates": []}}\n\n'

    async def scenario() -> None:
        seen: list[dict[str, Any]] = []
        server, hr_port = await _fake_http_server(seen, sse)
        front = mitm.AgyInterceptProxy(headroom_url=f"http://127.0.0.1:{hr_port}", ca=ca)
        front_port = await asyncio.to_thread(front.start_in_thread)
        try:
            raw = await _agy_like_request(
                front_port,
                ca.cert_path,
                "/v1internal:streamGenerateContent?alt=sse",
                b'{"request": {"contents": []}}',
            )
        finally:
            await asyncio.to_thread(front.stop)
            server.close()
        head, body = _dechunk(raw)
        assert head.startswith(b"HTTP/1.1 200")
        assert body == sse
        assert len(seen) == 1
        assert seen[0]["line"].startswith("POST /v1internal:streamGenerateContent?alt=sse ")
        assert (
            seen[0]["headers"][mitm.UPSTREAM_HEADER] == "https://daily-cloudcode-pa.googleapis.com"
        )
        assert seen[0]["headers"]["authorization"] == "Bearer t"
        assert seen[0]["body"] == b'{"request": {"contents": []}}'
        assert front.stats["compressed_calls"] == 1

    asyncio.run(scenario())


def test_in_process_front_refuses_truststore_injected_ssl(tmp_path: Path) -> None:
    truststore = pytest.importorskip("truststore")
    ca = mitm.ensure_ca(tmp_path / "ca")
    truststore.inject_into_ssl()
    try:
        with pytest.raises(RuntimeError, match="start_front_process"):
            mitm.AgyInterceptProxy(headroom_url="http://127.0.0.1:1", ca=ca)
    finally:
        truststore.extract_from_ssl()


def test_front_process_works_when_cli_injected_truststore(tmp_path: Path) -> None:
    """Regression: the CLI injects truststore; the front must run out of process and still serve TLS."""
    truststore = pytest.importorskip("truststore")
    ca_dir = tmp_path / "ca"
    ca = mitm.ensure_ca(ca_dir)
    sse = b"data: {}\n\n"
    truststore.inject_into_ssl()
    try:

        async def scenario() -> None:
            seen: list[dict[str, Any]] = []
            server, hr_port = await _fake_http_server(seen, sse)
            front = await asyncio.to_thread(
                mitm.start_front_process,
                f"http://127.0.0.1:{hr_port}",
                ca_dir,
                tmp_path / "front.log",
            )
            try:
                raw = await _agy_like_request(
                    front.port, ca.cert_path, "/v1internal:streamGenerateContent?alt=sse", b"{}"
                )
            finally:
                await asyncio.to_thread(front.stop)
                server.close()
            assert _dechunk(raw)[1] == sse
            assert seen[0]["headers"][mitm.UPSTREAM_HEADER] == (
                "https://daily-cloudcode-pa.googleapis.com"
            )
            assert front.read_stats()["compressed_calls"] == 1
            assert front.process.poll() is not None  # exited after stdin closed

        asyncio.run(scenario())
    finally:
        truststore.extract_from_ssl()


def test_front_requests_identity_encoding_when_client_did_not_ask(tmp_path: Path) -> None:
    ca = mitm.ensure_ca(tmp_path / "ca")

    async def scenario() -> None:
        seen: list[dict[str, Any]] = []
        server, hr_port = await _fake_http_server(seen, b"data: {}\n\n")
        front = mitm.AgyInterceptProxy(headroom_url=f"http://127.0.0.1:{hr_port}", ca=ca)
        front_port = await asyncio.to_thread(front.start_in_thread)
        try:
            await _agy_like_request(
                front_port, ca.cert_path, "/v1internal:streamGenerateContent", b"{}"
            )
        finally:
            await asyncio.to_thread(front.stop)
            server.close()
        assert seen[0]["headers"]["accept-encoding"] == "identity"

    asyncio.run(scenario())


def test_ca_bundle_contains_local_ca(tmp_path: Path) -> None:
    ca = mitm.ensure_ca(tmp_path / "ca")
    assert ca.cert_path.read_bytes().strip() in ca.bundle_path.read_bytes()
    # Reused on the next call instead of regenerated.
    first = ca.cert_path.read_bytes()
    assert mitm.ensure_ca(tmp_path / "ca").cert_path.read_bytes() == first
