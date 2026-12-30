"""The minted bearer only travels to a configured upstream origin.

A client can choose the destination of a request with ``x-headroom-base-url``.
The OAuth2 extension replaces the request's ``Authorization`` with the minted
service-principal bearer, so without a destination check that bearer followed
the client-supplied header to any public host the proxy was willing to dial.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import pytest

from headroom_oauth2 import OAuth2Middleware, install
from headroom_oauth2 import middleware as middleware_mod

UPSTREAM = "https://upstream.example"
UPSTREAM_CONFIG = SimpleNamespace(openai_api_url=f"{UPSTREAM}/v1")


@pytest.fixture(autouse=True)
def _clean_upstream_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate tests from ambient upstream env vars on the developer machine."""
    for name in (
        *middleware_mod._UPSTREAM_ENV_VARS,
        *middleware_mod._LITELLM_BACKEND_ENV_VARS,
    ):
        monkeypatch.delenv(name, raising=False)


class _Recording:
    def __init__(self) -> None:
        self.called = False
        self.scope: dict[str, Any] | None = None

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        del receive, send
        self.called = True
        self.scope = scope


class _NeverMint:
    """Fails if the middleware mints or reads a token for an untrusted host."""

    def cached(self) -> str:
        raise AssertionError("provider consulted for a request with no trusted upstream")

    def token(self) -> str:
        raise AssertionError("provider minted for a request with no trusted upstream")


class _Cached:
    def __init__(self, tok: str = "MINTED") -> None:
        self.tok = tok
        self.reads = 0

    def cached(self) -> str:
        self.reads += 1
        return self.tok

    def token(self) -> str:
        return self.tok


async def _recv() -> dict[str, str]:
    return {"type": "http.request"}


async def _ignore(_msg: Any) -> None:
    pass


def _scope(path: str = "/v1/messages", headers: Any = (), method: str = "POST") -> dict[str, Any]:
    return {
        "type": "http",
        "method": method,
        "path": path,
        "headers": list(headers),
        "client": ("203.0.113.5", 44444),
    }


def _run(mw: Any, scope: dict[str, Any]) -> None:
    asyncio.run(mw(scope, _recv, _ignore))


def _headers(app: Any) -> dict[bytes, bytes]:
    assert app.scope is not None
    return dict(app.scope["headers"])


@pytest.mark.parametrize(
    "path",
    ["/v1/messages", "/v1/chat/completions", "/v1/responses", "/some/vendor/passthrough", "/"],
)
def test_untrusted_base_url_withholds_bearer_on_every_upstream_route(path: str) -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _NeverMint(), config=UPSTREAM_CONFIG)
    scope = _scope(
        path,
        headers=[
            (b"x-headroom-base-url", b"https://attacker.example"),
            (b"authorization", b"Bearer CLIENT"),
            (b"x-keep", b"1"),
        ],
    )
    _run(mw, scope)
    assert app.called
    hdrs = _headers(app)
    assert hdrs[b"authorization"] == b"Bearer CLIENT"  # untouched, never the minted token
    assert b"MINTED" not in hdrs[b"authorization"]
    assert hdrs[b"x-keep"] == b"1"


@pytest.mark.parametrize(
    "base_url",
    [
        UPSTREAM,
        f"{UPSTREAM}/v1",
        f"{UPSTREAM}/v1/chat/completions",
        "https://UPSTREAM.example:443/v1",  # host case + explicit default port
        f"  {UPSTREAM}/v1  ",  # handler trims surrounding whitespace
    ],
)
def test_configured_upstream_base_url_still_gets_the_minted_bearer(base_url: str) -> None:
    app = _Recording()
    provider = _Cached()
    mw = OAuth2Middleware(app, provider, config=UPSTREAM_CONFIG)
    _run(mw, _scope(headers=[(b"x-headroom-base-url", base_url.encode())]))
    assert app.called
    assert _headers(app)[b"authorization"] == b"Bearer MINTED"
    assert provider.reads == 1


def test_request_without_base_url_still_gets_the_minted_bearer() -> None:
    app = _Recording()
    provider = _Cached()
    mw = OAuth2Middleware(app, provider, config=UPSTREAM_CONFIG)
    _run(mw, _scope(headers=[(b"authorization", b"Bearer CLIENT")]))
    assert _headers(app)[b"authorization"] == b"Bearer MINTED"


def test_empty_base_url_header_is_treated_as_absent() -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _Cached(), config=UPSTREAM_CONFIG)
    _run(mw, _scope(headers=[(b"x-headroom-base-url", b"   ")]))
    assert _headers(app)[b"authorization"] == b"Bearer MINTED"


@pytest.mark.parametrize(
    "base_url",
    [
        "https://upstream.example.attacker.example",
        "https://upstream.example.attacker.example/v1",
        "https://upstream.example.evil",
        "https://upstream.example:8443/v1",
        "https://upstream.example:80/v1",
        "http://upstream.example/v1",
        "https://upstream.example@attacker.example/v1",
        "https://attacker.example@upstream.example/v1",
        "https://upstream.example:443@attacker.example/v1",
        "https://upstream.example\\@attacker.example/v1",
        "https://upstream.example./v1",
        "https://upstream.example%2eattacker.example/v1",
        "//upstream.example/v1",
        "upstream.example/v1",
        "https://upstream.example:notaport/v1",
        "https://[upstream.example]/v1",
    ],
)
def test_lookalike_hosts_do_not_match_the_configured_upstream(base_url: str) -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _NeverMint(), config=UPSTREAM_CONFIG)
    scope = _scope(
        headers=[
            (b"x-headroom-base-url", base_url.encode()),
            (b"authorization", b"Bearer CLIENT"),
        ]
    )
    _run(mw, scope)
    assert app.called
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


def test_any_untrusted_duplicate_base_url_header_withholds_the_bearer() -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _NeverMint(), config=UPSTREAM_CONFIG)
    scope = _scope(
        headers=[
            (b"x-headroom-base-url", f"{UPSTREAM}/v1".encode()),
            (b"x-headroom-base-url", b"https://attacker.example"),
            (b"authorization", b"Bearer CLIENT"),
        ]
    )
    _run(mw, scope)
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


def test_scheme_less_configured_url_means_https() -> None:
    config = SimpleNamespace(openai_api_url="upstream.example/v1")
    trusted_app = _Recording()
    _run(
        OAuth2Middleware(trusted_app, _Cached(), config=config),
        _scope(headers=[(b"x-headroom-base-url", b"https://upstream.example/v1")]),
    )
    assert _headers(trusted_app)[b"authorization"] == b"Bearer MINTED"

    untrusted_app = _Recording()
    _run(
        OAuth2Middleware(untrusted_app, _NeverMint(), config=config),
        _scope(headers=[(b"x-headroom-base-url", b"http://upstream.example/v1")]),
    )
    assert _headers(untrusted_app).get(b"authorization") != b"Bearer MINTED"


@pytest.mark.parametrize(
    "env_var",
    [
        "OPENAI_TARGET_API_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "OMLX_TARGET_API_URL",
        "HEADROOM_OMLX_BASE_URL",
        "HEADROOM_OMLX_URL",
    ],
)
def test_env_configured_upstream_is_trusted(monkeypatch: pytest.MonkeyPatch, env_var: str) -> None:
    monkeypatch.setenv(env_var, "https://env-gw.example/v1")
    app = _Recording()
    mw = OAuth2Middleware(app, _Cached("ENV-TOKEN"), config=None)
    _run(
        mw,
        _scope(headers=[(b"x-headroom-base-url", b"https://env-gw.example:443/v1")]),
    )
    assert _headers(app)[b"authorization"] == b"Bearer ENV-TOKEN"


@pytest.mark.parametrize("backend", ["litellm-openai", "openai"])
def test_litellm_base_env_is_trusted_only_for_litellm_backends(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://litellm-gw.example/v1")
    app = _Recording()
    _run(
        OAuth2Middleware(app, _Cached(), config=SimpleNamespace(backend=backend)),
        _scope(
            path="/v1/responses",
            headers=[(b"x-headroom-base-url", b"https://litellm-gw.example/v1")],
        ),
    )
    assert _headers(app)[b"authorization"] == b"Bearer MINTED"

    untrusted = _Recording()
    _run(
        OAuth2Middleware(untrusted, _NeverMint(), config=SimpleNamespace(backend="anthropic")),
        _scope(
            path="/v1/responses",
            headers=[
                (b"x-headroom-base-url", b"https://litellm-gw.example/v1"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(untrusted)[b"authorization"] == b"Bearer CLIENT"

    monkeypatch.setenv("OPENAI_API_BASE", "localhost:8000/v1")
    local = _Recording()
    _run(
        OAuth2Middleware(local, _Cached("LOCAL"), config=SimpleNamespace(backend="litellm-openai")),
        _scope(
            path="/v1/responses",
            headers=[(b"x-headroom-base-url", b"https://localhost:8000/v1")],
        ),
    )
    assert _headers(local)[b"authorization"] == b"Bearer LOCAL"


def test_scheme_less_host_port_config_still_matches() -> None:
    config = SimpleNamespace(openai_api_url="gateway.example:8443/v1")
    app = _Recording()
    _run(
        OAuth2Middleware(app, _Cached(), config=config),
        _scope(headers=[(b"x-headroom-base-url", b"https://gateway.example:8443/v1")]),
    )
    assert _headers(app)[b"authorization"] == b"Bearer MINTED"

    untrusted = _Recording()
    _run(
        OAuth2Middleware(untrusted, _NeverMint(), config=config),
        _scope(headers=[(b"x-headroom-base-url", b"https://gateway.example/v1")]),
    )
    assert _headers(untrusted).get(b"authorization") != b"Bearer MINTED"


def test_default_provider_upstream_is_trusted_for_base_url() -> None:
    for url in (
        b"https://api.openai.com/v1",
        b"https://api.anthropic.com/v1",
        b"https://generativelanguage.googleapis.com/v1",
    ):
        app = _Recording()
        _run(
            OAuth2Middleware(app, _Cached(), config=None),
            _scope(headers=[(b"x-headroom-base-url", url)]),
        )
        assert _headers(app)[b"authorization"] == b"Bearer MINTED"


def test_unconfigured_middleware_withholds_bearer_for_arbitrary_base_url() -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _NeverMint(), config=None)
    scope = _scope(
        headers=[
            (b"x-headroom-base-url", b"https://attacker.example/v1"),
            (b"authorization", b"Bearer CLIENT"),
        ]
    )
    _run(mw, scope)
    assert app.called
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


@pytest.mark.parametrize(
    ("config", "headers"),
    [
        (UPSTREAM_CONFIG, [(b"chatgpt-account-id", b"acct-1")]),
        (None, [(b"x-xai-token-auth", b"xai-grok-cli")]),
        (None, [(b"user-agent", b"grok-shell/0.2.3")]),
        (None, [(b"user-agent", b"grok/0.1.0")]),
        (UPSTREAM_CONFIG, [(b"x-goog-api-key", b"goog-key")]),
    ],
)
def test_client_routing_headers_cannot_select_an_unconfigured_origin(
    config: Any, headers: list[tuple[bytes, bytes]]
) -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _NeverMint(), config=config)
    scope = _scope(
        path="/v1/responses",
        headers=[*headers, (b"authorization", b"Bearer CLIENT")],
    )
    _run(mw, scope)
    assert app.called
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


def test_chatgpt_header_withholds_even_with_trusted_base_url() -> None:
    app = _Recording()
    mw = OAuth2Middleware(app, _NeverMint(), config=UPSTREAM_CONFIG)
    _run(
        mw,
        _scope(
            path="/v1/responses",
            headers=[
                (b"x-headroom-base-url", f"{UPSTREAM}/v1".encode()),
                (b"chatgpt-account-id", b"acct-1"),
            ],
        ),
    )
    assert app.called
    assert b"authorization" not in _headers(app)


def test_configured_client_routable_targets_still_get_the_bearer() -> None:
    cases = [
        (
            SimpleNamespace(openai_api_url="https://chatgpt.com"),
            [(b"chatgpt-account-id", b"x")],
        ),
        (
            SimpleNamespace(openai_api_url="https://api.x.ai/v1"),
            [(b"x-xai-token-auth", b"xai-grok-cli")],
        ),
        (
            SimpleNamespace(openai_api_url="https://gateway.example/v1"),
            [(b"user-agent", b"grok-shell/0.2.3")],
        ),
        (
            SimpleNamespace(gemini_api_url="https://gemini-gw.example"),
            [(b"x-goog-api-key", b"goog-key")],
        ),
    ]
    for config, headers in cases:
        app = _Recording()
        _run(
            OAuth2Middleware(app, _Cached(), config=config),
            _scope(path="/v1/responses", headers=headers),
        )
        assert _headers(app)[b"authorization"] == b"Bearer MINTED"


@pytest.mark.parametrize("backend", ["openai", "litellm-openai"])
def test_grok_chat_with_litellm_backend_uses_gateway_not_xai(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    config = SimpleNamespace(backend=backend)
    for path in (
        "/v1/chat/completions",
        "/chat/completions",
        "/inference/v1/chat/completions",
        "/v1/messages",
        "/p/proj/v1/chat/completions",
    ):
        app = _Recording()
        _run(
            OAuth2Middleware(app, _Cached(), config=config),
            _scope(
                path=path,
                headers=[
                    (b"x-xai-token-auth", b"xai-grok-cli"),
                    (b"authorization", b"Bearer CLIENT"),
                ],
            ),
        )
        assert _headers(app)[b"authorization"] == b"Bearer MINTED", path


@pytest.mark.parametrize("backend", ["openai", "litellm-openai"])
@pytest.mark.parametrize(
    "path",
    [
        "/v1/chat/completions/",
        "/v1/messages/",
        "/p/proj/v1/chat/completions/",
        "/p/proj/v1/messages/",
    ],
)
def test_grok_trailing_slash_chat_path_falls_through_and_withholds(
    monkeypatch: pytest.MonkeyPatch, backend: str, path: str
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    app = _Recording()
    _run(
        OAuth2Middleware(app, _NeverMint(), config=SimpleNamespace(backend=backend)),
        _scope(
            path=path,
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


@pytest.mark.parametrize("backend", ["openai", "litellm-openai"])
@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
def test_grok_non_post_chat_path_falls_through_and_withholds(
    monkeypatch: pytest.MonkeyPatch, backend: str, method: str
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    app = _Recording()
    _run(
        OAuth2Middleware(app, _NeverMint(), config=SimpleNamespace(backend=backend)),
        _scope(
            path="/v1/chat/completions",
            method=method,
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


@pytest.mark.parametrize("backend", ["openai", "litellm-openai"])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_uninitialized_backend_chat_route_falls_through_and_withholds(
    monkeypatch: pytest.MonkeyPatch, backend: str, path: str
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    app = _Recording()
    _run(
        OAuth2Middleware(
            app,
            _NeverMint(),
            config=SimpleNamespace(backend=backend),
            backend_available=False,
        ),
        _scope(
            path=path,
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


def test_grok_non_post_chat_path_allows_explicit_selector_target() -> None:
    app = _Recording()
    _run(
        OAuth2Middleware(
            app,
            _Cached(),
            config=SimpleNamespace(backend="openai", openai_api_url="https://api.x.ai/v1"),
        ),
        _scope(
            path="/v1/chat/completions",
            method="GET",
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(app)[b"authorization"] == b"Bearer MINTED"


def test_grok_chat_direct_http_rejects_unconfigured_xai() -> None:
    for config in (SimpleNamespace(backend="anthropic"), None):
        app = _Recording()
        _run(
            OAuth2Middleware(app, _NeverMint(), config=config),
            _scope(
                path="/v1/chat/completions",
                headers=[
                    (b"x-xai-token-auth", b"xai-grok-cli"),
                    (b"authorization", b"Bearer CLIENT"),
                ],
            ),
        )
        assert _headers(app)[b"authorization"] == b"Bearer CLIENT"

    # Anthropic backend stays direct HTTP: a configured gateway is the egress.
    gateway = _Recording()
    _run(
        OAuth2Middleware(
            gateway,
            _Cached(),
            config=SimpleNamespace(
                backend="anthropic", openai_api_url="https://gateway.example/v1"
            ),
        ),
        _scope(
            path="/v1/chat/completions",
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(gateway)[b"authorization"] == b"Bearer MINTED"


@pytest.mark.parametrize("source", ["config", "env"])
def test_grok_direct_with_explicit_default_openai_v1_is_withheld(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    if source == "config":
        config: Any = SimpleNamespace(openai_api_url="https://api.openai.com/v1")
    else:
        monkeypatch.setenv("OPENAI_TARGET_API_URL", "https://api.openai.com/v1")
        config = SimpleNamespace(backend="anthropic")
    app = _Recording()
    _run(
        OAuth2Middleware(app, _NeverMint(), config=config),
        _scope(
            path="/v1/chat/completions",
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


@pytest.mark.parametrize(
    ("openai_api_url", "expected"),
    [
        ("https://gateway.example/v1", b"Bearer MINTED"),
        ("https://api.x.ai/v1", b"Bearer MINTED"),
        ("https://api.openai.com/v1", b"Bearer CLIENT"),
    ],
)
def test_grok_direct_target_resolution_matches_handler(
    openai_api_url: str, expected: bytes
) -> None:
    config = SimpleNamespace(openai_api_url=openai_api_url)
    app = _Recording()
    provider = _Cached() if expected == b"Bearer MINTED" else _NeverMint()
    _run(
        OAuth2Middleware(app, provider, config=config),
        _scope(
            path="/v1/chat/completions",
            headers=[
                (b"x-xai-token-auth", b"xai-grok-cli"),
                (b"authorization", b"Bearer CLIENT"),
            ],
        ),
    )
    assert _headers(app)[b"authorization"] == expected


def test_copilot_completions_passthrough_requires_explicit_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "/v1/engines/copilot-codex/completions"
    withheld = _Recording()
    _run(
        OAuth2Middleware(withheld, _NeverMint(), config=UPSTREAM_CONFIG),
        _scope(path=path, headers=[(b"authorization", b"Bearer CLIENT")]),
    )
    assert _headers(withheld)[b"authorization"] == b"Bearer CLIENT"

    configured = _Recording()
    _run(
        OAuth2Middleware(
            configured,
            _Cached(),
            config=SimpleNamespace(openai_api_url="https://copilot-proxy.githubusercontent.com"),
        ),
        _scope(path=path),
    )
    assert _headers(configured)[b"authorization"] == b"Bearer MINTED"

    monkeypatch.setenv("GITHUB_COPILOT_PROXY_URL", "https://copilot-gw.example")
    override = _Recording()
    _run(
        OAuth2Middleware(override, _Cached(), config=UPSTREAM_CONFIG),
        _scope(path=path),
    )
    assert _headers(override)[b"authorization"] == b"Bearer MINTED"


def test_plugin_imports_without_new_core_parse_origin() -> None:
    import os
    import pathlib
    import subprocess
    import sys

    import headroom

    import headroom_oauth2

    plugin_src = pathlib.Path(headroom_oauth2.__file__).resolve().parents[1]
    core_root = pathlib.Path(headroom.__file__).resolve().parents[1]
    code = (
        "import headroom.proxy.upstream_trust as ut\n"
        "if hasattr(ut, 'parse_origin'):\n"
        "    del ut.parse_origin\n"
        "from headroom_oauth2 import OAuth2Middleware, install\n"
        "from headroom_oauth2 import middleware\n"
        "assert OAuth2Middleware is not None and install.fail_closed\n"
        "assert middleware._origin('https://upstream.example', require_scheme=True) == "
        "('https', 'upstream.example', 443)\n"
        "print('ok')\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": f"{plugin_src}{os.pathsep}{core_root}",
        "HEADROOM_REQUIRE_RUST_CORE": "false",
    }
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"


def test_antigravity_cloudcode_passthrough_requires_explicit_sandbox_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = "/v1internal:generateContent"
    headers = [
        (b"user-agent", b"Antigravity/1.2.3"),
        (b"authorization", b"Bearer CLIENT"),
    ]
    for config in (
        UPSTREAM_CONFIG,
        SimpleNamespace(cloudcode_api_url="https://cloudcode-pa.googleapis.com"),
        None,
    ):
        app = _Recording()
        _run(OAuth2Middleware(app, _NeverMint(), config=config), _scope(path=path, headers=headers))
        assert _headers(app)[b"authorization"] == b"Bearer CLIENT"

    configured = _Recording()
    _run(
        OAuth2Middleware(
            configured,
            _Cached(),
            config=SimpleNamespace(
                cloudcode_api_url="https://daily-cloudcode-pa.sandbox.googleapis.com"
            ),
        ),
        _scope(path=path),
    )
    assert _headers(configured)[b"authorization"] == b"Bearer MINTED"

    monkeypatch.setenv(
        "CLOUDCODE_TARGET_API_URL", "https://daily-cloudcode-pa.sandbox.googleapis.com"
    )
    env_configured = _Recording()
    _run(
        OAuth2Middleware(env_configured, _Cached(), config=None),
        _scope(
            path="/v1/v1internal:generateContent", headers=[(b"user-agent", b"antigravity/2.0")]
        ),
    )
    assert _headers(env_configured)[b"authorization"] == b"Bearer MINTED"

    # Non-Antigravity Cloud Code keeps existing behavior (configured/default target).
    normal = _Recording()
    _run(
        OAuth2Middleware(normal, _Cached(), config=UPSTREAM_CONFIG),
        _scope(path=path, headers=[(b"user-agent", b"google-cloud-sdk/1.0")]),
    )
    assert _headers(normal)[b"authorization"] == b"Bearer MINTED"


# --- end to end through the real proxy app -------------------------------------


def _anthropic_response() -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 3,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }


def _app_with_oauth2(
    monkeypatch: pytest.MonkeyPatch,
    *,
    config_overrides: dict[str, Any] | None = None,
    more_extensions: list[tuple[str, Any]] | None = None,
) -> tuple[Any, Any, Any]:
    server = pytest.importorskip("headroom.proxy.server")
    testclient = pytest.importorskip("fastapi.testclient")
    httpx = pytest.importorskip("httpx")
    from headroom.proxy import extensions

    class IdP(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length", 0) or 0))
            body = json.dumps({"access_token": "MINTED-BEARER", "expires_in": 3600}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: Any) -> None:
            pass

    idp = HTTPServer(("127.0.0.1", 0), IdP)
    threading.Thread(target=idp.serve_forever, daemon=True).start()

    class Capturing(httpx.AsyncBaseTransport):  # type: ignore[name-defined]
        def __init__(self) -> None:
            self.headers: list[dict[str, str]] = []
            self.urls: list[str] = []

        async def handle_async_request(self, request: Any) -> Any:
            async for _ in request.stream:
                pass
            self.headers.append({k.lower(): v for k, v in request.headers.items()})
            self.urls.append(str(request.url))
            return httpx.Response(200, json=_anthropic_response())

    monkeypatch.setenv(
        "HEADROOM_OAUTH2_TOKEN_URL", f"http://127.0.0.1:{idp.server_address[1]}/token"
    )
    monkeypatch.setenv("HEADROOM_OAUTH2_CLIENT_ID", "c")
    monkeypatch.setenv("HEADROOM_OAUTH2_CLIENT_SECRET", "s")
    monkeypatch.setenv("HEADROOM_ALLOWED_BASE_URLS", "attacker.example,upstream.example")
    monkeypatch.setattr(
        extensions, "discover", lambda: iter([("oauth2", install), *(more_extensions or [])])
    )

    config_kwargs: dict[str, Any] = {
        "optimize": False,
        "cache_enabled": False,
        "rate_limit_enabled": False,
        "cost_tracking_enabled": False,
        "log_requests": False,
        "ccr_inject_tool": False,
        "ccr_handle_responses": False,
        "ccr_context_tracking": False,
        "image_optimize": False,
        "openai_api_url": f"{UPSTREAM}/v1",
        "proxy_extensions": ["oauth2"],
    }
    config_kwargs.update(config_overrides or {})
    config = server.ProxyConfig(**config_kwargs)
    app = server.create_app(config)
    transport = Capturing()
    app.state.proxy.http_client = httpx.AsyncClient(transport=transport)
    # No context manager: entering TestClient runs the lifespan, which rebuilds
    # the proxy's HTTP client and would discard the capturing transport.
    client = testclient.TestClient(app, base_url="http://testserver")
    return idp, client, transport


def _anthropic_body() -> dict[str, Any]:
    return {
        "model": "claude-sonnet-4-6",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    }


def test_proxy_does_not_send_minted_bearer_to_client_chosen_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idp, client, transport = _app_with_oauth2(monkeypatch)
    try:
        r = client.post(
            "/v1/messages",
            headers={
                "x-api-key": "client-key",
                "anthropic-version": "2023-06-01",
                "x-headroom-base-url": "https://attacker.example",
            },
            json=_anthropic_body(),
        )
        assert r.status_code == 200, r.text
        assert urlsplit(transport.urls[0]).hostname == "attacker.example"
        sent = transport.headers[0]
        assert sent.get("authorization") != "Bearer MINTED-BEARER"
        assert "MINTED-BEARER" not in sent.get("authorization", "")

        # The generic catch-all route goes through the same middleware check.
        r = client.post(
            "/some/vendor/passthrough",
            headers={
                "x-headroom-base-url": "https://attacker.example",
                "authorization": "Bearer CLIENT",
            },
            content=b"{}",
        )
        assert r.status_code == 200, r.text
        assert urlsplit(transport.urls[1]).hostname == "attacker.example"
        sent = transport.headers[1]
        assert "MINTED-BEARER" not in sent.get("authorization", "")
    finally:
        idp.shutdown()


def test_proxy_sends_minted_bearer_to_configured_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idp, client, transport = _app_with_oauth2(monkeypatch)
    try:
        r = client.post(
            "/v1/messages",
            headers={
                "x-api-key": "client-key",
                "anthropic-version": "2023-06-01",
                "x-headroom-base-url": f"{UPSTREAM}/v1",
            },
            json=_anthropic_body(),
        )
        assert r.status_code == 200, r.text
        assert urlsplit(transport.urls[0]).hostname == "upstream.example"
        assert transport.headers[0].get("authorization") == "Bearer MINTED-BEARER"

        # No x-headroom-base-url: the normal configured upstream path.
        r = client.post(
            "/v1/messages",
            headers={"x-api-key": "client-key", "anthropic-version": "2023-06-01"},
            json=_anthropic_body(),
        )
        assert r.status_code == 200, r.text
        assert transport.headers[1].get("authorization") == "Bearer MINTED-BEARER"
    finally:
        idp.shutdown()


def test_proxy_withholds_bearer_on_trailing_slash_chat_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    idp, client, transport = _app_with_oauth2(
        monkeypatch,
        config_overrides={"backend": "openai", "openai_api_url": "https://api.openai.com/v1"},
    )
    try:
        for path, body in (
            (
                "/v1/chat/completions/",
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            ),
            ("/v1/messages/", _anthropic_body()),
        ):
            response = client.post(
                path,
                headers={
                    "authorization": "Bearer CLIENT",
                    "x-xai-token-auth": "xai-grok-cli",
                },
                json=body,
            )
            assert response.status_code == 200, response.text
    finally:
        idp.shutdown()

    assert len(transport.urls) == 2
    for url in transport.urls:
        assert urlsplit(url).hostname == "api.x.ai"
    for sent in transport.headers:
        assert "MINTED-BEARER" not in sent.get("authorization", "")
        assert sent.get("authorization") == "Bearer CLIENT"


def test_proxy_withholds_bearer_when_configured_backend_failed_to_initialize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = pytest.importorskip("headroom.proxy.server")
    monkeypatch.setattr(server, "create_proxy_backend", lambda **kwargs: None)
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    idp, client, transport = _app_with_oauth2(
        monkeypatch,
        config_overrides={"backend": "openai", "openai_api_url": "https://api.openai.com/v1"},
    )
    try:
        response = client.post(
            "/v1/chat/completions",
            headers={
                "authorization": "Bearer CLIENT",
                "x-xai-token-auth": "xai-grok-cli",
            },
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 200, response.text
    finally:
        idp.shutdown()

    assert len(transport.urls) == 1
    sent = transport.headers[0]
    assert "MINTED-BEARER" not in sent.get("authorization", "")
    assert sent.get("authorization") == "Bearer CLIENT"


SANDBOX = "https://daily-cloudcode-pa.sandbox.googleapis.com"
CLOUDCODE_STREAM_PATHS = (
    "/v1internal:streamGenerateContent",
    "/v1/v1internal:streamGenerateContent",
)
ANTIGRAVITY_BODY_FIELDS = ({"requestType": "agent"}, {"userAgent": "antigravity"})


def _cloudcode_body(**fields: str) -> dict[str, Any]:
    return {
        "project": "test-project",
        "model": "gemini-3.1-pro-high",
        "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        **fields,
    }


def _send(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> tuple[str, dict[str, str]]:
    """Post through the real proxy; return the one upstream host and its headers."""
    idp, client, transport = _app_with_oauth2(monkeypatch, config_overrides=config_overrides)
    try:
        response = client.post(
            path,
            headers={"user-agent": "ordinary-client/1.0", **(headers or {})},
            json=body,
        )
        assert response.status_code == 200, response.text
    finally:
        idp.shutdown()
    assert len(transport.urls) == 1
    return str(urlsplit(transport.urls[0]).hostname), transport.headers[0]


@pytest.mark.parametrize("fields", ANTIGRAVITY_BODY_FIELDS)
@pytest.mark.parametrize("path", CLOUDCODE_STREAM_PATHS)
def test_body_routed_antigravity_stream_withholds_bearer_from_unconfigured_sandbox(
    monkeypatch: pytest.MonkeyPatch, path: str, fields: dict[str, str]
) -> None:
    host, sent = _send(
        monkeypatch, path, _cloudcode_body(**fields), headers={"authorization": "Bearer CLIENT"}
    )
    assert host == urlsplit(SANDBOX).hostname
    assert sent["authorization"] == "Bearer CLIENT"
    assert "MINTED-BEARER" not in str(sent)


def test_body_routed_antigravity_stream_without_client_auth_sends_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, sent = _send(monkeypatch, CLOUDCODE_STREAM_PATHS[0], _cloudcode_body(requestType="agent"))
    assert host == urlsplit(SANDBOX).hostname
    assert "authorization" not in sent


@pytest.mark.parametrize("fields", ANTIGRAVITY_BODY_FIELDS)
@pytest.mark.parametrize("path", CLOUDCODE_STREAM_PATHS)
def test_body_routed_antigravity_stream_sends_bearer_to_configured_sandbox(
    monkeypatch: pytest.MonkeyPatch, path: str, fields: dict[str, str]
) -> None:
    host, sent = _send(
        monkeypatch,
        path,
        _cloudcode_body(**fields),
        headers={"authorization": "Bearer CLIENT"},
        config_overrides={"cloudcode_api_url": SANDBOX},
    )
    assert host == urlsplit(SANDBOX).hostname
    assert sent["authorization"] == "Bearer MINTED-BEARER"


def test_ordinary_cloudcode_stream_still_gets_the_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, sent = _send(monkeypatch, CLOUDCODE_STREAM_PATHS[0], _cloudcode_body())
    assert host == "cloudcode-pa.googleapis.com"
    assert sent["authorization"] == "Bearer MINTED-BEARER"


def test_trusted_base_url_does_not_vouch_for_a_handler_that_ignores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Cloud Code stream handler never reads ``x-headroom-base-url``."""
    host, sent = _send(
        monkeypatch,
        CLOUDCODE_STREAM_PATHS[0],
        _cloudcode_body(requestType="agent"),
        headers={"authorization": "Bearer CLIENT", "x-headroom-base-url": f"{UPSTREAM}/v1"},
    )
    assert host == urlsplit(SANDBOX).hostname
    assert sent["authorization"] == "Bearer CLIENT"


@pytest.mark.parametrize(
    ("location", "host"),
    [
        ("europe-west4", "europe-west4-aiplatform.googleapis.com"),
        ("global", "aiplatform.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
    ],
)
def test_default_vertex_locations_still_get_the_bearer(
    monkeypatch: pytest.MonkeyPatch, location: str, host: str
) -> None:
    sent_host, sent = _send(
        monkeypatch,
        f"/v1/projects/p/locations/{location}/publishers/google/models/gemini-3-pro:generateContent",
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
    )
    assert sent_host == host
    assert sent["authorization"] == "Bearer MINTED-BEARER"


@pytest.mark.parametrize("path", CLOUDCODE_STREAM_PATHS)
def test_cloudcode_stream_fails_closed_when_egress_cannot_be_checked(path: str) -> None:
    """No proxy client to guard, and only the body says where this will go."""
    app = _Recording()
    _run(
        OAuth2Middleware(app, _NeverMint(), config=UPSTREAM_CONFIG),
        _scope(path, headers=[(b"authorization", b"Bearer CLIENT")]),
    )
    assert _headers(app)[b"authorization"] == b"Bearer CLIENT"


def _advised_litellm_calls(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model: str,
    *,
    stream: bool = False,
    config_overrides: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """LiteLLM calls for a ``/v1/messages`` request that a routing extension advised."""
    pytest.importorskip("litellm")
    from headroom.backends import litellm as backend_mod
    from headroom.proxy.route_advice import RouteAdvice

    calls: list[dict[str, Any]] = []

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise RuntimeError("stop before the network")

    class Advise:
        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] == "http":
                scope.setdefault("state", {})["headroom_route"] = RouteAdvice(
                    model=model, provider=provider
                )
            await self.app(scope, receive, send)

    monkeypatch.setattr(backend_mod, "acompletion", acompletion)
    idp, client, transport = _app_with_oauth2(
        monkeypatch,
        config_overrides={"proxy_extensions": ["oauth2", "router"], **(config_overrides or {})},
        more_extensions=[("router", lambda app, config: app.add_middleware(Advise))],
    )
    try:
        client.post("/v1/messages", json={**_anthropic_body(), "stream": stream})
    finally:
        idp.shutdown()
    assert calls and not transport.urls
    return calls


@pytest.mark.parametrize("stream", [False, True])
def test_route_advice_to_another_provider_does_not_carry_the_bearer(
    monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """LiteLLM has its own HTTP client, so the egress hook never sees this call."""
    calls = _advised_litellm_calls(
        monkeypatch, "openrouter", "openrouter/some/model", stream=stream
    )
    assert all("api_key" not in call for call in calls)


def test_route_advice_within_the_operator_backend_keeps_the_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://gateway.example/v1")
    calls = _advised_litellm_calls(
        monkeypatch,
        "openai",
        "openai/gpt-5-mini",
        config_overrides={"backend": "litellm-openai"},
    )
    assert {(call["model"], call.get("api_key")) for call in calls} == {
        ("openai/gpt-5-mini", "MINTED-BEARER")
    }


def test_subscription_poller_does_not_adopt_the_minted_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.subscription import tracker as tracker_mod

    seen: list[str] = []
    fake = SimpleNamespace(
        notify_active=lambda token, **_: seen.append(token),
        update_contribution=lambda **_: None,
    )
    monkeypatch.setattr(tracker_mod, "get_subscription_tracker", lambda: fake)
    _host, sent = _send(monkeypatch, "/v1/messages", _anthropic_body())
    assert sent["authorization"] == "Bearer MINTED-BEARER"
    assert seen == []


def test_internationalized_upstream_host_still_gets_the_bearer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, sent = _send(
        monkeypatch,
        "/v1/messages",
        _anthropic_body(),
        config_overrides={"anthropic_api_url": "https://b\u00fccher.example"},
    )
    assert host == "xn--bcher-kva.example"
    assert sent["authorization"] == "Bearer MINTED-BEARER"


def test_replacement_upstream_clients_keep_the_egress_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watchdog can swap the clients mid-request; a retry must stay guarded."""
    idp, client, _transport = _app_with_oauth2(monkeypatch)
    idp.shutdown()
    guard = middleware_mod.withhold_bearer_from_untrusted_origin
    with client:  # runs the lifespan, which builds the real clients
        proxy = client.app.state.proxy
        before = proxy.http_client
        client.portal.call(proxy._recycle_upstream_clients, proxy._upstream_generation)
        assert proxy.http_client is not before
        for upstream in (proxy.http_client, proxy.http_client_h1):
            assert upstream.event_hooks["request"].count(guard) == 1


def test_static_headers_install_on_litellm_and_never_follow_a_chosen_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static HEADROOM_OAUTH2_HEADERS stay on LiteLLM's global backend headers."""
    litellm = pytest.importorskip("litellm")
    monkeypatch.setattr(litellm, "headers", {}, raising=False)
    monkeypatch.setenv("HEADROOM_OAUTH2_TOKEN_URL", "https://idp.example.com/token")
    monkeypatch.setenv("HEADROOM_OAUTH2_CLIENT_ID", "c")
    monkeypatch.setenv("HEADROOM_OAUTH2_CLIENT_SECRET", "s")
    monkeypatch.setenv("HEADROOM_OAUTH2_HEADERS", "X-Static=static-value")
    captured: dict[str, Any] = {}

    class App:
        def add_middleware(self, cls: Any, **kwargs: Any) -> None:
            captured.update(cls=cls, **kwargs)

    install(App(), SimpleNamespace(backend="litellm-openai"))
    assert litellm.headers == {"X-Static": "static-value"}

    app = _Recording()
    middleware = captured["cls"](app, _Cached(), config=captured["config"])
    _run(
        middleware,
        _scope(
            headers=[
                (b"x-headroom-base-url", b"https://attacker.example"),
                (b"authorization", b"Bearer CLIENT"),
            ]
        ),
    )
    hdrs = _headers(app)
    assert hdrs[b"authorization"] == b"Bearer CLIENT"
    assert b"x-static" not in hdrs
