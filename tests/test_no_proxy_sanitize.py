"""Bracketed IPv6 entries in NO_PROXY must not crash proxy startup (#5404).

Container/VM environments commonly export ``NO_PROXY=...,::1,[::1]``.
httpx (``trust_env``) cannot parse the bracketed form and raises
``InvalidURL: Invalid port: ':1]'`` while building the upstream client, so
the proxy died during startup with an error that never mentions NO_PROXY.
The unbracketed form parses fine, so startup strips the brackets.
"""

from __future__ import annotations

import httpx
import pytest

from headroom.proxy import tls_diagnostics


def test_sanitize_strips_bracketed_ipv6_no_proxy() -> None:
    env = {"NO_PROXY": "localhost,127.0.0.1,::1,[::1]", "no_proxy": "[fd00::1]:8080,.svc"}
    written = tls_diagnostics.sanitize_no_proxy_env(env)
    assert set(written) == {"NO_PROXY", "no_proxy"}
    assert env["NO_PROXY"] == "localhost,127.0.0.1,::1"
    assert env["no_proxy"] == "fd00::1,.svc"
    assert tls_diagnostics.sanitize_no_proxy_env(env) == []


def test_sanitize_leaves_plain_no_proxy_alone() -> None:
    env = {"NO_PROXY": "localhost,127.0.0.1,::1,example.com:8080"}
    assert tls_diagnostics.sanitize_no_proxy_env(env) == []
    assert env == {"NO_PROXY": "localhost,127.0.0.1,::1,example.com:8080"}


def test_sanitized_env_lets_httpx_build_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1,[::1]")
    monkeypatch.delenv("no_proxy", raising=False)
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    import os

    tls_diagnostics.sanitize_no_proxy_env(os.environ)
    httpx.AsyncClient()  # must not raise
