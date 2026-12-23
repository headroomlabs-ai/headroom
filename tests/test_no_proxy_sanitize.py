"""Bracketed IPv6 entries in NO_PROXY must not crash proxy startup (#5404).

Container/VM environments commonly export ``NO_PROXY=...,::1,[::1]``.
httpx (``trust_env``) cannot parse the bracketed form and raises
``InvalidURL: Invalid port: ':1]'`` while building the upstream client, so
the proxy died during startup with an error that never mentions NO_PROXY.
The unbracketed form parses fine, so startup strips the brackets. A
port-specific entry keeps its port via the ``all://[addr]:port`` spelling
httpx accepts, and mixed-case variable names (``No_Proxy``) are matched
too, since urllib lowercases names when reading proxy settings on POSIX.
"""

from __future__ import annotations

import os

import httpx
import pytest

from headroom.proxy import tls_diagnostics


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if "proxy" in name.lower():
            monkeypatch.delenv(name, raising=False)


def test_sanitize_strips_bracketed_ipv6_no_proxy() -> None:
    env = {"NO_PROXY": "localhost,127.0.0.1,::1,[::1]", "no_proxy": "[fd00::1]:8080,.svc"}
    written = tls_diagnostics.sanitize_no_proxy_env(env)
    assert set(written) == {"NO_PROXY", "no_proxy"}
    assert env["NO_PROXY"] == "localhost,127.0.0.1,::1"
    assert env["no_proxy"] == "all://[fd00::1]:8080,.svc"
    assert tls_diagnostics.sanitize_no_proxy_env(env) == []


def test_sanitize_leaves_plain_no_proxy_alone() -> None:
    env = {"NO_PROXY": "localhost,127.0.0.1,::1,example.com:8080"}
    assert tls_diagnostics.sanitize_no_proxy_env(env) == []
    assert env == {"NO_PROXY": "localhost,127.0.0.1,::1,example.com:8080"}


def test_sanitize_preserves_port_specific_ipv6_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[fd00::1]:8080")
    tls_diagnostics.sanitize_no_proxy_env(os.environ)
    assert os.environ["NO_PROXY"] == "all://[fd00::1]:8080"
    with httpx.Client() as client:
        # Port 8080 is excluded (direct transport); port 4443 still proxies.
        direct = client._transport_for_url(httpx.URL("https://[fd00::1]:8080/"))
        proxied = client._transport_for_url(httpx.URL("https://[fd00::1]:4443/"))
        assert direct is client._transport
        assert proxied is not client._transport


def test_sanitize_matches_mixed_case_no_proxy_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = {"No_Proxy": "[::1]"}
    assert tls_diagnostics.sanitize_no_proxy_env(env) == ["No_Proxy"]
    assert env == {"No_Proxy": "::1"}

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("No_Proxy", "[::1]")
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    tls_diagnostics.sanitize_no_proxy_env(os.environ)
    assert os.environ["No_Proxy"] == "::1"
    httpx.AsyncClient()  # must not raise


def test_sanitized_env_lets_httpx_build_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1,[::1]")
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    tls_diagnostics.sanitize_no_proxy_env(os.environ)
    httpx.AsyncClient()  # must not raise
