"""Bracketed IPv6 entries in NO_PROXY must not crash proxy startup (#5404).

Container/VM environments commonly export ``NO_PROXY=...,::1,[::1]``.
httpx (``trust_env``) cannot parse the bracketed form and raises
``InvalidURL: Invalid port: ':1]'`` while building the upstream client, so
the proxy died during startup with an error that never mentions NO_PROXY.
The environment is sanitized only while httpx constructs the client and
restored immediately after, so urllib/WebSocket proxy discovery keep
seeing the operator's original entries; the client then applies the
bracketed exclusions itself, matching effective (default) ports.
Mixed-case variable names (``No_Proxy``) are matched too, since urllib
lowercases names when reading proxy settings on POSIX.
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


def test_sanitize_matches_mixed_case_no_proxy_name() -> None:
    env = {"No_Proxy": "[::1]"}
    assert tls_diagnostics.sanitize_no_proxy_env(env) == ["No_Proxy"]
    assert env == {"No_Proxy": "::1"}
    assert tls_diagnostics.bracketed_ipv6_no_proxy_exclusions({"No_Proxy": "[fd00::1]:443"}) == (
        ("fd00::1", 443),
    )


def _direct(client: httpx.AsyncClient, url: str) -> bool:
    return client._transport_for_url(httpx.URL(url)) is client._transport


def test_client_preserves_env_and_port_specific_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[fd00::1]:8080")
    assert urllib.request.proxy_bypass("[fd00::1]:8080") is True
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    # Environment untouched: other consumers still see the original entry.
    assert os.environ["NO_PROXY"] == "[fd00::1]:8080"
    assert urllib.request.proxy_bypass("[fd00::1]:8080") is True
    assert urllib.request.proxy_bypass("[fd00::1]:4443") is False
    assert _direct(client, "https://[fd00::1]:8080/")
    assert not _direct(client, "https://[fd00::1]:4443/")


def test_client_matches_effective_default_ports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[fd00::1]:443,[fd00::2]:80")
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert os.environ["NO_PROXY"] == "[fd00::1]:443,[fd00::2]:80"
    # Implicit and explicit default ports both bypass.
    assert _direct(client, "https://[fd00::1]/")
    assert _direct(client, "https://[fd00::1]:443/")
    assert _direct(client, "http://[fd00::2]/")
    assert _direct(client, "http://[fd00::2]:80/")
    # Nonmatching ports on the same hosts still proxy.
    assert not _direct(client, "https://[fd00::1]:4443/")
    assert not _direct(client, "http://[fd00::2]:8080/")
    assert not _direct(client, "https://[fd00::2]/")


def test_client_mixed_case_no_proxy_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("No_Proxy", "[::1]")
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert os.environ["No_Proxy"] == "[::1]"
    assert _direct(client, "https://[::1]/")
    assert _direct(client, "https://[::1]:8443/")


def test_client_reporter_env_builds_and_env_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1,[::1]")
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert os.environ["NO_PROXY"] == "localhost,127.0.0.1,::1,[::1]"
    assert _direct(client, "https://[::1]/")
