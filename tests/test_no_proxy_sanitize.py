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
    env = {"NO_PROXY": "localhost,127.0.0.1,::1,[::1]"}
    written = tls_diagnostics.sanitize_no_proxy_env(env)
    assert written == ["NO_PROXY"]
    assert env["NO_PROXY"] == "localhost,127.0.0.1,::1"
    assert tls_diagnostics.sanitize_no_proxy_env(env) == []


def test_sanitize_only_effective_no_proxy_value() -> None:
    # Lowercase no_proxy overrides NO_PROXY in Python proxy discovery, so
    # the shadowed uppercase value is not effective and stays untouched.
    env = {"NO_PROXY": "[::1]", "no_proxy": "[fd00::1]:8080,.svc"}
    assert tls_diagnostics.bracketed_ipv6_no_proxy_exclusions(env) == (("fd00::1", 8080),)
    assert tls_diagnostics.sanitize_no_proxy_env(env) == ["no_proxy"]
    assert env["NO_PROXY"] == "[::1]"
    assert env["no_proxy"] == "all://[fd00::1]:8080,.svc"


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


@pytest.mark.parametrize("override", ["localhost", ""])
def test_client_lowercase_no_proxy_override_wins(
    monkeypatch: pytest.MonkeyPatch, override: str
) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[::1]")
    monkeypatch.setenv("no_proxy", override)
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    # Effective NO_PROXY is the lowercase override, so [::1] is not
    # excluded and the request keeps using the proxy.
    assert not _direct(client, "https://[::1]/")
    assert os.environ["NO_PROXY"] == "[::1]"
    assert os.environ["no_proxy"] == override


def test_client_explicit_proxy_wins_over_bracketed_exclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[::1]")
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(
        os.environ, proxy="http://explicit:3128"
    )
    # An explicitly configured proxy (--http-proxy) takes precedence:
    # the bracketed exclusion must not route around it.
    assert not _direct(client, "https://[::1]/")
    assert os.environ["NO_PROXY"] == "[::1]"


def test_client_mixed_case_no_proxy_suffix_override_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # urllib reads proxy vars in two passes: any case first, then names
    # ending in lowercase "_proxy" only. "No_proxy" therefore overrides
    # the earlier "NO_PROXY" even with lowercase no_proxy unset.
    import urllib.request

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[::1]")
    monkeypatch.setenv("No_proxy", "localhost")
    assert urllib.request.getproxies_environment()["no"] == "localhost"
    assert tls_diagnostics.bracketed_ipv6_no_proxy_exclusions(os.environ) == ()
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert not _direct(client, "https://[::1]/")
    assert os.environ["NO_PROXY"] == "[::1]"
    assert os.environ["No_proxy"] == "localhost"


def test_client_empty_no_proxy_mixed_case_bracketed_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An empty NO_PROXY does not shadow No_Proxy in urllib's first pass
    # (empty values are skipped), so the bracketed entry is effective:
    # it must be sanitized for construction and applied as an exclusion
    # instead of crashing startup.
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("No_Proxy", "[::1]")
    with pytest.raises(httpx.InvalidURL):
        httpx.AsyncClient()
    assert tls_diagnostics.bracketed_ipv6_no_proxy_exclusions(os.environ) == (("::1", None),)
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert _direct(client, "https://[::1]/")
    assert os.environ["NO_PROXY"] == ""
    assert os.environ["No_Proxy"] == "[::1]"


def test_client_never_rewrites_env_during_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: construction used to sanitize NO_PROXY in place and
    # restore it afterwards, so another thread checking proxy bypass
    # during a watchdog rebuild saw the rewritten value and could
    # proxy an excluded destination. Routing now comes from a private
    # snapshot; the process environment is never touched.
    import urllib.request

    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[fd00::1]:8080")
    seen: dict[str, object] = {}
    original_init = httpx.AsyncHTTPTransport.__init__

    def checking_init(self: httpx.AsyncHTTPTransport, *args: object, **kwargs: object) -> None:
        seen["bypass_during"] = urllib.request.proxy_bypass("[fd00::1]:8080")
        seen["env_during"] = os.environ["NO_PROXY"]
        original_init(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "__init__", checking_init)
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert seen == {"bypass_during": True, "env_during": "[fd00::1]:8080"}
    assert os.environ["NO_PROXY"] == "[fd00::1]:8080"
    assert _direct(client, "https://[fd00::1]:8080/")
    assert not _direct(client, "https://[fd00::1]:4443/")


def test_client_snapshot_keeps_plain_no_proxy_bypasses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The private snapshot must reproduce httpx's environment routing
    # for the non-bracketed entries too, not just the IPv6 exclusion.
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "localhost,example.com,[::1]")
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert _direct(client, "https://localhost/")
    assert _direct(client, "https://www.example.com/")
    assert _direct(client, "https://[::1]/")
    assert not _direct(client, "https://other.example.org/")


def test_client_snapshot_proxy_transport_constructs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # httpx 0.25 AsyncHTTPTransport requires httpx.Proxy, not a string:
    # snapshot mounts must construct on the supported minimum too.
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:8080")
    monkeypatch.setenv("NO_PROXY", "[::1]")
    client = tls_diagnostics.build_no_proxy_ipv6_async_client(os.environ)
    assert _direct(client, "https://[::1]/")
    assert not _direct(client, "https://example.com/")
