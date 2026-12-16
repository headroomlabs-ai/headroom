"""The startup banner tells clients a URL they can reach.

Bound to 0.0.0.0 (any deployment reached from another host, the LiteLLM
POC among them), it said `ANTHROPIC_BASE_URL=http://0.0.0.0:19620`, which
is a bind address, not a destination."""

from __future__ import annotations

from headroom.cli.proxy import _banner_usage_lines, _client_base_url


def test_a_wildcard_bind_gives_local_clients_loopback_of_the_same_family():
    assert _client_base_url("0.0.0.0", 8787) == "http://127.0.0.1:8787"
    assert _client_base_url("", 8787) == "http://127.0.0.1:8787"
    assert _client_base_url("::", 8787) == "http://[::1]:8787"
    assert _client_base_url("10.0.0.5", 8787) == "http://10.0.0.5:8787"
    assert _client_base_url("::1", 8787) == "http://[::1]:8787"


def test_an_ipv6_wildcard_bind_never_advertises_the_machine_hostname(monkeypatch):
    """On a host whose name resolves to IPv4 only, a listener bound to ``::``
    refused the advertised hostname; local clients get ``[::1]`` instead."""
    import socket

    monkeypatch.setattr(socket, "gethostname", lambda: "ipv4-only.example")
    monkeypatch.setattr(socket, "getfqdn", lambda *_: "ipv4-only.example")
    lines = _banner_usage_lines("::", 8787, gateway=True)
    assert not any("ipv4-only.example" in line for line in lines)
    assert any("http://[::1]:8787" in line for line in lines)


def test_the_gateway_hint_gives_the_full_compress_endpoint_and_the_token_header():
    plain = _banner_usage_lines("0.0.0.0", 8787, gateway=False)
    gateway = _banner_usage_lines("0.0.0.0", 8787, gateway=True)
    bound = _banner_usage_lines("10.0.0.5", 8787, gateway=True)

    assert not any("0.0.0.0" in line for line in plain + gateway)
    assert not any("Gateway:" in line for line in plain)
    [hint] = [line for line in gateway if "Gateway:" in line]
    # A wildcard bind cannot know which name the gateway uses: say so, never guess.
    assert "compressor_url=http://<host the gateway reaches>:8787/v1/compress" in hint
    assert "api_base=http://<host the gateway reaches>:8787 " in hint
    assert "X-Headroom-Proxy-Token" in hint
    assert any("compressor_url=http://10.0.0.5:8787/v1/compress" in line for line in bound)
