"""The startup banner tells clients a URL they can reach.

Bound to 0.0.0.0 (any deployment reached from another host, the LiteLLM
POC among them), it said `ANTHROPIC_BASE_URL=http://0.0.0.0:19620`, which
is a bind address, not a destination."""

from __future__ import annotations

import socket

from headroom.cli.proxy import _banner_usage_lines, _client_base_url


def test_a_wildcard_bind_names_this_host():
    expected = f"http://{socket.gethostname() or '<this-host>'}:8787"
    assert _client_base_url("0.0.0.0", 8787) == expected
    assert _client_base_url("::", 8787) == expected
    assert _client_base_url("127.0.0.1", 8787) == "http://127.0.0.1:8787"
    assert _client_base_url("::1", 8787) == "http://[::1]:8787"


def test_the_gateway_hint_appears_only_when_remote_compress_is_allowed():
    plain = _banner_usage_lines("0.0.0.0", 8787, gateway=False)
    gateway = _banner_usage_lines("0.0.0.0", 8787, gateway=True)

    assert not any("0.0.0.0" in line for line in plain + gateway)
    assert not any("api_base=" in line for line in plain)
    assert any(f"api_base={_client_base_url('0.0.0.0', 8787)}" in line for line in gateway)
