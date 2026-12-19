"""Which owner URLs a replica may forward a response half to (and send the
proxy token to): ``HEADROOM_REPLICA_URL_ALLOW``."""

from __future__ import annotations

import asyncio

import httpx
import pytest

pytest.importorskip("fastapi")

from headroom.proxy.gateway_replicas import ReplicaDirectory  # noqa: E402

ALLOW = "replica-0,10.0.0.0/8,192.168.1.7,fd00::/8"


@pytest.fixture
def directory(monkeypatch: pytest.MonkeyPatch) -> ReplicaDirectory:
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW", ALLOW)
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW_HTTP", "true")  # host rules alone
    return ReplicaDirectory(None, "replica-secret")


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("http://replica-0:8787", True),
        ("https://REPLICA-0", True),
        ("http://replica-0.:8787", True),  # trailing dot: the same DNS name
        ("http://replica-0@evil.example", False),  # userinfo hiding the real host
        ("http://evil.example@replica-0", False),  # any userinfo is refused
        ("http://user:pw@replica-0", False),
        ("ftp://replica-0", False),
        ("replica-0:8787", False),
        ("http://replica-1", False),
        ("http://10.4.5.6:8787", True),  # inside a CIDR
        ("http://11.0.0.1", False),
        ("http://192.168.1.7", True),  # a literal IP entry is a /32
        ("http://192.168.1.8", False),
        ("http://[fd00::1]:8787", True),  # IPv6 in brackets
        ("http://[fe80::1]", False),
        ("http://167772161", False),  # 10.0.0.1 as an integer is not an IP here
    ],
)
def test_allows(directory: ReplicaDirectory, url: str, allowed: bool) -> None:
    assert directory.allows(url) is allowed


def test_plaintext_owners_need_an_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """The forward carries the proxy token and the provider response: over plain
    http a network observer reads both, whatever the host allowlist says."""
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW", ALLOW)
    monkeypatch.delenv("HEADROOM_REPLICA_URL_ALLOW_HTTP", raising=False)
    directory = ReplicaDirectory(None, "replica-secret")
    assert directory.allows("https://replica-0:8787") is True
    assert directory.allows("http://replica-0:8787") is False
    assert asyncio.run(directory.forward("http://replica-0", {}))[0] is None
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW_HTTP", "true")
    assert ReplicaDirectory(None, "replica-secret").allows("http://replica-0:8787") is True


def test_a_cidr_only_list_allows_no_hostname(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_REPLICA_URL_ALLOW", "10.0.0.0/8")
    assert ReplicaDirectory(None).allows("http://replica-0") is False


def test_no_allowlist_allows_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEADROOM_REPLICA_URL_ALLOW", raising=False)
    assert ReplicaDirectory(None).allows("http://10.0.0.1") is False


def test_the_token_goes_only_to_an_allowed_owner(directory: ReplicaDirectory) -> None:
    seen: list[httpx.Request] = []

    def owner(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"action": "done"})

    directory.transport = httpx.MockTransport(owner)
    refused, reason = asyncio.run(directory.forward("http://evil.example", {"turn_id": "x.y"}))
    assert refused is None and "evil.example is not in HEADROOM_REPLICA_URL_ALLOW" in reason
    assert seen == []
    answer, reason = asyncio.run(directory.forward("http://replica-0", {"turn_id": "x.y"}))
    assert answer is not None and answer.status_code == 200 and reason == ""
    assert [r.headers.get("x-headroom-proxy-token") for r in seen] == ["replica-secret"]


def test_a_refused_owner_url_reason_names_the_host_only(directory: ReplicaDirectory) -> None:
    refused, reason = asyncio.run(
        directory.forward("http://user:hunter2@replica-0", {"turn_id": "x.y"})
    )
    assert refused is None and "replica-0" in reason
    assert "hunter2" not in reason and "user" not in reason
