"""The HTTPS compose file keeps Headroom behind Caddy and behind its proxy token."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

DOCKER = Path(__file__).resolve().parents[1] / "docker"


def _services() -> dict:
    compose = yaml.safe_load((DOCKER / "docker-compose.https.yml").read_text(encoding="utf-8"))
    return compose["services"]


def test_only_caddy_is_published_and_headroom_stays_on_the_compose_network() -> None:
    services = _services()
    assert "ports" not in services["headroom"]
    assert services["headroom"]["expose"] == ["8787"]
    assert [p.split(":")[-1] for p in services["caddy"]["ports"]] == ["80", "443"]


def test_headroom_requires_the_proxy_token_and_never_acknowledges_an_open_bind() -> None:
    env = _services()["headroom"]["environment"]
    assert env["HEADROOM_PROXY_TOKEN"].startswith("${HEADROOM_PROXY_TOKEN:?")
    assert "HEADROOM_ALLOW_UNAUTHENTICATED_BIND" not in env


def test_compression_endpoints_accept_callers_relayed_by_caddy() -> None:
    """Caddy reaches Headroom from a network address; without this the
    compression endpoints answer 404 to every authenticated client."""
    env = _services()["headroom"]["environment"]
    assert env["HEADROOM_COMPRESS_ALLOW_REMOTE"] == "1"


def test_caddy_forwards_to_the_headroom_service_not_loopback() -> None:
    """Headroom skips the token for loopback peers, so Caddy must reach it by
    service name from its own container, never through 127.0.0.1."""
    caddyfile = (DOCKER / "Caddyfile").read_text(encoding="utf-8")
    targets = re.findall(r"^\s*reverse_proxy\s+(\S+)", caddyfile, re.MULTILINE)
    assert targets == ["headroom:8787"]
    assert "network_mode" not in _services()["caddy"]


def test_caddy_waits_on_liveness_not_provider_readiness() -> None:
    """/readyz probes the upstream provider; gating Caddy on it would take
    HTTPS down for local compression whenever the provider is unreachable."""
    headroom = _services()["headroom"]
    probe = " ".join(headroom["healthcheck"]["test"])
    assert "/livez" in probe
    assert "/readyz" not in probe
    assert _services()["caddy"]["depends_on"]["headroom"]["condition"] == "service_healthy"


def test_caddy_rewrites_http_redirects_to_https() -> None:
    """Headroom sees plain HTTP from Caddy; an unrewritten slash redirect
    would send token-bearing clients to http://."""
    caddyfile = (DOCKER / "Caddyfile").read_text(encoding="utf-8")
    assert re.search(r"^\s*header_down\s+Location\s+\^http://\S+\s+https://", caddyfile, re.M)


def test_token_env_file_is_gitignored_and_created_private() -> None:
    """The documented token file must not be committable or world-readable."""
    root = DOCKER.parent
    assert ".env.*" in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    for text in (
        (DOCKER / "docker-compose.https.yml").read_text(encoding="utf-8"),
        (root / "docs/content/docs/docker-install.mdx").read_text(encoding="utf-8"),
    ):
        assert "umask 077; rm -f .env.headroom;" in text and ".env.headroom" in text
        assert "chmod 600" not in text
