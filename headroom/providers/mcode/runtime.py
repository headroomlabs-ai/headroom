"""MiniMax Code (MCode) proxy targets and setup text."""

from __future__ import annotations

from dataclasses import dataclass

from headroom.providers.mcode.config import (
    MCODE_PROVIDER_NAME,
    derive_anthropic_upstream,
)
from headroom.proxy.project_context import with_project_prefix


@dataclass(frozen=True, slots=True)
class MCodeProxyTargets:
    """Resolved local proxy targets for MCode."""

    # Base URL to put in the MCode provider's ``options.baseURL``. MCode
    # appends ``/messages`` to it, so it keeps the ``/v1`` suffix.
    anthropic_base_url: str
    # Upstream the proxy forwards to (``--anthropic-api-url``). The proxy
    # appends ``/v1/messages`` to it.
    upstream_anthropic_url: str


def build_proxy_targets(
    port: int,
    source_base_url: str,
    project: str | None = None,
) -> MCodeProxyTargets:
    """Build the proxy URLs for an MCode provider."""
    return MCodeProxyTargets(
        anthropic_base_url=with_project_prefix(f"http://127.0.0.1:{port}/v1", project),
        upstream_anthropic_url=derive_anthropic_upstream(source_base_url),
    )


def render_setup_lines(
    port: int,
    source_base_url: str,
    provider_name: str = MCODE_PROVIDER_NAME,
    project: str | None = None,
    hooks_installed: bool = False,
) -> list[str]:
    """Render the setup instructions for the MCode integration."""
    targets = build_proxy_targets(port, source_base_url, project)
    lines = [
        "  Headroom proxy is running. MiniMax Code setup:",
        "",
        f"  Provider added to the MCode config: {provider_name}",
        f"  Provider base URL: {targets.anthropic_base_url}",
        f"  Proxy upstream: {targets.upstream_anthropic_url}",
        "",
        "  Your existing provider and default model are unchanged.",
        "  In MiniMax Code, open the model settings and pick the",
        f"  '{provider_name}' provider to route model calls through Headroom.",
        "  Switch back to your own provider at any time.",
    ]
    if hooks_installed:
        lines += [
            "",
            "  Keep-alive hooks installed: the proxy is restarted automatically",
            "  when a session starts.",
        ]
    return lines
