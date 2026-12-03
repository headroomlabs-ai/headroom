"""Shared passthrough routing and telemetry helpers."""

from __future__ import annotations

from collections.abc import Mapping
from urllib.parse import urlparse

OPENCODE_ZEN_HOSTS = {"opencode.ai", "www.opencode.ai"}

# OpenAI-compatible endpoints (chat/completions, GitHub Copilot, custom bases)
# carry non-OpenAI models whose provider would otherwise collapse into the
# generic ``openai`` dashboard bucket. Classify by model id so per-provider
# reporting (dashboard ``by_provider`` / Prometheus ``requests_by_provider``)
# attributes them correctly. Ordered longest-prefix-first so more specific ids
# win. Display-only: pricing stays keyed on the model, not this label.
_MODEL_PREFIX_PROVIDERS: tuple[tuple[str, str], ...] = (("deepseek", "deepseek"),)


def provider_label_from_model(model: str | None) -> str:
    """Infer a specific provider label from an OpenAI-compatible model id.

    Returns ``""`` when the model does not map to a known non-OpenAI provider,
    so callers can keep their default label (``"openai"``).
    """
    if not model:
        return ""
    name = model.strip().lower()
    # Strip a leading ``vendor/`` routing prefix (e.g. ``deepseek/deepseek-chat``).
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    for prefix, provider in _MODEL_PREFIX_PROVIDERS:
        if name.startswith(prefix):
            return provider
    return ""


# Chat upstreams we can name, keyed by exact host. Bounded by design: the
# request-controlled ``x-headroom-base-url`` must never become a telemetry
# label, or a client sending a fresh hostname per request grows the
# per-provider stores and exported series without limit (review on #3759).
CUSTOM_BASE_CHAT_PROVIDERS = {
    "api.openai.com": "openai",
    "api.z.ai": "zai",
    "api.meta.ai": "meta",
    # Grok Build: kept apart from OpenAI so savings rollups get their own row.
    "api.x.ai": "xai",
}

# Fixed label for chat traffic on any other custom base.
CUSTOM_BASE_PROVIDER = "custom"


def is_openai_compatible_passthrough(provider: str | None, headers: Mapping[str, str]) -> bool:
    """Return whether a passthrough request targets an OpenAI-compatible API.

    An unlabelled request is native only on a header that native clients alone
    send: ``x-goog-api-key``, ``anthropic-version``, an ``sk-ant-`` bearer or a
    Claude Code user agent. A bare ``x-api-key`` is also how OpenAI-compatible
    gateways authenticate, and both protocols serve ``/v1/files``, so it keeps
    the versioned-base join that ``main`` applies to every route.
    """
    if provider == "openai":
        return True
    if provider and (provider in {"anthropic", "gemini"} or provider.startswith("vertex:")):
        return False
    from headroom.providers.registry import _is_claude_code_client

    authorization = headers.get("authorization") or ""
    return not (
        headers.get("x-goog-api-key")
        or headers.get("anthropic-version")
        or authorization.startswith("Bearer sk-ant-")
        or _is_claude_code_client(headers.get("user-agent") or "")
    )


def is_opencode_zen_base(base_url: str | None) -> bool:
    """Return True when ``base_url`` targets the OpenCode Zen gateway.

    Zen validates OpenCode-client attribution on the wire, so requests that
    Headroom rewrites are rejected even though the caller *is* the OpenCode
    client. Callers that would otherwise change the upstream request shape
    should stay transparent when this returns True.
    """
    if not base_url:
        return False
    try:
        host = (urlparse(base_url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host in OPENCODE_ZEN_HOSTS


def custom_base_passthrough_telemetry(method: str, path: str, base_url: str) -> tuple[str, str]:
    """Return passthrough telemetry metadata for narrow custom-base exceptions."""
    # OpenCode Zen sends provider-prefixed OpenAI-compatible traffic through
    # custom-base routing. Keep this exact to avoid labeling arbitrary
    # custom-base tool traffic as LLM provider telemetry.
    if method.upper() != "POST":
        return "", ""
    try:
        # A fully qualified name (trailing dot) is the same host.
        host = (urlparse(base_url.strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return "", ""
    normalized_path = path[1:] if path.startswith("/") else path
    if host in OPENCODE_ZEN_HOSTS:
        if normalized_path == "zen/v1/chat/completions":
            return "chat/completions", "zen"
        return "", ""
    # Known OpenAI-compatible chat hosts get a fixed name; chat-completions
    # traffic on any other custom base is the shared "custom" bucket and
    # everything else stays unnamed so tool traffic is not LLM telemetry.
    # Match whole path segments so ``/v1/notchat/completions`` stays unnamed.
    provider = CUSTOM_BASE_CHAT_PROVIDERS.get(host)
    is_chat_path = normalized_path == "chat/completions" or normalized_path.endswith(
        "/chat/completions"
    )
    if provider is not None and is_chat_path:
        return "chat/completions", provider
    return "", ""
