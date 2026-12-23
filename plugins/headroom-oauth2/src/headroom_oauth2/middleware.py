"""ASGI middleware that injects a refreshed OAuth2 bearer on each upstream request.

Headroom's litellm backend forwards the request's `Authorization` bearer to the
upstream as the API key, so setting it here makes the minted token reach the
backend with no core changes.

Requests the proxy answers itself are left untouched. Health probes, ``/stats``,
``/metrics``, the compress/retrieve/telemetry routes and any extension's own
``/ext/...`` routes never go upstream, so there is nothing to inject and no
reason to mint. Before this rule ``/health`` returned 502 whenever the IdP was
unreachable, and every management request cost a mint when the cache was cold.

Inbound authentication is not this layer's job: on headroom-ai >= 0.40 extension
middleware runs inside the ``HEADROOM_PROXY_TOKEN`` gate, so an unauthenticated
request never reaches it.

Destination check: the host can be chosen by the client on routes that honor
``x-headroom-base-url`` (including the catch-all passthrough) or by provider
selectors such as ``ChatGPT-Account-ID``, Grok client headers and
``x-goog-api-key``. The minted bearer must not follow those to an arbitrary
public host. A base-URL override is accepted only when every value's parsed
origin (scheme, hostname and effective port) matches a configured upstream
(including provider defaults); provider-selector headers are accepted only when
the route they select is an explicitly configured upstream. Otherwise the
request is forwarded untouched and no token is minted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from headroom.copilot_auth import (
    copilot_completions_base_url,
    is_copilot_completions_host,
    is_copilot_completions_path,
)
from headroom.providers.cloudcode import (
    ANTIGRAVITY_DAILY_API_URL,
    is_antigravity_user_agent,
    normalize_cloudcode_passthrough_path,
)
from headroom.providers.codex.endpoints import CHATGPT_BACKEND_API_URL
from headroom.providers.codex.runtime import DEFAULT_API_URL as DEFAULT_OPENAI_API_URL
from headroom.providers.codex.runtime import resolve_codex_routing
from headroom.providers.grok.runtime import DEFAULT_API_URL as XAI_API_URL
from headroom.providers.grok.runtime import is_grok_cli_request
from headroom.providers.registry import (
    DEFAULT_ANTHROPIC_API_URL,
    DEFAULT_CLOUDCODE_API_URL,
    DEFAULT_GEMINI_API_URL,
    DEFAULT_VERTEX_API_URL,
    ProviderApiOverrides,
    _is_anthropic_auth,
    resolve_api_targets,
)
from headroom.proxy.project_policy import split_project_path

from .provider import OAuth2Error

log = logging.getLogger("headroom_oauth2")

_BASE_URL_HEADER = b"x-headroom-base-url"
_DEFAULT_PORTS = {"http": 80, "https": 443}

Origin = tuple[str, str, int]


def _origin(value: str | None, *, require_scheme: bool = False) -> Origin | None:
    """Return ``(scheme, host, effective_port)`` for ``value``, or ``None``.

    Self-contained (not a new core symbol) so the plugin keeps working across
    its advertised headroom-ai range. Parsed rather than prefix-compared:
    userinfo, backslashes and control characters are refused outright, and a
    scheme-less ``host:port`` is reparsed as ``//host:port`` rather than read
    as a scheme.
    """
    candidate = (value or "").strip()
    if not candidate or any(ord(c) <= 0x20 or ord(c) == 0x7F or c == "\\" for c in candidate):
        return None
    try:
        parsed = urlsplit(candidate)
        if parsed.hostname is None and "//" not in candidate:
            parsed = urlsplit(f"//{candidate}")
        if parsed.username is not None or parsed.password is not None:
            return None
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not host:
        return None
    scheme = (parsed.scheme or "").lower()
    if not scheme:
        if require_scheme:
            return None
        scheme = "https"
    if scheme not in _DEFAULT_PORTS:
        return None
    return scheme, host.lower(), port if port is not None else _DEFAULT_PORTS[scheme]


# Config attributes that hold an operator-designated provider upstream.
_UPSTREAM_CONFIG_ATTRS: tuple[str, ...] = (
    "anthropic_api_url",
    "openai_api_url",
    "gemini_api_url",
    "cloudcode_api_url",
    "vertex_api_url",
    "bedrock_api_url",
    "factory_api_url",
    "omlx_target_api_url",
)

# Environment variables that configure the same upstreams. The Headroom target
# variables are resolved into ProxyConfig by the CLI, but reading them here also
# covers programmatic apps.
_UPSTREAM_ENV_VARS: tuple[str, ...] = (
    "ANTHROPIC_TARGET_API_URL",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "OPENAI_TARGET_API_URL",
    "GEMINI_TARGET_API_URL",
    "CLOUDCODE_TARGET_API_URL",
    "VERTEX_TARGET_API_URL",
    "BEDROCK_TARGET_API_URL",
    "FACTORY_TARGET_API_URL",
    "OMLX_TARGET_API_URL",
    "HEADROOM_OMLX_BASE_URL",
    "HEADROOM_OMLX_URL",
    "GITHUB_COPILOT_PROXY_URL",
    "GITHUB_COPILOT_API_URL",
)

# LiteLLM / any-llm read these for the backend's own upstream; they are not a
# proxy target for the direct HTTP backends, so only trust them for those backends.
_LITELLM_BACKEND_ENV_VARS: tuple[str, ...] = ("OPENAI_API_BASE", "OPENAI_BASE_URL")

# Default targets of every built-in provider (headerless requests already go
# here, and the opencode hook-shim pins x-headroom-base-url to one of them).
_DEFAULT_UPSTREAM_URLS: tuple[str, ...] = (
    DEFAULT_ANTHROPIC_API_URL,
    DEFAULT_OPENAI_API_URL,
    DEFAULT_GEMINI_API_URL,
    DEFAULT_CLOUDCODE_API_URL,
    DEFAULT_VERTEX_API_URL,
)


def _backend_provider(config: object | None) -> str:
    """Map a configured backend name the way ``create_proxy_backend`` does."""
    backend = str(getattr(config, "backend", "") or "").strip().lower()
    if not backend or backend == "anthropic":
        return ""
    if backend == "anyllm" or backend.startswith("anyllm-"):
        return "anyllm"
    provider = backend.removeprefix("litellm-")
    if provider in ("vertex", "google-vertex", "googlevertex"):
        return "vertex_ai"
    return provider


def _uses_litellm_target_env(config: object | None) -> bool:
    # LiteLLM's OpenAI provider (bare "openai" or "litellm-openai") reads these.
    return _backend_provider(config) in ("openai", "anyllm")


def _configured_upstream_origins(
    config: object | None,
) -> tuple[frozenset[Origin], frozenset[Origin]]:
    """Return ``(explicit, all)`` upstream origins for this proxy.

    ``explicit`` holds operator-configured targets; ``all`` adds each provider's
    default target. Client-routing headers (ChatGPT auth, Grok, x-goog-api-key)
    are checked against explicit targets only, so a spoofed header cannot send
    the bearer to a provider default the operator never configured.
    """
    candidates: list[str] = []
    for attr in _UPSTREAM_CONFIG_ATTRS:
        value = getattr(config, attr, None)
        if isinstance(value, str):
            candidates.append(value)
    for name in _UPSTREAM_ENV_VARS:
        value = os.environ.get(name)
        if value:
            candidates.append(value)
    if _uses_litellm_target_env(config):
        for name in _LITELLM_BACKEND_ENV_VARS:
            value = os.environ.get(name)
            if value:
                candidates.append(value)
    explicit = {
        origin
        for candidate in candidates
        if (origin := _origin(candidate, require_scheme=False)) is not None
    }
    defaults = {
        origin
        for url in _DEFAULT_UPSTREAM_URLS
        if (origin := _origin(url, require_scheme=False)) is not None
    }
    return frozenset(explicit), frozenset(explicit | defaults)


def _header_map(scope: dict) -> dict[str, str]:
    headers: dict[str, str] = {}
    for name, value in scope.get("headers", []):
        key = name.decode("latin-1").lower() if isinstance(name, bytes) else str(name).lower()
        raw = value.decode("latin-1") if isinstance(value, bytes) else str(value)
        headers.setdefault(key, raw)
    return headers


def _base_url_values(scope: dict) -> list[str]:
    values: list[str] = []
    for name, value in scope.get("headers", []):
        key = name.lower() if isinstance(name, bytes) else str(name).lower().encode()
        if key == _BASE_URL_HEADER:
            values.append(value.decode("latin-1") if isinstance(value, bytes) else str(value))
    return values


def _target_with_default(config: object | None, attr: str, env_var: str, default: str) -> str:
    value = getattr(config, attr, None)
    if not isinstance(value, str) or not value.strip():
        value = os.environ.get(env_var)
    return value.strip() if isinstance(value, str) and value.strip() else default


def _resolved_target(
    config: object | None,
    provider: str,
    attr: str,
    env_var: str,
    default: str,
) -> str:
    """Use the same target normalization as the proxy's ``resolve_api_targets``."""
    raw = _target_with_default(config, attr, env_var, default)
    targets = resolve_api_targets(ProviderApiOverrides(**{provider: raw}))
    return str(getattr(targets, provider))


@lru_cache(maxsize=1)
def _registered_backend_chat_paths() -> frozenset[str]:
    """Exact POST paths the proxy registers for chat handlers served by a backend.

    Route matching is exact (no trailing-slash trimming): a slash-suffixed path
    misses the registered route and reaches the catch-all, which still honors
    provider-selecting headers such as Grok's.
    """
    paths = {"/v1/messages"}  # dedicated route in proxy_routes
    try:
        from headroom.providers.route_specs import PROVIDER_HANDLER_ROUTES
    except ImportError:
        paths.update(("/v1/chat/completions", "/chat/completions"))
        return frozenset(paths)
    for spec in PROVIDER_HANDLER_ROUTES:
        if spec.method.upper() == "POST" and spec.handler_name in (
            "handle_openai_chat",
            "handle_anthropic_messages",
        ):
            paths.add(spec.path)
    return frozenset(paths)


def _backend_handles_chat(
    config: object | None,
    method: str,
    path: str,
    *,
    backend_available: bool = True,
) -> bool:
    """True when an initialized LiteLLM/any-LLM backend serves this chat route."""
    if not backend_available or not _backend_provider(config):
        return False
    # Only the registered POST routes reach the handlers; other methods and
    # unmatched paths fall through to the catch-all, which still honors
    # provider-selecting headers.
    if (method or "").upper() != "POST":
        return False
    return path in _registered_backend_chat_paths()


def _destination_is_configured(
    scope: dict,
    config: object | None,
    explicit_origins: frozenset[Origin],
    all_origins: frozenset[Origin],
    *,
    backend_available: bool = True,
) -> bool:
    """True when the request's resolved destination is a configured upstream."""
    headers = _header_map(scope)
    path = split_project_path(scope.get("path") or "/")[1]
    overrides = [value.strip() for value in _base_url_values(scope) if value.strip()]
    if overrides:
        if not all_origins:
            return False
        for value in overrides:
            origin = _origin(value, require_scheme=True)
            if origin is None or origin not in all_origins:
                return False

    # ChatGPT auth routing wins over x-headroom-base-url and provider selectors.
    if resolve_codex_routing(headers).is_chatgpt_auth:
        chatgpt_origin = _origin(CHATGPT_BACKEND_API_URL, require_scheme=False)
        return chatgpt_origin in explicit_origins

    if overrides:
        # Other handlers let the checked base URL win over provider-selecting headers.
        return True

    # Cloud Code internal passthrough: Antigravity clients are sent to the daily
    # sandbox host by cloudcode_passthrough_target, even without configuring it.
    if normalize_cloudcode_passthrough_path(path) is not None:
        if not is_antigravity_user_agent(headers.get("user-agent")):
            return True  # non-Antigravity keeps its configured/default Cloud Code target
        return _origin(ANTIGRAVITY_DAILY_API_URL, require_scheme=False) in explicit_origins

    # An initialized LiteLLM/any-LLM backend owns the chat egress and ignores
    # direct-HTTP provider routing (e.g. Grok -> api.x.ai) on these routes.
    if _backend_handles_chat(
        config,
        str(scope.get("method") or ""),
        path,
        backend_available=backend_available,
    ):
        return True

    # Client-spoofable provider selectors: check the origin the route will dial.
    if headers.get("x-goog-api-key"):
        gemini = _resolved_target(
            config, "gemini", "gemini_api_url", "GEMINI_TARGET_API_URL", DEFAULT_GEMINI_API_URL
        )
        if _origin(gemini, require_scheme=False) not in explicit_origins:
            return False
        if is_copilot_completions_path(path):
            # In the catch-all, x-goog-api-key selects Gemini ahead of Copilot/Grok.
            return True
    if not _is_anthropic_auth(headers) and is_copilot_completions_path(path):
        openai_target = _resolved_target(
            config, "openai", "openai_api_url", "OPENAI_TARGET_API_URL", DEFAULT_OPENAI_API_URL
        )
        # The catch-all selects Copilot ahead of the Grok fallback.
        return is_copilot_completions_host(openai_target) or (
            _origin(copilot_completions_base_url(), require_scheme=False) in explicit_origins
        )
    if is_grok_cli_request(headers):
        openai_target = _resolved_target(
            config, "openai", "openai_api_url", "OPENAI_TARGET_API_URL", DEFAULT_OPENAI_API_URL
        )
        egress = (
            XAI_API_URL if openai_target.rstrip("/") == DEFAULT_OPENAI_API_URL else openai_target
        )
        if _origin(egress, require_scheme=False) not in explicit_origins:
            return False
    return True


# Exact paths the proxy answers itself and that must stay reachable when the
# IdP is down (orchestrator probes).
LOCAL_ROUTE_PATHS: frozenset[str] = frozenset(
    {"/health", "/healthz", "/livez", "/readyz", "/favicon.ico", "/subscription-window"}
)

# Prefixes of routes the proxy (or a co-installed extension) serves locally,
# never forwarding to a provider. Everything NOT matched here is treated as an
# upstream request, including the provider passthrough catch-all, so a new
# provider route needs no change here; a new *local* route does.
LOCAL_ROUTE_PREFIXES: tuple[str, ...] = (
    "/stats",  # /stats, /stats-history, /stats-lifetime
    "/metrics",
    "/quota",
    "/settings",
    "/dashboard",
    "/admin/",
    "/debug/",
    "/transformations/",
    "/v1/compress",  # incl. /v1/compress/response
    "/v1/usage",
    "/v1/retrieve",
    "/v1/telemetry",
    "/v1/toin",
    "/v1/feedback",
    "/ext/",  # convention for routes registered by other extensions
)


def is_local_route(path: str) -> bool:
    """True when ``path`` is served by the proxy itself and never goes upstream."""
    path = split_project_path(path or "/")[1]  # drop a /p/<project> base-URL prefix
    return path in LOCAL_ROUTE_PATHS or path.startswith(LOCAL_ROUTE_PREFIXES)


class OAuth2Middleware:
    """ASGI middleware that replaces the request Authorization with a minted bearer."""

    def __init__(
        self,
        app: Any,
        provider: Any,
        config: Any = None,
        backend_available: bool = True,
    ) -> None:
        self.app = app
        self.provider = provider
        self.config = config
        self.backend_available = bool(backend_available)
        self.explicit_origins, self.upstream_origins = _configured_upstream_origins(config)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if is_local_route(scope.get("path") or "/"):
            await self.app(scope, receive, send)
            return
        if not _destination_is_configured(
            scope,
            self.config,
            self.explicit_origins,
            self.upstream_origins,
            backend_available=self.backend_available,
        ):
            log.debug(
                "oauth2: withholding bearer; request destination is not a configured upstream"
            )
            await self.app(scope, receive, send)
            return
        # Hot path: a cached, still-valid token needs no thread hop. Only mint (blocking
        # urllib) off the event loop when the cache is empty/expired.
        token = self.provider.cached()
        if token is None:
            try:
                loop = asyncio.get_running_loop()
                token = await loop.run_in_executor(None, self.provider.token)
            except OAuth2Error as e:
                log.warning("oauth2: token mint failed: %s", e)
                await self._error(
                    send, 502, "upstream_auth_error", "could not obtain upstream credentials"
                )
                return
        headers = [(k, v) for (k, v) in scope.get("headers", []) if k.lower() != b"authorization"]
        headers.append((b"authorization", b"Bearer " + token.encode()))
        await self.app(dict(scope, headers=headers), receive, send)

    @staticmethod
    async def _error(send: Any, status: int, etype: str, message: str) -> None:
        body = json.dumps({"type": "error", "error": {"type": etype, "message": message}}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
