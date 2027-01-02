"""LiteLLM-based backend for Headroom.

Uses LiteLLM to support 100+ providers with minimal code:
- AWS Bedrock: model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0"
- Azure OpenAI: model="azure/gpt-4"
- Google Vertex: model="vertex_ai/claude-3-5-sonnet"
- OpenRouter: model="openrouter/anthropic/claude-3.5-sonnet"
- And many more...

LiteLLM handles all the auth and format translation internally.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from headroom.offline import (
    OfflineEgressBlocked,
    guard_egress,
    note_refusal,
    pin_litellm_cost_map_local,
)
from headroom.providers.bedrock_models import newest_snapshot
from headroom.proxy.public_errors import client_message
from headroom.proxy.upstream_trust import operator_upstream_bearer
from headroom.stream_events import UPSTREAM_ANSWERED
from headroom.utils import format_exception_message

from .base import Backend, BackendResponse, StreamEvent

logger = logging.getLogger(__name__)

_OPENAI_STANDARD_PARAMS = (
    "max_tokens",
    "temperature",
    "top_p",
    "stop",
    "tools",
    "tool_choice",
    "response_format",
    "seed",
    "n",
    # Reasoning / token dials. These MUST be forwarded as top-level litellm
    # kwargs, not swept into `extra_body`: litellm maps them per provider
    # (e.g. reasoning_effort -> Anthropic thinking config), whereas anything in
    # `extra_body` is shipped to the provider verbatim and a non-OpenAI target
    # like Claude 400s on the unknown field. Without this, an OpenAI-in
    # reasoning request routed cross-protocol to a Claude model fails.
    "reasoning_effort",
    "max_completion_tokens",
    "service_tier",
)

_OPENAI_CONSUMED_BODY_KEYS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        *_OPENAI_STANDARD_PARAMS,
    }
)

# litellm calls `dotenv.load_dotenv()` during its own import, which loads
# the project `.env` into `os.environ`. We don't want that side effect —
# importing a backend module should not silently leak API keys into the
# process. Snapshot `os.environ` around the import and undo any keys
# litellm added. Same pattern as `headroom/pricing/litellm_pricing.py`.
try:
    import os as _os

    _env_snapshot = set(_os.environ)
    pin_litellm_cost_map_local()
    import litellm
    from litellm import acompletion
    from litellm.utils import supports_prompt_caching

    for _leaked_key in set(_os.environ) - _env_snapshot:
        del _os.environ[_leaked_key]
    del _env_snapshot, _os

    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False
    litellm = None  # type: ignore
    acompletion = None  # type: ignore
    supports_prompt_caching = None  # type: ignore


# =============================================================================
# Provider Registry - Add new providers here!
# =============================================================================


@dataclass
class ProviderConfig:
    """Configuration for a LiteLLM provider."""

    name: str  # Provider identifier (e.g., "bedrock", "openrouter")
    display_name: str  # Human-readable name (e.g., "AWS Bedrock", "OpenRouter")
    model_map: dict[str, str] = field(default_factory=dict)  # Anthropic -> provider model map
    pass_through: bool = False  # If True, prepend provider/ to any model
    uses_region: bool = True  # Whether region is relevant for this provider
    env_vars: list[str] = field(default_factory=list)  # Required env vars
    model_format_hint: str = ""  # Hint for model naming (shown in help)


# Cache for dynamically fetched inference profiles
_bedrock_profiles_cache: dict[str, dict[str, str]] = {}  # region -> model_map

# Region prefix used in cross-region Bedrock inference profile IDs.
# EU regions use "eu.", AP regions use "apac.", US (and everything else) use "us.".
# ap-southeast-2 (Sydney/Australia) uses "au." — distinct from the rest of APAC.
_BEDROCK_REGION_PREFIXES: dict[str, str] = {
    "eu": "eu",
    "ap-southeast-2": "au",
    "ap": "apac",
}
# Leading segment of a system-defined cross-region inference profile ID
# ("us.anthropic.claude-...", "global.anthropic.claude-...").
_BEDROCK_CROSS_REGION_PREFIXES = ("au.", "us.", "eu.", "apac.", "global.")
# Model-ID routes that send a Bedrock model to the Mantle (Anthropic-native) endpoint.
_BEDROCK_MANTLE_ROUTES = ("mantle/", "bedrock_mantle/")
#: Top-level InvokeModel body keys for Claude; anything else 400s on Bedrock.
_BEDROCK_INVOKE_BODY_KEYS = frozenset(
    {
        "messages",
        "system",
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop_sequences",
        "tools",
        "tool_choice",
        "thinking",
        "metadata",
    }
)
_BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31"


def _bedrock_region_prefix(region: str) -> str:
    """Return the inference-profile region prefix for an AWS region.

    AWS Bedrock cross-region inference profiles are prefixed with a
    geographic tag: ``us.``, ``eu.``, or ``apac.``.  This helper maps
    an AWS region name (e.g. ``eu-west-1``) to the correct prefix.

    >>> _bedrock_region_prefix("us-east-1")
    'us'
    >>> _bedrock_region_prefix("eu-central-1")
    'eu'
    >>> _bedrock_region_prefix("ap-southeast-1")
    'apac'
    """
    for key, prefix in _BEDROCK_REGION_PREFIXES.items():
        if region.startswith(key):
            return prefix
    return "us"


def _build_bedrock_fallback_map(region: str) -> dict[str, str]:
    """Build a static Bedrock model map using the region prefix.

    When ``_fetch_bedrock_inference_profiles`` cannot reach the AWS API
    (wrong credentials, network error, permissions, etc.) we fall back
    to this map so that the proxy can still route requests.  The map
    covers all currently GA Claude models on Bedrock.
    """
    prefix = _bedrock_region_prefix(region)

    # Base model IDs without region prefix
    _CLAUDE_MODELS = [
        # Claude 4.6
        ("claude-opus-4-6", "anthropic.claude-opus-4-6-v1"),
        ("claude-sonnet-4-6", "anthropic.claude-sonnet-4-6"),
        # Claude 4.5
        ("claude-sonnet-4-5-20250929", "anthropic.claude-sonnet-4-5-20250929-v1:0"),
        ("claude-opus-4-5-20251101", "anthropic.claude-opus-4-5-20251101-v1:0"),
        # Claude 4.1
        ("claude-opus-4-1-20250805", "anthropic.claude-opus-4-1-20250805-v1:0"),
        # Claude 4
        ("claude-sonnet-4-20250514", "anthropic.claude-sonnet-4-20250514-v1:0"),
        ("claude-opus-4-20250514", "anthropic.claude-opus-4-20250514-v1:0"),
        # Claude 3.7
        ("claude-3-7-sonnet-20250219", "anthropic.claude-3-7-sonnet-20250219-v1:0"),
        # Claude 3.5
        ("claude-3-5-sonnet-20241022", "anthropic.claude-3-5-sonnet-20241022-v2:0"),
        ("claude-3-5-sonnet-20240620", "anthropic.claude-3-5-sonnet-20240620-v1:0"),
        ("claude-3-5-haiku-20241022", "anthropic.claude-3-5-haiku-20241022-v1:0"),
        # Claude 3
        ("claude-3-opus-20240229", "anthropic.claude-3-opus-20240229-v1:0"),
        ("claude-3-sonnet-20240229", "anthropic.claude-3-sonnet-20240229-v1:0"),
        ("claude-3-haiku-20240307", "anthropic.claude-3-haiku-20240307-v1:0"),
        # Haiku 4.5
        ("claude-haiku-4-5-20251001", "anthropic.claude-haiku-4-5-20251001-v1:0"),
    ]

    return {name: f"bedrock/{prefix}.{model_id}" for name, model_id in _CLAUDE_MODELS}


def _build_openai_extra_body(body: dict[str, Any]) -> dict[str, Any]:
    """Return unconsumed top-level OpenAI request fields for vendor passthrough."""
    return {
        key: value
        for key, value in body.items()
        if key not in _OPENAI_CONSUMED_BODY_KEYS
        and not key.startswith("x-headroom-")
        and not key.startswith("x_headroom_")
    }


def _place_system_cache_control(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``messages`` with an ephemeral cache breakpoint on the first system message.

    litellm turns the marker into a Bedrock Converse ``cachePoint``, which caches
    every tool and system block before it. The first system message is marked
    (not the last) so a client that appends volatile system messages later does
    not turn every turn into a cache write. Returned unchanged when the client
    already placed markers anywhere (it owns breakpoint placement then) or when
    there is no system message with content to mark. Never mutates the input:
    the proxy still reads ``body["messages"]`` after the request is built.
    """
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if "cache_control" in message or (
            isinstance(content, list)
            and any(isinstance(block, dict) and "cache_control" in block for block in content)
        ):
            return messages
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str) and content:
            marked = {**message, "cache_control": {"type": "ephemeral"}}
        elif isinstance(content, list):
            # litellm only reads block-level markers off list content.
            blocks = list(content)
            for block_index in range(len(blocks) - 1, -1, -1):
                block = blocks[block_index]
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text"):
                    blocks[block_index] = {**block, "cache_control": {"type": "ephemeral"}}
                    break
            else:
                continue
            marked = {**message, "content": blocks}
        else:
            continue
        return [*messages[:index], marked, *messages[index + 1 :]]
    return messages


def _fetch_bedrock_inference_profiles(
    region: str | None, profile_name: str | None = None
) -> dict[str, str]:
    """Fetch available Bedrock inference profiles from AWS API.

    Uses boto3 list_inference_profiles() to get all available profiles
    for the given region, then builds a model map.

    If the API call fails (wrong credentials, network error, permission
    denied, etc.) the function logs a warning and returns a static
    fallback map so the proxy can still start. Under ``HEADROOM_OFFLINE`` the
    call is not made at all and the same static map is returned.

    Args:
        region: AWS region (e.g., "us-east-1", "eu-central-1")
        profile_name: AWS named profile (e.g., "my-sso-profile"). When set,
                      a boto3.Session is created with this profile name so
                      the correct SSO or credential file is used. Falls back
                      to ambient credentials (AWS_PROFILE env var, instance
                      metadata, etc.) when not provided.

    Returns:
        Model map: anthropic_model_name -> bedrock inference profile ID
    """
    region = region or "us-east-1"

    # Cache key includes profile_name so different profiles don't collide
    cache_key = f"{region}:{profile_name or ''}"
    if cache_key in _bedrock_profiles_cache:
        return _bedrock_profiles_cache[cache_key]

    model_map: dict[str, str] = {}

    try:
        import boto3
    except ImportError:
        logger.warning(
            "boto3 is not installed — using static Bedrock model map. "
            "Install boto3 for dynamic model discovery: pip install boto3"
        )
        model_map = _build_bedrock_fallback_map(region)
        _bedrock_profiles_cache[cache_key] = model_map
        return model_map

    try:
        # Discovery is a request Headroom makes on its own, to a host it derived
        # from the region, so HEADROOM_OFFLINE refuses it (#5143). Forwarding
        # the caller's requests to Bedrock is user traffic and is not guarded.
        guard_egress(
            "Bedrock inference-profile discovery",
            f"the Bedrock API in {region} (the static model map is used instead)",
        )
        session = boto3.Session(profile_name=profile_name) if profile_name else boto3.Session()
        bedrock_client = session.client("bedrock", region_name=region)
        response = bedrock_client.list_inference_profiles(typeEquals="SYSTEM_DEFINED")

        for profile in response.get("inferenceProfileSummaries", []):
            profile_id = profile.get("inferenceProfileId", "")

            # Only process Anthropic Claude profiles
            if "anthropic" not in profile_id.lower():
                continue

            # Extract the standard model name from the profile ID
            # e.g., "us.anthropic.claude-sonnet-4-20250514-v1:0" -> "claude-sonnet-4-20250514"
            normalized = _normalize_bedrock_profile_id(profile_id)
            if normalized:
                model_map[normalized] = f"bedrock/{profile_id}"

        # Handle pagination if needed
        while response.get("nextToken"):
            response = bedrock_client.list_inference_profiles(
                typeEquals="SYSTEM_DEFINED", nextToken=response["nextToken"]
            )
            for profile in response.get("inferenceProfileSummaries", []):
                profile_id = profile.get("inferenceProfileId", "")
                if "anthropic" not in profile_id.lower():
                    continue
                normalized = _normalize_bedrock_profile_id(profile_id)
                if normalized:
                    model_map[normalized] = f"bedrock/{profile_id}"

        logger.info(f"Fetched {len(model_map)} Bedrock inference profiles for region {region}")
    except OfflineEgressBlocked as blocked:
        # A policy decision, not a failure. Not cached, so a process that
        # leaves offline mode discovers profiles on its next backend.
        note_refusal(blocked, logger)
        return _build_bedrock_fallback_map(region)
    except Exception as e:
        logger.warning(
            f"Failed to fetch Bedrock inference profiles for region {region}: {e}. "
            "Using static fallback model map."
        )
        model_map = _build_bedrock_fallback_map(region)

    # Cache the result
    _bedrock_profiles_cache[cache_key] = model_map
    return model_map


def _parse_bedrock_model_overrides(raw: str | None) -> dict[str, str]:
    """Parse the ``HEADROOM_BEDROCK_MODEL_MAP`` operator override.

    AWS discovery keys the model map by the *normalized model name*, so it
    cannot disambiguate application inference profiles that share one
    underlying model — e.g. a team where ``claude-sonnet-5-kenneth`` and
    ``claude-sonnet-5-jeremy`` both resolve to ``claude-sonnet-5``. When you
    need requests billed to a *specific* application profile (per-user cost
    attribution), pin the mapping explicitly here. The plain name Claude Code
    sends (kept plain so tool-search deferral stays on) resolves to your ARN.

    Format: comma-separated ``name=target`` pairs, where ``target`` is an
    application-inference-profile ARN (routed via the converse endpoint) or
    any LiteLLM model string. Whitespace around pairs is ignored; blank
    entries are skipped.

        HEADROOM_BEDROCK_MODEL_MAP="claude-sonnet-5=arn:aws:bedrock:...:application-inference-profile/x57j1esjrt66,claude-opus-4-8=arn:aws:bedrock:...:application-inference-profile/3dy9ytxuq2ci"
    """
    overrides: dict[str, str] = {}
    if not raw:
        return overrides
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        name, _, target = pair.partition("=")
        name = name.strip()
        target = target.strip()
        if name and target:
            overrides[name] = target
    return overrides


def _normalize_bedrock_profile_id(profile_id: str) -> str | None:
    """Extract standard Anthropic model name from Bedrock profile ID.

    Args:
        profile_id: e.g., "us.anthropic.claude-sonnet-4-20250514-v1:0"
                    or "anthropic.claude-sonnet-4-20250514-v1:0"
                    or "claude-sonnet-4-20250514"
                    or "arn:aws:bedrock:...:application-inference-profile/..."

    Returns:
        Normalized name like "claude-sonnet-4-20250514", or None if not parseable
    """
    import re

    # ARNs are opaque identifiers — cannot be normalized to a standard model name
    if profile_id.startswith("arn:aws:"):
        return None

    # Strip "bedrock/" prefix if present
    if profile_id.startswith("bedrock/"):
        profile_id = profile_id[8:]

    # Strip region prefix (us., eu., apac., au.) or the newer "global."
    # cross-region prefix used by current-gen profiles (e.g.
    # "global.anthropic.claude-sonnet-4-6").
    for prefix in ["us.", "eu.", "apac.", "au.", "global."]:
        if profile_id.startswith(prefix):
            profile_id = profile_id[len(prefix) :]
            break

    # Strip "anthropic." prefix
    if profile_id.startswith("anthropic."):
        profile_id = profile_id[10:]

    # Must be a Claude model
    if not profile_id.startswith("claude"):
        return None

    # Strip version suffix. Legacy dated profiles use "-v1:0" / "-v2:0";
    # newer undated profiles use a bare "-v1" (no colon/revision) or carry
    # no version suffix at all (e.g. "claude-opus-4-8"). Match all three
    # shapes so undated current-gen profiles normalize instead of
    # silently falling out of the resolvable model map.
    normalized = re.sub(r"-v\d+(?::\d+)?$", "", profile_id)
    return normalized if normalized else None


# Legacy static map - kept for non-Bedrock providers
_BEDROCK_MODEL_MAP: dict[str, str] = {}

_VERTEX_MODEL_MAP = {
    # Claude 4.6 (latest, no date suffix)
    "claude-opus-4-6": "vertex_ai/claude-opus-4-6",
    "claude-sonnet-4-6": "vertex_ai/claude-sonnet-4-6",
    # Claude 4.5
    "claude-sonnet-4-5-20250929": "vertex_ai/claude-sonnet-4-5@20250929",
    "claude-opus-4-5-20251101": "vertex_ai/claude-opus-4-5@20251101",
    # Claude 4.1
    "claude-opus-4-1-20250805": "vertex_ai/claude-opus-4-1@20250805",
    # Claude 4
    "claude-sonnet-4-20250514": "vertex_ai/claude-sonnet-4@20250514",
    "claude-opus-4-20250514": "vertex_ai/claude-opus-4@20250514",
    # Claude 3.7
    "claude-3-7-sonnet-20250219": "vertex_ai/claude-3-7-sonnet@20250219",
    # Claude 3.5
    "claude-3-5-sonnet-20241022": "vertex_ai/claude-3-5-sonnet-v2@20241022",
    "claude-3-5-sonnet-20240620": "vertex_ai/claude-3-5-sonnet@20240620",
    "claude-3-5-haiku-20241022": "vertex_ai/claude-3-5-haiku@20241022",
    # Claude 3 (haiku 3 deprecated, others retired)
    "claude-3-opus-20240229": "vertex_ai/claude-3-opus@20240229",
    "claude-3-sonnet-20240229": "vertex_ai/claude-3-sonnet@20240229",
    "claude-3-haiku-20240307": "vertex_ai/claude-3-haiku@20240307",
    # Haiku 4.5
    "claude-haiku-4-5-20251001": "vertex_ai/claude-haiku-4-5@20251001",
}


# Provider Registry - to add a new provider, just add an entry here!
PROVIDER_REGISTRY: dict[str, ProviderConfig] = {
    "bedrock": ProviderConfig(
        name="bedrock",
        display_name="AWS Bedrock",
        model_map=_BEDROCK_MODEL_MAP,
        uses_region=True,
        env_vars=["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"],
    ),
    "vertex_ai": ProviderConfig(
        name="vertex_ai",
        display_name="Google Vertex AI",
        model_map=_VERTEX_MODEL_MAP,
        uses_region=True,
        env_vars=["GOOGLE_APPLICATION_CREDENTIALS"],
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        display_name="OpenRouter",
        model_map={},  # No static map - pass through
        pass_through=True,
        uses_region=False,
        env_vars=["OPENROUTER_API_KEY"],
        model_format_hint="anthropic/claude-3.5-sonnet, openai/gpt-4o, etc.",
    ),
    "azure": ProviderConfig(
        name="azure",
        display_name="Azure OpenAI",
        model_map={},
        uses_region=True,
        env_vars=["AZURE_API_KEY", "AZURE_API_BASE"],
    ),
    "databricks": ProviderConfig(
        name="databricks",
        display_name="Databricks",
        model_map={},  # Pass through - Databricks uses custom model names
        pass_through=True,
        uses_region=False,
        env_vars=["DATABRICKS_API_KEY", "DATABRICKS_API_BASE"],
        model_format_hint="databricks-meta-llama-3-1-70b-instruct, databricks-dbrx-instruct, etc.",
    ),
}


# How long an upstream call may go silent before we give up on it.
#
# WHY THIS EXISTS. There was no timeout here at all, so a request the upstream
# never answered blocked its caller forever. Observed 2026-08-07 under load:
# four agent workers sat on ESTABLISHED connections for 36+ minutes while this
# proxy answered /readyz in 0.11s. No error, no retry, no log line -- the
# client just stops. That is the worst shape a failure can take, because it is
# indistinguishable from slow work and no supervisor can tell the difference.
#
# A float, not an httpx.Timeout, on purpose: litellm expands a float into all
# four httpx phases, so for a STREAMING call this becomes the maximum gap
# BETWEEN CHUNKS rather than a cap on total generation time. A long answer
# streaming steadily is never cut off; a stalled one dies. That is the
# semantic we want, and it falls out of the simpler type.
#
# 600s is deliberately generous -- long enough that no healthy call is at
# risk, short enough that a hang surfaces within a coffee break instead of
# never.
UPSTREAM_TIMEOUT_ENV = "HEADROOM_UPSTREAM_TIMEOUT"
DEFAULT_UPSTREAM_TIMEOUT = 600.0


def _upstream_timeout() -> float:
    """Seconds. Never raises; a junk env value must not disable the timeout."""
    import os

    try:
        v = float(os.getenv(UPSTREAM_TIMEOUT_ENV, DEFAULT_UPSTREAM_TIMEOUT))
    except (TypeError, ValueError):
        return DEFAULT_UPSTREAM_TIMEOUT
    # 0 or negative would mean "no timeout" to httpx, which is the bug.
    return v if v > 0 else DEFAULT_UPSTREAM_TIMEOUT


# Providers that cannot possibly accept an Anthropic `sk-ant-` credential.
#
# Explicit, rather than the inverse "anything not Anthropic": an unrecognised
# provider is usually a compatible or self-hosted gateway, and guessing wrong
# there drops a key that WAS working. Bedrock/Vertex are absent because the
# dispatch sites already skip them entirely (env-based auth).
#
# ponytail: a hand-kept tuple; grow it as targets are confirmed. A registry
# lookup would be the upgrade if this ever outgrows a handful of entries.
_REJECTS_ANTHROPIC_KEY = ("openai", "azure", "gemini")


def _caller_key_travels_to(model: str, key: str) -> bool:
    """Can this inbound credential authenticate the provider we are about to call?

    The caller authenticates to the PROXY. A routing extension may then rewrite
    the model across families mid-request (claude-opus-5 -> gpt-5-mini), and the
    caller's key does not travel with that rewrite: we forward `sk-ant-...` to
    OpenAI and earn a guaranteed 401, which reads downstream as "the cheap model
    failed the task" rather than as the routing bug it is.

    Only an unambiguous mismatch is refused. `sk-ant-` is Anthropic's documented
    vendor-specific prefix, so it cannot authenticate one of the providers above.
    Every other credential -- a plain Bearer token, an OpenAI-style `sk-` that a
    dozen vendors also mint, anything aimed at a compatible or custom gateway --
    is unclassifiable from the string alone and keeps the pass-through.

    Returning False drops the api_key kwarg, so litellm falls back to the target
    provider's own env credential: the only key that can work.
    """
    if not key.startswith("sk-ant-"):
        return True
    try:
        pin_litellm_cost_map_local()
        from litellm import get_llm_provider

        provider = (get_llm_provider(model)[1] or "").lower()
    except Exception:  # noqa: BLE001 - unclassifiable model, keep pass-through
        return True
    return provider not in _REJECTS_ANTHROPIC_KEY


def _caller_key_from_headers(headers: dict[str, str]) -> str:
    """Extract the caller's API key from inbound request headers.

    The ``Authorization`` auth-scheme token is case-insensitive per RFC 7235
    §2.1, so ``Authorization: bearer <key>`` must be read the same as
    ``Bearer <key>``. A case-sensitive ``startswith("Bearer ")`` dropped the
    credential for a lowercase (or otherwise differently-cased) scheme, and the
    request then fell back to the target provider's env key — which may not
    exist, yielding a spurious upstream 401. Only the scheme is case-folded; the
    credential itself is returned verbatim. Falls back to ``x-api-key`` when the
    header carries no bearer credential (matching the prior behavior).
    """
    auth_header = headers.get("authorization", headers.get("Authorization", ""))
    scheme, sep, credentials = auth_header.partition(" ")
    if sep and scheme.lower() == "bearer":
        return credentials
    return headers.get("x-api-key", "")


def get_provider_config(provider: str) -> ProviderConfig:
    """Get provider config, with fallback for unknown providers."""
    if provider in PROVIDER_REGISTRY:
        return PROVIDER_REGISTRY[provider]
    # Fallback for unknown providers - basic pass-through
    return ProviderConfig(
        name=provider,
        display_name=provider.upper(),
        model_map={},
        pass_through=True,
    )


_ANTHROPIC_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    422: "invalid_request_error",
    429: "rate_limit_error",
}

_OPENAI_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "invalid_api_key",
    403: "permission_error",
    404: "model_not_found",
    413: "invalid_request_error",
    422: "invalid_request_error",
    429: "rate_limit_exceeded",
}


def _upstream_client_error(exc: Exception, error_types: dict[int, str]) -> tuple[int, str] | None:
    """Map a LiteLLM exception's own 4xx ``status_code`` to ``(status, error type)``.

    A 4xx status outside ``error_types`` keeps its status with the generic
    ``invalid_request_error`` type. Returns None when the exception carries no
    4xx status, so the caller falls back to matching on the message.
    """
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        return None
    if status in error_types:
        return status, error_types[status]
    if 400 <= status <= 499:
        return status, "invalid_request_error"
    return None


def _anthropic_usage_from_litellm(litellm_usage: Any) -> dict[str, Any]:
    """Map LiteLLM usage to Anthropic-shape usage, surfacing cache tokens.

    LiteLLM's ``prompt_tokens`` is the *total* prompt size including cached
    tokens, while Anthropic's ``input_tokens`` excludes tokens served from or
    written to the prompt cache. Without this mapping a working Bedrock prompt
    cache is invisible to non-streaming clients: they see the full prompt count
    and no cache fields, which looks exactly like the cache being broken
    (see #1345). The streaming/OpenAI paths already surface these fields.

    Cache counters LiteLLM reports as 0 are kept when it reports both: a
    response that read and wrote nothing is a cold cache, which the follow-up
    gate prices. With either counter left off its Usage both stay off, so the
    cache remains unknown.
    """
    cache_read = int(getattr(litellm_usage, "cache_read_input_tokens", 0) or 0)
    cache_write = int(getattr(litellm_usage, "cache_creation_input_tokens", 0) or 0)
    details = getattr(litellm_usage, "prompt_tokens_details", None)
    if details is not None:
        cache_read = cache_read or int(getattr(details, "cached_tokens", 0) or 0)
        # LiteLLM's canonical OpenAI-dialect write field is cache_write_tokens;
        # cache_creation_tokens is its older alias.
        cache_write = cache_write or int(
            getattr(details, "cache_write_tokens", 0)
            or getattr(details, "cache_creation_tokens", 0)
            or 0
        )
    prompt_tokens = int(getattr(litellm_usage, "prompt_tokens", 0) or 0)
    usage: dict[str, Any] = {
        "input_tokens": max(prompt_tokens - cache_read - cache_write, 0),
        # None-guard like the other fields: LiteLLM's Usage always carries the
        # completion_tokens attribute, so the getattr default never fires, but a
        # provider can leave it None. Emitting output_tokens=None would break the
        # RequestOutcome int contract downstream (e.g. prometheus does
        # tokens_output_total += output_tokens -> TypeError).
        "output_tokens": int(getattr(litellm_usage, "completion_tokens", 0) or 0),
    }
    if cache_read or cache_write:
        usage["cache_read_input_tokens"] = cache_read
        usage["cache_creation_input_tokens"] = cache_write
    elif all(
        getattr(litellm_usage, field, None) is not None
        for field in ("cache_read_input_tokens", "cache_creation_input_tokens")
    ):
        # Zeros claim a cold cache only with both counters reported; a lone 0
        # (an OpenAI-mapped read with no write field) stays unknown.
        usage["cache_read_input_tokens"] = 0
        usage["cache_creation_input_tokens"] = 0
    return usage


class _CacheUseRelay:
    """Finds the cache use a LiteLLM stream has received, whether or not it says so.

    LiteLLM takes ``usage`` off the chunks it returns and sends one total after a
    clean end, so a stream that breaks never shows it. It keeps what it received
    in the stream's ``chunks``; each is looked at once.
    """

    def __init__(self) -> None:
        self.stream: Any = None
        self._seen = 0

    def usage(self, *returned: Any) -> dict[str, Any] | None:
        """Newest cache use since the last call. Never raises: callers may be
        handling the stream's own exception."""
        try:
            kept = getattr(self.stream, "chunks", None)
            new = kept[self._seen :] if isinstance(kept, list) else []
            self._seen += len(new)
            for chunk in (*returned, *reversed(new)):
                mapped = _anthropic_usage_from_litellm(getattr(chunk, "usage", None))
                if mapped.get("cache_read_input_tokens") or mapped.get(
                    "cache_creation_input_tokens"
                ):
                    return mapped
        except Exception as e:
            logger.debug("Could not read cache use from a LiteLLM stream: %s", e)
        return None


def _cache_use_event(usage: dict[str, Any]) -> StreamEvent:
    return StreamEvent(
        event_type=UPSTREAM_ANSWERED, data={"type": UPSTREAM_ANSWERED, "usage": usage}
    )


def _convert_anthropic_tool(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert Anthropic tool format to OpenAI function format.

    Shared with the any-llm backend, so both OpenAI-compatible backends send the same shape.

    Anthropic: {"name": "...", "description": "...", "input_schema": {...}}
    OpenAI:    {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    func: dict[str, Any] = {"name": tool.get("name", "")}
    if "description" in tool:
        func["description"] = tool["description"]
    if "input_schema" in tool:
        func["parameters"] = tool["input_schema"]
    return {"type": "function", "function": func}


def _convert_tool_choice(choice: Any) -> Any:
    """Convert Anthropic tool_choice to OpenAI format (shared with the any-llm backend).

    Anthropic: {"type": "auto"}, {"type": "any"}, {"type": "none"}, {"type": "tool", "name": "..."}
    OpenAI:    "auto", "required", "none", {"type": "function", "function": {"name": "..."}}
    """
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict):
        choice_type = choice.get("type", "auto")
        if choice_type == "auto":
            return "auto"
        if choice_type == "any":
            return "required"
        if choice_type == "none":
            # Anthropic's {"type": "none"} means "do not use any tool this turn".
            # Without this branch it fell through to the "auto" default below,
            # inverting the instruction into "you may use tools" — the model
            # could then call a tool the client explicitly forbade. OpenAI's
            # equivalent is the string "none".
            return "none"
        if choice_type == "tool":
            return {"type": "function", "function": {"name": choice.get("name", "")}}
    return "auto"


# Anthropic runs these tools itself. Sent to another vendor's model each would
# become a function it can call but nobody answers, so they are dropped there.
# Anthropic's client-executed built-ins (``bash_*``, ``text_editor_*``,
# ``computer_*``, ``memory_*``) are the caller's to run and are kept.
_ANTHROPIC_SERVER_TOOL_PREFIXES = (
    "web_search_",
    "web_fetch_",
    "code_execution_",
    "tool_search_tool_",
)

# Parameters for client-executed built-ins, which Anthropic declares by type
# alone (no ``input_schema``). Without them a model from another vendor sees a
# bare name and has to guess the arguments. Keyed by type prefix; the computer
# and memory tools keep the bare name, as before.
_CLIENT_BUILTIN_SCHEMAS: dict[str, dict[str, Any]] = {
    "bash_": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run."},
            "restart": {
                "type": "boolean",
                "description": "Restart the shell session instead of running a command.",
            },
        },
    },
    "text_editor_": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "One of view, create, str_replace or insert.",
            },
            "path": {"type": "string", "description": "Absolute path of the file."},
            "file_text": {"type": "string", "description": "Content for create."},
            "old_str": {"type": "string", "description": "Exact text to replace."},
            "new_str": {"type": "string", "description": "Replacement or inserted text."},
            "insert_line": {"type": "integer", "description": "Line to insert after."},
            "view_range": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "[start, end] lines to view; end -1 means to the end.",
            },
        },
        "required": ["command", "path"],
    },
}


def _is_anthropic_server_tool(tool: Any) -> bool:
    kind = tool.get("type") if isinstance(tool, dict) else None
    return isinstance(kind, str) and kind.startswith(_ANTHROPIC_SERVER_TOOL_PREFIXES)


# ``tools`` entries that describe tools rather than define one: a hosted MCP
# server Anthropic connects to, and a reference to a tool loaded by search
# (whose definition, when the client has it, is a separate entry).
_ANTHROPIC_TOOL_METADATA_TYPES = frozenset({"mcp_toolset", "tool_reference"})


def _is_anthropic_tool_metadata(tool: Any) -> bool:
    kind = tool.get("type") if isinstance(tool, dict) else None
    return isinstance(kind, str) and kind in _ANTHROPIC_TOOL_METADATA_TYPES


def _with_builtin_schema(tool: Any) -> Any:
    """``tool`` with parameters for a client-executed built-in that has none."""
    kind = tool.get("type") if isinstance(tool, dict) else None
    if not isinstance(kind, str) or "input_schema" in tool:
        return tool
    for prefix, schema in _CLIENT_BUILTIN_SCHEMAS.items():
        if kind.startswith(prefix):
            return {**tool, "input_schema": schema}
    return tool


def _translated_tool_kwargs(
    body: dict[str, Any], *, cross_vendor: bool, bedrock: bool
) -> tuple[dict[str, Any], str | None]:
    """The ``tools`` and ``tool_choice`` kwargs for ``body``, and an error.

    The error is set when a request for another vendor's model forces a tool
    that is not among the tools sent there (an Anthropic server tool, or a name
    never defined), or demands a tool (``{"type": "any"}`` or the string
    ``"required"``) when none was defined or none is left: sending the choice
    anyway would name a function that does not exist, or demand one that cannot
    be called, which the target rejects or quietly ignores. A choice that does not force a
    tool is left out when no tool is left, since it cannot stand alone.
    """
    kwargs: dict[str, Any] = {}
    remaining: list[Any] | None = None
    dropped: set[str] = set()
    if "tools" in body:
        tools_in = body["tools"]
        if cross_vendor:
            dropped = {str(t.get("name")) for t in tools_in if _is_anthropic_server_tool(t)}
            tools_in = [
                _with_builtin_schema(t)
                for t in tools_in
                if not _is_anthropic_server_tool(t) and not _is_anthropic_tool_metadata(t)
            ]
        # Bedrock Converse API hard-rejects tool names over 64 chars.
        # Claude Code injects every globally-added claude.ai MCP connector
        # tool into every request, even disabled ones; a single oversized
        # name 401s the whole call. Drop them before conversion instead.
        if bedrock:
            tools_in = [t for t in tools_in if len(t.get("name", "")) <= 64]
        remaining = tools_in
        if tools_in or not cross_vendor:
            kwargs["tools"] = [_convert_anthropic_tool(t) for t in tools_in]
    if "tool_choice" not in body:
        return kwargs, None
    choice = body["tool_choice"]
    if cross_vendor:
        if isinstance(choice, dict):
            kind, name = choice.get("type"), choice.get("name")
        else:
            # The legacy OpenAI string "required" is the same demand as {"type": "any"}.
            kind, name = ("any" if choice == "required" else choice), None
        if kind == "any" and not remaining:
            if not body.get("tools"):
                return kwargs, (
                    "tool_choice requires a tool, but the request defines no tools. "
                    "Define a tool in tools, or do not require one."
                )
            return kwargs, (
                "tool_choice requires a tool, but every tool in the request is one only "
                "Anthropic runs, so none can be sent to a model from another vendor."
            )
        if kind == "tool" and name in dropped:
            return kwargs, (
                f"tool_choice forces {name!r}, a tool only Anthropic runs, so it cannot be "
                "sent to a model from another vendor. Send this request to a Claude model, "
                "or do not force that tool."
            )
        sent_names = {t.get("name") for t in remaining or [] if isinstance(t, dict)}
        if kind == "tool" and name not in sent_names:
            return kwargs, (
                f"tool_choice forces {name!r}, but no tool by that name is left to send to "
                "a model from another vendor (tools only Anthropic runs are removed). "
                "Define that tool in tools, or do not force it."
            )
    if cross_vendor and remaining is not None and not remaining:
        return kwargs, None
    kwargs["tool_choice"] = _convert_tool_choice(choice)
    return kwargs, None


# Anthropic effort -> OpenAI ``reasoning_effort``. ``xhigh``/``max`` clamp to
# ``high``: litellm refuses ``xhigh`` for the current GPT models before sending.
_OPENAI_EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
_OPENAI_EFFORT_ORDER = ("low", "medium", "high")

# The lowest effort a model takes, for models that refuse ``low``. OpenAI's GPT-5
# Pro takes only ``high``; GPT-5.2 Pro and later Pro models start at ``medium``.
# Matched by name, dated snapshots included, because the litellm catalog in the
# lock does not record which efforts these models refuse.
_OPENAI_EFFORT_FLOORS = (
    (re.compile(r"gpt-5-pro(-\d{4}-\d{2}-\d{2})?"), "high"),
    (re.compile(r"gpt-5\.\d+-pro(-\d{4}-\d{2}-\d{2})?"), "medium"),
)


def _openai_reasoning_effort(body: dict[str, Any], model: str) -> str | None:
    """The OpenAI ``reasoning_effort`` a Claude request asks of ``model``, if it asks.

    An explicit ``output_config.effort`` wins. Otherwise a fixed thinking budget
    is bucketed with the thresholds litellm uses for the reverse mapping
    (1024/2048/4096). No thinking config, ``disabled`` and bare ``adaptive``
    return None, so the target model's own default applies: ``none`` is not a
    safe stand-in, because some models (gpt-6.1-sol) reject it. An effort below
    the lowest one ``model`` takes is raised to that one.
    """
    output_config = body.get("output_config")
    effort = output_config.get("effort") if isinstance(output_config, dict) else None
    if isinstance(effort, str) and effort in _OPENAI_EFFORT:
        wanted = _OPENAI_EFFORT[effort]
    else:
        thinking = body.get("thinking")
        if not isinstance(thinking, dict) or thinking.get("type") != "enabled":
            return None
        budget = thinking.get("budget_tokens")
        if not isinstance(budget, int) or isinstance(budget, bool):
            return None
        wanted = "low" if budget < 2048 else "medium" if budget < 4096 else "high"
    name = model.removeprefix("openai/")
    for pattern, floor in _OPENAI_EFFORT_FLOORS:
        if pattern.fullmatch(name):
            return max(wanted, floor, key=_OPENAI_EFFORT_ORDER.index)
    return wanted


def _is_complete_json(text: str) -> bool:
    """Whether ``text`` is a whole JSON document, not a prefix of one."""
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _parse_tool_arguments(arguments: Any) -> Any:
    """Parse tool call arguments from string to dict.

    LiteLLM/OpenAI returns arguments as a JSON string,
    but Anthropic expects input as a parsed dict.
    """
    if isinstance(arguments, str):
        try:
            return json.loads(arguments)
        except (json.JSONDecodeError, TypeError):
            return arguments
    return arguments


def _anthropic_image_to_openai(block: dict[str, Any]) -> dict[str, Any] | None:
    """Convert an Anthropic ``image`` block to an OpenAI ``image_url`` part.

    Same mapping as ``AnyLLMBackend._convert_content_blocks``. Returns None for a
    source type it does not know, so that block is skipped as before.
    """
    source = block.get("source") or {}
    if source.get("type") == "base64":
        media_type = source.get("media_type", "image/png")
        url = f"data:{media_type};base64,{source.get('data', '')}"
    elif source.get("type") == "url":
        url = source.get("url", "")
    else:
        return None
    return {"type": "image_url", "image_url": {"url": url}}


# Tier value only Anthropic accepts. OpenAI 400s on it ("Invalid value:
# 'standard_only'", param service_tier); unset is each vendor's default.
_ANTHROPIC_ONLY_SERVICE_TIER = "standard_only"


def _forwards_service_tier(body: dict[str, Any], litellm_model: str) -> bool:
    """Whether the body's ``service_tier`` may go to ``litellm_model``."""
    if "service_tier" not in body:
        return False
    # Compare with ==, not a set lookup: an invalid non-string value (e.g. a
    # list) must reach the upstream and get its 400, not raise TypeError here.
    return body["service_tier"] != _ANTHROPIC_ONLY_SERVICE_TIER or (
        _is_anthropic_family_model(litellm_model)
    )


def _is_anthropic_family_model(litellm_model: str) -> bool:
    """True when the resolved litellm target speaks the Anthropic Messages
    dialect: the Anthropic API, Bedrock-Claude, Vertex-Claude, Azure-Claude.

    Only these accept — and on a tool-use continuation *require* — the prior
    assistant turn's signed ``thinking`` blocks echoed back verbatim. Any other
    target (OpenAI, DeepSeek, ...) must instead have thinking stripped, because
    litellm forwards a stray ``thinking_blocks``/``reasoning_content`` field to
    them unchanged and they reject the unknown key. Keyed on the model id, not
    ``self.provider``, so a Bedrock/Vertex backend serving a Claude profile is
    recognised while the same backend serving a non-Claude model is not.

    Known limitation: a substring test on the resolved id. An OPAQUE Bedrock
    application-inference-profile ARN naming neither "claude" nor "anthropic"
    reads as non-family, so thinking is stripped even though the target is
    Claude; operators using such an ARN should map it to an id carrying the
    model name. Conversely a non-Claude model whose id happens to contain
    "claude" would be treated as family.
    """
    m = (litellm_model or "").lower()
    return "claude" in m or "anthropic" in m


def _accepts_native_thinking(litellm_model: str) -> bool:
    """True when ``thinking`` can be passed to litellm as its own argument.

    A Claude model id is not enough: an OpenAI-compatible gateway serving Claude
    (``openai/claude-...``) uses an adapter that rejects or drops the argument,
    so it has to keep travelling in ``extra_body``.
    """
    if not _is_anthropic_family_model(litellm_model):
        return False
    try:
        model, provider, _, _ = litellm.get_llm_provider(litellm_model)
        supported = litellm.get_supported_openai_params(model=model, custom_llm_provider=provider)
    except Exception:
        return False
    return "thinking" in (supported or [])


def _thinking_block_to_dict(block: Any) -> dict[str, Any]:
    """Normalise a litellm thinking block (dict or pydantic) to a plain dict."""
    if isinstance(block, dict):
        return block
    if hasattr(block, "model_dump"):
        try:
            dumped = block.model_dump(exclude_none=True)
            if isinstance(dumped, dict):
                return dumped
        except Exception:  # noqa: BLE001 - fall through to attribute scrape
            pass
    return {
        k: getattr(block, k)
        for k in ("type", "thinking", "signature", "data")
        if getattr(block, k, None) is not None
    }


def _extract_thinking_content_blocks(message: Any) -> list[dict[str, Any]]:
    """Anthropic-shaped ``thinking``/``redacted_thinking`` content blocks to
    prepend to a rebuilt Anthropic response, taken from litellm's
    ``message.thinking_blocks``.

    Only blocks that can be legally replayed are emitted: a ``thinking`` block
    is kept only if it carries a real ``signature`` (Anthropic validates it
    cryptographically and 400s an unsigned block on the next turn), and a
    ``redacted_thinking`` block only if it carries its opaque ``data``. Bare,
    signatureless reasoning text is dropped rather than turned into a poison
    block the client cannot send back.
    """
    raw = getattr(message, "thinking_blocks", None) or []
    out: list[dict[str, Any]] = []
    for block in raw:
        bd = _thinking_block_to_dict(block)
        btype = bd.get("type")
        if btype == "redacted_thinking":
            if bd.get("data"):
                out.append({"type": "redacted_thinking", "data": bd["data"]})
        elif btype in (None, "thinking"):
            signature = bd.get("signature")
            if signature:
                out.append(
                    {
                        "type": "thinking",
                        "thinking": bd.get("thinking") or "",
                        "signature": signature,
                    }
                )
    return out


def _reasoning_from_stream_delta(delta: Any) -> tuple[str, str | None]:
    """Incremental reasoning text and (if present) signature from a litellm
    streaming delta. Prefers ``reasoning_content`` for the text and reads the
    signature off ``thinking_blocks`` (where litellm places it, usually on the
    final reasoning chunk)."""
    text = getattr(delta, "reasoning_content", None) or ""
    signature: str | None = None
    for block in getattr(delta, "thinking_blocks", None) or []:
        bd = _thinking_block_to_dict(block)
        if not text and bd.get("thinking"):
            text = bd["thinking"]
        if bd.get("signature"):
            signature = bd["signature"]
    return text, signature


def _bedrock_base_model_id(litellm_model: str) -> str:
    """The foundation-model ID for a mapped Bedrock model.

    CountTokens rejects inference-profile IDs ("us.anthropic.claude-...",
    "global.anthropic.claude-...") with "The provided model doesn't support
    counting tokens"; it takes the base model ID ("anthropic.claude-...").
    """
    model_id = litellm_model.removeprefix("bedrock/")
    for route in ("converse/", "invoke/"):
        model_id = model_id.removeprefix(route)
    if model_id.startswith(_BEDROCK_CROSS_REGION_PREFIXES):
        model_id = model_id.split(".", 1)[1]
    return model_id


class LiteLLMBackend(Backend):
    """Backend using LiteLLM for multi-provider support.

    Supports any provider LiteLLM supports:
    - bedrock: AWS Bedrock (uses AWS credentials)
    - vertex_ai: Google Vertex AI (uses GCP credentials)
    - openrouter: OpenRouter (400+ models via single API)
    - azure: Azure OpenAI (uses Azure credentials)
    - And 100+ more...

    To add a new provider, just add an entry to PROVIDER_REGISTRY above.
    """

    def _public_error_message(self, exc: BaseException, raw_text: str) -> str:
        """Client-safe error text (public_errors contract).

        For Vertex, a fixed setup hint is appended when the raw text shows a
        missing SDK or ADC; the raw text itself only ever reaches the log.
        """
        if self.provider in ("vertex_ai", "vertex_ai_beta"):
            from headroom.providers.vertex import public_backend_error_message

            return public_backend_error_message(exc, raw_text)
        return client_message(exc, raw_text)

    def __init__(
        self,
        provider: str = "bedrock",
        region: str | None = None,
        profile_name: str | None = None,
        **kwargs: Any,
    ):
        """Initialize LiteLLM backend.

        Args:
            provider: LiteLLM provider prefix (bedrock, vertex_ai, openrouter, etc.)
            region: Cloud region (provider-specific)
            profile_name: AWS named profile for credential resolution (bedrock only).
                          When set, boto3 uses this profile (e.g. an SSO profile) instead
                          of the ambient credentials. Ignored for non-bedrock providers.
            **kwargs: Additional provider-specific config
        """
        if not LITELLM_AVAILABLE:
            raise ImportError(
                "litellm is required for LiteLLMBackend. Install with: pip install litellm"
            )

        self.provider = provider
        self.region = region
        self.profile_name = profile_name
        self.kwargs = kwargs
        self._bedrock_runtime: Any = None  # boto3 client, built on first count_tokens
        # True when route advice, not the operator's --backend, chose the provider.
        self.from_route_advice = False

        # Get provider config from registry
        self._config = get_provider_config(provider)

        # For Bedrock, fetch model map dynamically from AWS API
        if provider == "bedrock":
            # litellm takes the botocore-backed `_auth_with_aws_session_token`
            # path as soon as temporary credentials (AWS_SESSION_TOKEN) are
            # present. botocore is an optional dependency (the `bedrock`
            # extra); when it is absent — as in the slim default Docker image —
            # the failure only surfaces at request time as a misleading
            # `authentication_error: No module named 'botocore'` (#1551). Fail
            # fast at startup with an actionable message instead.
            if os.environ.get("AWS_SESSION_TOKEN") and importlib.util.find_spec("botocore") is None:
                raise ImportError(
                    "Bedrock with temporary credentials (AWS_SESSION_TOKEN) requires "
                    "botocore, which is not installed. Install the bedrock extra: "
                    "pip install 'headroom-ai[bedrock]' (or pip install botocore)."
                )
            self._model_map = _fetch_bedrock_inference_profiles(region, profile_name=profile_name)
            litellm.set_verbose = False  # Reduce noise
        else:
            self._model_map = self._config.model_map

        # Operator override map (all providers; only meaningful for Bedrock
        # today). Lets you pin a plain model name to a specific target the
        # AWS discovery can't disambiguate — e.g. a per-user application
        # inference profile ARN for cost attribution. See
        # `_parse_bedrock_model_overrides`.
        self._model_overrides = _parse_bedrock_model_overrides(
            os.environ.get("HEADROOM_BEDROCK_MODEL_MAP")
        )
        if self._model_overrides:
            logger.info(
                f"Loaded {len(self._model_overrides)} Bedrock model override(s) "
                f"from HEADROOM_BEDROCK_MODEL_MAP: {sorted(self._model_overrides)}"
            )

        # Opt-in (rollout feature): mark the system prompt for Bedrock prompt
        # caching on the OpenAI-format path, where clients such as OpenAI-compat
        # gateways never send `cache_control` themselves.
        from headroom.rollout import resolve_rollout

        self._openai_prompt_caching = provider == "bedrock" and resolve_rollout().is_enabled(
            "bedrock_openai_prompt_caching"
        )

        logger.info(f"LiteLLM backend initialized (provider={provider}, region={region})")

    @property
    def name(self) -> str:
        return f"litellm-{self.provider}"

    def _is_bearer_for_another_upstream(self, key: str) -> bool:
        """True for a bearer minted for the operator's upstream, on an advised provider.

        LiteLLM then uses that provider's own configured key.
        """
        return self.from_route_advice and key == operator_upstream_bearer.get()

    def map_model_id(self, anthropic_model: str) -> str:
        """Map Anthropic model ID to LiteLLM model string.

        Handles various input formats:
        - "claude-sonnet-4-20250514" (standard Anthropic)
        - "anthropic.claude-sonnet-4-20250514-v1:0" (Bedrock without region)
        - "us.anthropic.claude-sonnet-4-20250514-v1:0" (Bedrock with region)
        - "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0" (LiteLLM format)
        - "arn:aws:bedrock:...:application-inference-profile/..." (application inference profile)
        """
        # Operator override wins over everything — an explicit pin the AWS
        # discovery cannot express (e.g. a per-user application inference
        # profile). Keyed by the plain name Claude Code sends.
        override = self._model_overrides.get(anthropic_model)
        if override:
            if override.startswith("arn:aws:"):
                # Application inference profile ARNs must use the converse
                # route — the invoke route rejects ARNs with HTTP 400.
                return f"bedrock/converse/{override}"
            if override.startswith(f"{self.provider}/"):
                return override
            return f"{self.provider}/{override}"

        # Check direct mapping first
        if anthropic_model in self._model_map:
            return self._model_map[anthropic_model]

        # For Bedrock, try to normalize various input formats
        if self.provider == "bedrock":
            # Application inference profile ARNs must use the converse route —
            # the invoke route rejects ARNs with HTTP 400.
            if anthropic_model.startswith("arn:aws:"):
                return f"bedrock/converse/{anthropic_model}"

            # Cross-region prefixed IDs are already fully qualified system-defined
            # profile IDs — pass through directly.  Normalizing and re-looking them
            # up in the discovery map can route the request to a wrong or
            # unauthorized profile (e.g. an APPLICATION profile in the same account
            # that also wraps the same foundation model). This applies whether the
            # prefix arrives bare ("us.anthropic...") or already LiteLLM-qualified
            # ("bedrock/us.anthropic...").
            if anthropic_model.startswith(_BEDROCK_CROSS_REGION_PREFIXES):
                return f"bedrock/{anthropic_model}"
            if anthropic_model.startswith("bedrock/") and anthropic_model[
                len("bedrock/") :
            ].startswith(_BEDROCK_CROSS_REGION_PREFIXES):
                return anthropic_model

            normalized = _normalize_bedrock_profile_id(anthropic_model)
            if normalized and normalized in self._model_map:
                return self._model_map[normalized]

            # Undated alias ("claude-haiku-4-5") for a model Bedrock only lists
            # dated ("claude-haiku-4-5-20251001"): use the newest snapshot.
            # Without this the fallback below builds an ID Bedrock rejects.
            # Operator overrides count as listed snapshots too (discovery lists
            # them), and an override wins exactly as it does for its own name.
            snapshot = (
                newest_snapshot(normalized, {*self._model_map, *self._model_overrides})
                if normalized
                else None
            )
            if snapshot:
                return (
                    self.map_model_id(snapshot)
                    if snapshot in self._model_overrides
                    else self._model_map[snapshot]
                )

            # Bedrock fallback: construct a valid region-prefixed model ID.
            # Without this, bare model names like "claude-sonnet-4-20250514"
            # would become "bedrock/claude-sonnet-4-20250514" which is not a
            # valid Bedrock model identifier.
            if "/" not in anthropic_model and anthropic_model.startswith("claude"):
                region_prefix = _bedrock_region_prefix(self.region or "us-east-1")
                return f"bedrock/{region_prefix}.anthropic.{anthropic_model}-v1:0"

        # Pass-through providers: prepend provider prefix
        if self._config.pass_through:
            # If already has provider prefix, use as-is
            if anthropic_model.startswith(f"{self.provider}/"):
                return anthropic_model
            # Otherwise prepend provider/
            return f"{self.provider}/{anthropic_model}"

        # Only the configured provider's own prefix may pass through untouched.
        # Any other slash-qualified string would let a client-supplied model
        # select a different LiteLLM provider (and egress host).
        if anthropic_model.startswith(f"{self.provider}/"):
            return anthropic_model

        # Fallback: construct provider/model format
        return f"{self.provider}/{anthropic_model}"

    def bedrock_model_ids(self) -> list[str] | None:
        """Model names this Bedrock backend can serve, or None for other providers.

        Clients that discover models from the gateway (Claude Desktop in
        gateway mode asks ``GET /v1/models``) need this answered locally: in
        Bedrock mode there is no Anthropic account to ask.
        """
        if self.provider != "bedrock":
            return None
        return sorted(set(self._model_map) | set(self._model_overrides))

    async def count_tokens(self, body: dict[str, Any], headers: dict[str, str]) -> int | None:
        """Input tokens from Bedrock's CountTokens API; None for other providers.

        In Bedrock mode there is no Anthropic account to pass
        ``/v1/messages/count_tokens`` to (clients send a placeholder key).

        Support boundary: CountTokens covers models served through InvokeModel.
        A model pinned to Bedrock's Mantle endpoint (``HEADROOM_BEDROCK_MODEL_MAP``
        value ``mantle/...`` or ``bedrock_mantle/...``) cannot be counted; that
        raises ``ProviderError`` with ``reason="unsupported_model"`` and status
        400 instead of calling CountTokens or falling back to Anthropic.
        """
        if self.provider != "bedrock":
            return None
        # Local imports: headroom.providers.anthropic pulls in litellm at import time.
        from headroom.exceptions import ProviderError
        from headroom.providers.anthropic import sanitize_anthropic_model_id

        mapped = self.map_model_id(sanitize_anthropic_model_id(body.get("model", "")))
        if mapped.removeprefix("bedrock/").startswith(_BEDROCK_MANTLE_ROUTES):
            # Mantle serves the Anthropic-native API, not InvokeModel, and has no
            # CountTokens equivalent; asking InvokeModel's CountTokens would count
            # against a model the operator did not route to.
            raise ProviderError(
                "Bedrock Mantle models have no CountTokens API",
                details={"model": mapped, "status": 400, "reason": "unsupported_model"},
            )
        model_id = _bedrock_base_model_id(mapped)
        invoke_body = {k: v for k, v in body.items() if k in _BEDROCK_INVOKE_BODY_KEYS}
        if isinstance(invoke_body.get("thinking"), dict):
            # Claude Code sends first-party-only ``display`` values Bedrock rejects.
            invoke_body["thinking"] = {
                k: v for k, v in invoke_body["thinking"].items() if k != "display"
            }
        invoke_body["anthropic_version"] = _BEDROCK_ANTHROPIC_VERSION
        # CountTokens validates the body as an InvokeModel call, which needs it.
        # Bedrock requires max_tokens, and above a thinking budget when one is set.
        thinking = invoke_body.get("thinking")
        budget = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        invoke_body.setdefault("max_tokens", budget + 1 if isinstance(budget, int) else 1)
        payload = json.dumps(invoke_body).encode()
        return await asyncio.to_thread(self._bedrock_count_tokens, model_id, payload)

    def _bedrock_count_tokens(self, model_id: str, payload: bytes) -> int:
        """Blocking CountTokens call; boto errors become ``ProviderError`` with a status."""
        from headroom.exceptions import ProviderError

        try:
            import boto3
            from botocore.exceptions import (
                BotoCoreError,
                ClientError,
                CredentialRetrievalError,
                NoCredentialsError,
                PartialCredentialsError,
                ProfileNotFound,
                SSOError,
                TokenRetrievalError,
            )
        except ImportError as exc:
            raise ProviderError(
                "Counting tokens on Bedrock needs boto3. Install the bedrock extra: "
                "pip install 'headroom-ai[bedrock]'.",
                details={"status": 500},
            ) from exc

        context = {"model": model_id, "region": self.region or "default"}
        try:
            if self._bedrock_runtime is None:
                session = (
                    boto3.Session(profile_name=self.profile_name)
                    if self.profile_name
                    else boto3.Session()
                )
                self._bedrock_runtime = session.client("bedrock-runtime", region_name=self.region)
            response = self._bedrock_runtime.count_tokens(
                modelId=model_id, input={"invokeModel": {"body": payload}}
            )
        except ClientError as exc:
            err = exc.response.get("Error", {})
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 502
            raise ProviderError(
                f"Bedrock CountTokens failed ({err.get('Code', 'error')}): "
                f"{err.get('Message', exc)}",
                details={**context, "status": int(status)},
            ) from exc
        except (
            NoCredentialsError,
            PartialCredentialsError,
            CredentialRetrievalError,
            TokenRetrievalError,
            SSOError,
            ProfileNotFound,
        ) as exc:
            raise ProviderError(
                f"AWS credentials for Bedrock are unavailable "
                f"(profile: {self.profile_name or 'default'}): {exc}. "
                "Refresh them (e.g. `aws sso login`) and retry.",
                details={**context, "status": 401},
            ) from exc
        except BotoCoreError as exc:
            raise ProviderError(
                f"Could not reach Bedrock CountTokens: {exc}",
                details={**context, "status": 502},
            ) from exc
        return int(response["inputTokens"])

    def supports_model(self, model: str) -> bool:
        """Check if model is supported."""
        # Pass-through providers accept any model
        if self._config.pass_through:
            return True
        return "claude" in model.lower() or model in self._model_map

    def _convert_messages_for_litellm(
        self,
        messages: list[dict[str, Any]],
        preserve_thinking: bool = False,
    ) -> list[dict[str, Any]]:
        """Convert Anthropic message format to LiteLLM/OpenAI format.

        Anthropic and OpenAI have different representations for tool calls:
        - Anthropic: assistant content blocks with type=tool_use, user content blocks with type=tool_result
        - OpenAI: assistant message with tool_calls field, separate role=tool messages

        This method converts Anthropic-style messages to OpenAI-style so LiteLLM
        can send them to any provider.

        When ``preserve_thinking`` is set (Anthropic-family target only), an
        assistant turn's ``thinking``/``redacted_thinking`` blocks are carried
        through on the outgoing message's ``thinking_blocks`` field. litellm's
        own Anthropic and Bedrock request transforms read that field and forward
        the blocks — signature and position intact — which Anthropic *requires*
        on a tool-use continuation. Left unset (cross-vendor target), the blocks
        are dropped: litellm would otherwise ship the unknown field to a
        non-Anthropic provider, which rejects it.
        """
        converted: list[dict[str, Any]] = []
        # User messages built from what tool_result turns could not put in a
        # tool message. Held until the next message that has no tool_result:
        # a client may send parallel results as consecutive user messages, and
        # every tool message of that run has to come before any of this.
        after_tool_results: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Handle string content directly
            if isinstance(content, str):
                converted.extend(after_tool_results)
                after_tool_results = []
                converted.append({"role": role, "content": content})
                continue

            # Handle content blocks (Anthropic style)
            if isinstance(content, list):
                # Separate blocks by type
                text_parts = []
                tool_use_blocks = []
                tool_result_blocks = []
                thinking_blocks: list[dict[str, Any]] = []
                # Ordered text + image parts; only used when the turn has an image.
                parts: list[dict[str, Any]] = []
                has_image = False

                for block in content:
                    if not isinstance(block, dict):
                        continue
                    block_type = block.get("type", "")
                    if block_type == "text":
                        text_parts.append(block.get("text", ""))
                        text_part: dict[str, Any] = {"type": "text", "text": block.get("text", "")}
                        if "cache_control" in block:
                            text_part["cache_control"] = block["cache_control"]
                        parts.append(text_part)
                    elif block_type == "image":
                        image_part = _anthropic_image_to_openai(block)
                        if image_part:
                            parts.append(image_part)
                            has_image = True
                    elif block_type == "tool_use":
                        tool_use_blocks.append(block)
                    elif block_type == "tool_result":
                        tool_result_blocks.append(block)
                    elif block_type == "redacted_thinking":
                        if block.get("data"):
                            thinking_blocks.append(block)
                    elif block_type == "thinking":
                        # Only a signed block is legal to replay: Anthropic 400s
                        # an unsigned thinking block, and litellm would drop it
                        # anyway. Symmetric with the response-side guard.
                        if block.get("signature"):
                            thinking_blocks.append(block)

                if not tool_result_blocks:
                    converted.extend(after_tool_results)
                    after_tool_results = []

                # tool_result blocks → OpenAI "tool" role messages
                if tool_result_blocks:
                    # Bedrock requires the tool role messages to follow the
                    # assistant tool_calls message with nothing in between, so
                    # every tool message of the turn is emitted first. What an
                    # OpenAI tool message cannot carry (sibling text and image
                    # blocks, images inside a tool_result) follows in one user
                    # message, which litellm folds into the same Bedrock or
                    # Anthropic user turn, after the tool results. That message
                    # waits in after_tool_results for the run to end.
                    lifted_images: list[dict[str, Any]] = []
                    for tr in tool_result_blocks:
                        tr_content = tr.get("content", "")
                        if isinstance(tr_content, list):
                            # A tool_result content list is usually
                            # ``{"type":"text",...}`` blocks, but a client may put
                            # a bare string in the list. ``b.get`` on a str raised
                            # AttributeError and 500'd the whole request; accept
                            # bare strings and skip other blocks.
                            text_pieces: list[str] = []
                            for b in tr_content:
                                if isinstance(b, str):
                                    text_pieces.append(b)
                                elif isinstance(b, dict) and b.get("type") == "text":
                                    text_pieces.append(b.get("text", ""))
                                elif isinstance(b, dict) and b.get("type") == "image":
                                    image_part = _anthropic_image_to_openai(b)
                                    if image_part:
                                        lifted_images.append(
                                            {
                                                "type": "text",
                                                "text": "[Image from the result of tool call "
                                                f"{tr['tool_use_id']}]",
                                            }
                                        )
                                        lifted_images.append(image_part)
                            tr_content = "\n".join(text_pieces)
                        if tr.get("is_error"):
                            # An OpenAI tool message has no error field and litellm
                            # sets none for Anthropic or Bedrock, so the flag stops
                            # here; the result text itself is still sent.
                            logger.debug(
                                "LiteLLM backend: is_error on a tool_result is not forwarded"
                            )
                        tool_msg: dict[str, Any] = {
                            "role": "tool",
                            "tool_call_id": tr["tool_use_id"],
                            "content": str(tr_content),
                        }
                        # Claude Code's moving cache breakpoint usually lands on the
                        # tail tool_result, not just the system prompt. Carry
                        # cache_control through so LiteLLM's Bedrock Converse
                        # transformation can inject a cachePoint here too (#1390
                        # covers the system-prompt/text-block case; this is the
                        # tool_result case, out of scope there).
                        if "cache_control" in tr:
                            tool_msg["cache_control"] = tr["cache_control"]
                        converted.append(tool_msg)
                    # Blank text alone is not worth a message: providers reject it.
                    if not (lifted_images or has_image or any(t.strip() for t in text_parts)):
                        continue
                    parts = lifted_images + parts
                    has_image = has_image or bool(lifted_images)
                    # A tool_result turn never becomes an assistant message.
                    tool_use_blocks = []

                # tool_use blocks → OpenAI assistant message with tool_calls
                if tool_use_blocks:
                    assistant_msg: dict[str, Any] = {"role": "assistant"}
                    if text_parts:
                        assistant_msg["content"] = "\n".join(text_parts)
                    else:
                        assistant_msg["content"] = None
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tu["id"],
                            "type": "function",
                            "function": {
                                "name": tu["name"],
                                "arguments": json.dumps(tu.get("input", {})),
                            },
                        }
                        for tu in tool_use_blocks
                    ]
                    # Anthropic 400s a tool continuation whose assistant turn
                    # carried thinking but lost it here. litellm's Anthropic /
                    # Bedrock transforms read thinking_blocks off the message and
                    # re-emit them, signature and lead position intact.
                    if preserve_thinking and thinking_blocks:
                        assistant_msg["thinking_blocks"] = thinking_blocks
                    converted.append(assistant_msg)
                    continue

                # Simple text only (or a thinking-only assistant turn), or what
                # was left of a tool_result turn
                simple_msg: dict[str, Any] = {
                    "role": role,
                    "content": "\n".join(text_parts) if text_parts else "",
                }
                # User turns only: litellm's Bedrock transform raises on an
                # assistant-turn image, which this code has always dropped.
                if has_image and role == "user":
                    simple_msg["content"] = parts
                elif any("cache_control" in p for p in parts):
                    # A joined string can't carry the breakpoint: litellm's Bedrock
                    # Converse transform only emits a cachePoint for a marked content
                    # part, as with the tool_result and system paths.
                    simple_msg["content"] = [p for p in parts if p["type"] == "text"]
                if preserve_thinking and thinking_blocks and role == "assistant":
                    simple_msg["thinking_blocks"] = thinking_blocks
                if tool_result_blocks:
                    after_tool_results.append(simple_msg)
                else:
                    converted.append(simple_msg)

        converted.extend(after_tool_results)
        return converted

    def _apply_openai_params(self, kwargs: dict[str, Any], body: dict[str, Any]) -> None:
        """Fit a Claude request's effort, sampling and tool choice to an OpenAI target.

        OpenAI only: it is the provider this mapping was verified against. The
        effort is left out for a model litellm says takes none (gpt-4o), and so
        are ``stop``, ``temperature`` and ``top_p`` for a model litellm lists
        without them (``stop`` on the GPT-5 family). With an effort set,
        reasoning is active, which rules out ``top_p`` and any ``temperature``
        but 1. This does not use ``drop_params``: that would also let litellm
        silently drop a forced ``tool_choice``. A model missing from litellm's
        catalog (such as gpt-6-luna in older litellm) is listed without
        ``tool_choice``, so the choice is passed through explicitly instead.
        """
        if self.provider != "openai":
            return
        model = kwargs["model"].removeprefix("openai/")
        supported = litellm.get_supported_openai_params(model, custom_llm_provider="openai") or ()
        effort = _openai_reasoning_effort(body, model)
        if effort and "reasoning_effort" in supported:
            kwargs["reasoning_effort"] = effort
            kwargs.pop("top_p", None)
            if kwargs.get("temperature", 1) != 1:
                del kwargs["temperature"]
        for name in ("stop", "temperature", "top_p"):
            if name in kwargs and name not in supported:
                del kwargs[name]
        if "tool_choice" in kwargs:
            kwargs["allowed_openai_params"] = ["tool_choice"]

    def _system_field_to_message(self, system: Any) -> dict[str, Any]:
        """Convert Anthropic's top-level `system` field to an OpenAI-style message.

        `system` can be a plain string or a list of content blocks, each of
        which may carry its own `cache_control` breakpoint (Claude Code puts
        the prompt-caching marker on the last system block). Flattening the
        list to a joined string, as this code used to do, drops that
        `cache_control` entirely: litellm's Bedrock Converse transformation
        only emits a `cachePoint` when it sees content blocks with
        `cache_control` on them, never for a plain string. That silently
        broke prompt caching of the system prefix. #1390 covers the analogous
        case for tool_result blocks in `_convert_messages_for_litellm` above;
        this handles the top-level `system` field, which was out of scope
        there. Preserve block structure and cache_control so the breakpoint
        survives into the litellm call.
        """
        if isinstance(system, str):
            return {"role": "system", "content": system}
        if isinstance(system, list):
            blocks: list[dict[str, Any]] = []
            for s in system:
                if isinstance(s, dict):
                    block: dict[str, Any] = {"type": "text", "text": s.get("text", "")}
                    if "cache_control" in s:
                        block["cache_control"] = s["cache_control"]
                else:
                    block = {"type": "text", "text": str(s)}
                blocks.append(block)
            return {"role": "system", "content": blocks}
        # Shouldn't happen in practice (None is filtered out via "system" in
        # body), but stay defensive rather than raising.
        return {"role": "system", "content": str(system)}

    def _to_anthropic_response(
        self,
        litellm_response: Any,
        original_model: str,
    ) -> dict[str, Any]:
        """Convert LiteLLM/OpenAI response to Anthropic format."""
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"

        # A non-streaming upstream response can be HTTP 200 with an empty
        # ``choices`` list (e.g. Azure OpenAI content filtering, or any
        # OpenAI-compatible gateway on a usage-only / filtered turn). The
        # streaming sibling already `continue`s past this (`if not
        # chunk.choices`); indexing ``choices[0]`` here would instead raise
        # IndexError and 500 the request. Return a valid empty assistant turn.
        if not getattr(litellm_response, "choices", None):
            return {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": original_model,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": _anthropic_usage_from_litellm(getattr(litellm_response, "usage", None)),
            }

        # Extract content from OpenAI format
        choice = litellm_response.choices[0]
        message = choice.message

        # Build Anthropic content blocks. Signed thinking must LEAD the content
        # (Anthropic rejects a thinking block that does not come first) and
        # round-trip verbatim so the client can replay it on the next tool turn.
        # litellm surfaces upstream thinking on message.thinking_blocks with the
        # signature intact; unsigned reasoning is dropped, not emitted.
        content: list[dict[str, Any]] = list(_extract_thinking_content_blocks(message))
        if message.content:
            content.append({"type": "text", "text": message.content})

        # Handle tool calls if present
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tc in message.tool_calls:
                content.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.function.name,
                        "input": _parse_tool_arguments(tc.function.arguments),
                    }
                )

        # Map stop reason
        stop_reason_map = {
            "stop": "end_turn",
            "length": "max_tokens",
            "tool_calls": "tool_use",
            "content_filter": "end_turn",
        }
        stop_reason = stop_reason_map.get(choice.finish_reason, "end_turn")

        # Build usage
        usage = _anthropic_usage_from_litellm(litellm_response.usage)

        return {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "content": content,
            "model": original_model,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": usage,
        }

    async def send_message(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> BackendResponse:
        """Send message via LiteLLM."""
        original_model = body.get("model", "claude-3-5-sonnet-20241022")
        litellm_model = self.map_model_id(original_model)
        preserve_thinking = _is_anthropic_family_model(litellm_model)

        try:
            # Convert messages
            messages = self._convert_messages_for_litellm(
                body.get("messages", []), preserve_thinking=preserve_thinking
            )

            # Build kwargs for litellm
            kwargs: dict[str, Any] = {
                "model": litellm_model,
                "messages": messages,
            }

            # Optional parameters
            if "max_tokens" in body:
                kwargs["max_tokens"] = body["max_tokens"]
            if "temperature" in body:
                kwargs["temperature"] = body["temperature"]
            if "top_p" in body:
                kwargs["top_p"] = body["top_p"]
            if "stop_sequences" in body:
                kwargs["stop"] = body["stop_sequences"]
            # Forward the extended-thinking config to Anthropic-family targets.
            # Required for consistency with preserved history: Anthropic errors
            # if an assistant message carries thinking blocks while thinking is
            # disabled for the turn. Never sent cross-vendor.
            if preserve_thinking and "thinking" in body:
                kwargs["thinking"] = body["thinking"]

            # Tools (convert Anthropic format to OpenAI format)
            tool_kwargs, tool_error = _translated_tool_kwargs(
                body, cross_vendor=not preserve_thinking, bedrock=self.provider == "bedrock"
            )
            if tool_error:
                return BackendResponse(
                    body={
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": tool_error},
                    },
                    status_code=400,
                    error=tool_error,
                )
            kwargs.update(tool_kwargs)
            self._apply_openai_params(kwargs, body)
            # Standard provider param — forward it instead of silently dropping,
            # unless it is a tier only Anthropic knows (see _forwards_service_tier).
            if _forwards_service_tier(body, litellm_model):
                kwargs["service_tier"] = body["service_tier"]

            # System prompt (Anthropic puts it in body, OpenAI in messages)
            if "system" in body:
                kwargs["messages"].insert(0, self._system_field_to_message(body["system"]))

            # Provider-specific region config
            if self.region:
                if self.provider == "bedrock":
                    kwargs["aws_region_name"] = self.region
                elif self.provider in ("vertex_ai", "vertex_ai_beta"):
                    kwargs["vertex_location"] = self.region

            if self.provider == "bedrock" and self.profile_name:
                kwargs["aws_profile_name"] = self.profile_name

            # Forward API key from request headers if present.
            # Skip for Bedrock/Vertex: they use env-based auth (AWS SigV4 / Google ADC).
            # Forwarding x-api-key (e.g. sk-ant-dummy) would override their credentials.
            _env_auth_providers = ("bedrock", "vertex_ai", "vertex_ai_beta", "sagemaker")
            if self.provider not in _env_auth_providers:
                _caller_key = _caller_key_from_headers(headers)
                # Only forward it if it can actually authenticate the TARGET.
                if (
                    _caller_key
                    and not self._is_bearer_for_another_upstream(_caller_key)
                    and _caller_key_travels_to(litellm_model, _caller_key)
                ):
                    kwargs["api_key"] = _caller_key

            logger.debug(f"LiteLLM request: model={litellm_model}")

            # Make the call
            # Bounded, always: an upstream that never answers must not
            # block the caller forever. setdefault so an explicit value wins.
            kwargs.setdefault("timeout", _upstream_timeout())
            response = await acompletion(**kwargs)

            # Convert to Anthropic format
            anthropic_response = self._to_anthropic_response(response, original_model)

            return BackendResponse(
                body=anthropic_response,
                status_code=200,
                headers={"content-type": "application/json"},
            )

        except Exception as e:
            error_message = format_exception_message(e)
            logger.error(f"LiteLLM error: {error_message}")
            # Provider API errors keep their text; transport failures are
            # reduced to the public vocabulary (see proxy/public_errors).
            error_message = self._public_error_message(e, error_message)

            # Map to Anthropic error format
            error_type = "api_error"
            status_code = 500

            error_str = str(e).lower()
            upstream = _upstream_client_error(e, _ANTHROPIC_ERROR_TYPES)
            if upstream is not None:
                status_code, error_type = upstream
            elif "authentication" in error_str or "credentials" in error_str:
                error_type = "authentication_error"
                status_code = 401
            elif "rate" in error_str or "limit" in error_str:
                error_type = "rate_limit_error"
                status_code = 429
            elif "not found" in error_str:
                error_type = "not_found_error"
                status_code = 404

            return BackendResponse(
                body={
                    "type": "error",
                    "error": {"type": error_type, "message": error_message},
                },
                status_code=status_code,
                error=error_message,
            )

    async def stream_message(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> AsyncIterator[StreamEvent]:
        """Stream message via LiteLLM.

        Translates OpenAI streaming chunks into Anthropic SSE events.
        Handles both text content and tool_calls dynamically — block types
        are emitted based on what LiteLLM actually returns, not hardcoded.
        """
        original_model = body.get("model", "claude-3-5-sonnet-20241022")
        litellm_model = self.map_model_id(original_model)
        preserve_thinking = _is_anthropic_family_model(litellm_model)
        cache_use = _CacheUseRelay()

        try:
            messages = self._convert_messages_for_litellm(
                body.get("messages", []), preserve_thinking=preserve_thinking
            )

            kwargs: dict[str, Any] = {
                "model": litellm_model,
                "messages": messages,
                "stream": True,
            }

            if _forwards_service_tier(body, litellm_model):
                kwargs["service_tier"] = body["service_tier"]
            if "max_tokens" in body:
                kwargs["max_tokens"] = body["max_tokens"]
            if "temperature" in body:
                kwargs["temperature"] = body["temperature"]
            if "top_p" in body:
                kwargs["top_p"] = body["top_p"]
            if "stop_sequences" in body:
                kwargs["stop"] = body["stop_sequences"]
            # Forward extended-thinking config to Anthropic-family targets only
            # (see send_message for why). Never sent cross-vendor.
            if preserve_thinking and "thinking" in body:
                kwargs["thinking"] = body["thinking"]
            tool_kwargs, tool_error = _translated_tool_kwargs(
                body, cross_vendor=not preserve_thinking, bedrock=self.provider == "bedrock"
            )
            if tool_error:
                yield StreamEvent(
                    event_type="error",
                    data={
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": tool_error},
                    },
                )
                return
            kwargs.update(tool_kwargs)
            self._apply_openai_params(kwargs, body)
            if "system" in body:
                kwargs["messages"].insert(0, self._system_field_to_message(body["system"]))

            # Provider-specific region config
            if self.region:
                if self.provider == "bedrock":
                    kwargs["aws_region_name"] = self.region
                elif self.provider in ("vertex_ai", "vertex_ai_beta"):
                    kwargs["vertex_location"] = self.region

            if self.provider == "bedrock" and self.profile_name:
                kwargs["aws_profile_name"] = self.profile_name

            # Forward API key from request headers if present.
            # Skip for Bedrock/Vertex: they use env-based auth (AWS SigV4 / Google ADC).
            # Forwarding x-api-key (e.g. sk-ant-dummy) would override their credentials.
            _env_auth_providers = ("bedrock", "vertex_ai", "vertex_ai_beta", "sagemaker")
            if self.provider not in _env_auth_providers:
                _caller_key = _caller_key_from_headers(headers)
                # Only forward it if it can actually authenticate the TARGET.
                if (
                    _caller_key
                    and not self._is_bearer_for_another_upstream(_caller_key)
                    and _caller_key_travels_to(litellm_model, _caller_key)
                ):
                    kwargs["api_key"] = _caller_key

            msg_id = f"msg_{uuid.uuid4().hex[:24]}"

            # Emit message_start
            yield StreamEvent(
                event_type="message_start",
                data={
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": original_model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                },
            )

            # Request usage in the final streaming chunk so cache metrics
            # (cache_read_input_tokens / cache_creation_input_tokens) come back at
            # all. Without this, LiteLLM/Bedrock never emits a usage chunk over SSE
            # and the caller's cache stats always read 0, even when caching is
            # working server-side.
            kwargs["stream_options"] = {"include_usage": True}

            # Stream content — blocks emitted dynamically based on response
            # Bounded, always: an upstream that never answers must not
            # block the caller forever. setdefault so an explicit value wins.
            kwargs.setdefault("timeout", _upstream_timeout())
            response = await acompletion(**kwargs)
            cache_use.stream = response
            output_tokens = 0
            current_block_index = -1
            active_block_type: str | None = None  # only "text"; see _send_tools
            # Tool calls are buffered by upstream index and each is sent whole
            # (content_block_start, its arguments, content_block_stop) when the
            # stream ends. Upstream may interleave argument fragments across
            # indices, and text deltas may arrive between fragments of one call,
            # so no tool block can be closed before the stream is over. Text is
            # streamed live in its own block meanwhile; the tool blocks follow it.
            # Some streams (GPT-6 models through litellm's Responses bridge) send
            # the whole arguments on the opening chunk and then replay them as
            # deltas. While the deltas together are still a prefix of those
            # arguments (``replayed``) they are dropped; a delta that departs from
            # them is appended after them (only the part past them, for a
            # finished replay with more after it, such as trailing whitespace).
            pending_tools: dict[int, dict[str, Any]] = {}

            def _add_tool_fragment(call: dict[str, Any], fragment: str) -> None:
                replayed = call["replayed"]
                if replayed is None:
                    call["arguments"] += fragment
                    return
                held = call["arguments"]
                so_far = replayed + fragment
                if held.startswith(so_far):
                    call["replayed"] = so_far
                    return
                call["replayed"] = None
                call["arguments"] = held + (
                    so_far[len(held) :] if so_far.startswith(held) else so_far
                )

            def _send_tools() -> list[StreamEvent]:
                nonlocal current_block_index, active_block_type, output_tokens
                if not pending_tools:
                    return []
                events: list[StreamEvent] = []
                if active_block_type is not None:
                    events.append(
                        StreamEvent(
                            event_type="content_block_stop",
                            data={"type": "content_block_stop", "index": current_block_index},
                        )
                    )
                for tool_index in sorted(pending_tools):
                    call = pending_tools[tool_index]
                    current_block_index += 1
                    block_idx = current_block_index
                    events.append(
                        StreamEvent(
                            event_type="content_block_start",
                            data={
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": call["id"] or f"toolu_{uuid.uuid4().hex[:24]}",
                                    "name": call["name"],
                                    "input": {},
                                },
                            },
                        )
                    )
                    if call["arguments"]:
                        output_tokens += 1
                        events.append(
                            StreamEvent(
                                event_type="content_block_delta",
                                data={
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": call["arguments"],
                                    },
                                },
                            )
                        )
                    events.append(
                        StreamEvent(
                            event_type="content_block_stop",
                            data={"type": "content_block_stop", "index": block_idx},
                        )
                    )
                pending_tools.clear()
                active_block_type = None
                return events

            stop_reason = "end_turn"
            # Populated from the final usage chunk (stream_options.include_usage=True
            # above). The message_start emitted before this loop always carries
            # input_tokens=0 and no cache fields because LiteLLM/Bedrock only reports
            # usage on the trailing chunk. Carry the final cache stats on the terminal
            # message_delta instead of emitting a second protocol-invalid
            # message_start after content has already streamed.
            final_input_tokens = 0
            final_cache_read_tokens = 0
            final_cache_write_tokens = 0
            # The cache counters the provider reported, zeros included.
            final_cache_fields: dict[str, int] = {}
            # Real output-token count from the trailing usage chunk. The
            # ``output_tokens`` counter incremented per content_block_delta below
            # is only a delta *count* (one per SSE chunk), which undercounts the
            # true token total several-fold. Prefer the provider's
            # completion_tokens when the usage chunk carries it, exactly like the
            # non-streaming path (_anthropic_usage_from_litellm), and fall back to
            # the delta count only when no usage chunk arrives.
            final_output_tokens = 0

            # Extended thinking is BUFFERED, not streamed live. A thinking block
            # is only legal to replay if it leads the turn and carries a real
            # signature; litellm delivers the signature on a later chunk, so
            # emitting live would risk (a) an unsigned block if the stream ends
            # first, and (b) a block reopened after text/tool_use if a signature
            # arrives late. Instead we accumulate here and flush a single signed
            # block at the transition to the first non-thinking content (or at
            # end of stream), dropping it entirely if no signature ever arrived —
            # the same guard the non-streaming path applies.
            #
            # KNOWN LIMITATION (litellm-routed streaming): litellm normalises the
            # native Anthropic SSE into a flattened OpenAI shape — reasoning text
            # concatenated on `reasoning_content`, blocks accumulated on
            # `thinking_blocks` — which loses per-block boundaries. So this
            # reconstructs the common case (one signed thinking block) faithfully
            # but does NOT reconstruct `redacted_thinking` blocks, nor multiple
            # distinct thinking blocks with independent signatures, on the stream.
            # Anthropic validates signatures BY POSITION, so guessing an order
            # would risk a corrupt (400/poison) block — strictly worse than a
            # clean drop, which on this litellm path merely makes litellm disable
            # thinking for the next turn (it detects the missing blocks), not a
            # crash. Full streaming fidelity for those cases requires routing
            # Anthropic-family targets through litellm.anthropic_messages (the
            # native passthrough), which preserves the native SSE untouched.
            thinking_text = ""
            thinking_signature: str | None = None
            thinking_seen = False
            thinking_flushed = False
            content_started = False  # a text/tool_use block has opened

            def _flush_thinking() -> list[StreamEvent]:
                nonlocal current_block_index, active_block_type, output_tokens
                nonlocal thinking_flushed
                thinking_flushed = True
                if not thinking_signature or content_started:
                    # Drop when unsigned (Anthropic 400s it on replay) or when
                    # content already started (a thinking block MUST lead — a
                    # late one cannot be legally placed). Matches the
                    # non-streaming guard; a genuine Anthropic stream always
                    # sends thinking, signed, before any text/tool_use anyway.
                    return []
                events: list[StreamEvent] = []
                if active_block_type is not None:
                    events.append(
                        StreamEvent(
                            event_type="content_block_stop",
                            data={"type": "content_block_stop", "index": current_block_index},
                        )
                    )
                current_block_index += 1
                idx = current_block_index
                events.append(
                    StreamEvent(
                        event_type="content_block_start",
                        data={
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "thinking", "thinking": ""},
                        },
                    )
                )
                if thinking_text:
                    events.append(
                        StreamEvent(
                            event_type="content_block_delta",
                            data={
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": thinking_text},
                            },
                        )
                    )
                    output_tokens += 1
                events.append(
                    StreamEvent(
                        event_type="content_block_delta",
                        data={
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "signature_delta", "signature": thinking_signature},
                        },
                    )
                )
                events.append(
                    StreamEvent(
                        event_type="content_block_stop",
                        data={"type": "content_block_stop", "index": idx},
                    )
                )
                # Thinking block fully closed; the next content opens fresh.
                active_block_type = None
                return events

            answered = False
            async for chunk in response:
                if not answered:
                    answered = True
                    yield StreamEvent(
                        event_type=UPSTREAM_ANSWERED, data={"type": UPSTREAM_ANSWERED}
                    )
                if (relayed := cache_use.usage(chunk)) is not None:
                    yield _cache_use_event(relayed)
                if hasattr(chunk, "usage") and chunk.usage:
                    cu = chunk.usage
                    final_input_tokens = int(getattr(cu, "prompt_tokens", 0) or 0)
                    # Same cache mapping as the non-streaming path, so OpenAI-dialect
                    # providers that only set prompt_tokens_details are not dropped.
                    mapped_usage = _anthropic_usage_from_litellm(cu)
                    final_cache_read_tokens = mapped_usage.get("cache_read_input_tokens", 0)
                    final_cache_write_tokens = mapped_usage.get("cache_creation_input_tokens", 0)
                    # A positive count, or a 0 LiteLLM reported on the Usage.
                    final_cache_fields = {
                        k: mapped_usage[k]
                        for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
                        if k in mapped_usage
                        and (mapped_usage[k] or getattr(cu, k, None) is not None)
                    }
                    final_output_tokens = int(getattr(cu, "completion_tokens", 0) or 0)

                if not hasattr(chunk, "choices") or not chunk.choices:
                    continue

                choice = chunk.choices[0]
                delta = choice.delta

                # Check finish_reason to set stop_reason
                if choice.finish_reason == "tool_calls":
                    stop_reason = "tool_use"
                elif choice.finish_reason == "stop":
                    stop_reason = "end_turn"
                elif choice.finish_reason == "length":
                    stop_reason = "max_tokens"

                # Accumulate extended-thinking (buffered — see _flush_thinking).
                # Only for Anthropic-family targets, and only until flushed;
                # a late reasoning delta after content has started is ignored
                # rather than emitted as an illegal non-leading thinking block.
                if preserve_thinking and not thinking_flushed:
                    reasoning_piece, signature_piece = _reasoning_from_stream_delta(delta)
                    if reasoning_piece:
                        thinking_text += reasoning_piece
                        thinking_seen = True
                    if signature_piece:
                        thinking_signature = signature_piece
                        thinking_seen = True

                # First non-thinking content: flush the buffered thinking block
                # (signed) so it leads, before opening any text/tool_use block.
                has_content = bool(getattr(delta, "tool_calls", None)) or bool(
                    getattr(delta, "content", None)
                )
                if thinking_seen and not thinking_flushed and has_content:
                    for ev in _flush_thinking():
                        yield ev

                # Handle tool_calls in the delta (buffered; see _send_tools)
                if hasattr(delta, "tool_calls") and delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index if tc.index is not None else 0
                        function = tc.function
                        fragment = (function.arguments if function else None) or ""
                        call = pending_tools.get(idx)
                        if call is None:
                            content_started = True
                            pending_tools[idx] = {
                                "id": tc.id,
                                "name": (function.name if function else None) or "",
                                "arguments": fragment,
                                "replayed": "" if _is_complete_json(fragment) else None,
                            }
                            continue
                        call["id"] = call["id"] or tc.id
                        call["name"] = call["name"] or (function.name if function else None) or ""
                        if fragment:
                            _add_tool_fragment(call, fragment)

                # Handle text content in the delta
                elif hasattr(delta, "content") and delta.content:
                    if active_block_type != "text":
                        # Close previous block if open
                        if active_block_type is not None:
                            yield StreamEvent(
                                event_type="content_block_stop",
                                data={
                                    "type": "content_block_stop",
                                    "index": current_block_index,
                                },
                            )
                        # Open a new text block
                        current_block_index += 1
                        active_block_type = "text"
                        content_started = True
                        yield StreamEvent(
                            event_type="content_block_start",
                            data={
                                "type": "content_block_start",
                                "index": current_block_index,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )

                    yield StreamEvent(
                        event_type="content_block_delta",
                        data={
                            "type": "content_block_delta",
                            "index": current_block_index,
                            "delta": {"type": "text_delta", "text": delta.content},
                        },
                    )
                    output_tokens += 1

            # Thinking-only turn: no non-thinking content ever arrived to trigger
            # the mid-loop flush, so flush it now (still signature-guarded).
            if thinking_seen and not thinking_flushed:
                for ev in _flush_thinking():
                    yield ev

            for ev in _send_tools():
                yield ev

            # Close the last open block
            if active_block_type is not None:
                yield StreamEvent(
                    event_type="content_block_stop",
                    data={"type": "content_block_stop", "index": current_block_index},
                )

            delta_usage: dict[str, Any] = {"output_tokens": final_output_tokens or output_tokens}
            if final_input_tokens or final_cache_fields:
                # LiteLLM's prompt_tokens is the *total* prompt size, inclusive
                # of the cache-read and cache-write tokens (Bedrock reports raw
                # inputTokens and LiteLLM's AmazonConverseConfig._transform_usage
                # adds cacheReadInputTokens + cacheWriteInputTokens onto it).
                # Anthropic's input_tokens must exclude both, since the cache
                # fields below report them separately and clients treat the three
                # buckets as disjoint. Without the subtraction a cached streaming
                # turn double-counts the cached prefix in input_tokens at the full
                # input rate. Mirrors the non-streaming path in
                # _anthropic_usage_from_litellm (#1345 / #1848).
                delta_usage["input_tokens"] = max(
                    final_input_tokens - final_cache_read_tokens - final_cache_write_tokens, 0
                )
                # Every counter reported, a 0 too (a cold cache); an absent
                # one stays absent.
                delta_usage.update(final_cache_fields)

            # Emit message_delta with correct stop reason
            yield StreamEvent(
                event_type="message_delta",
                data={
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": delta_usage,
                },
            )

            # Emit message_stop
            yield StreamEvent(
                event_type="message_stop",
                data={"type": "message_stop"},
            )

        except asyncio.CancelledError as e:
            # Nothing can be yielded now, so the exception carries it.
            e.cache_usage = cache_use.usage()  # type: ignore[attr-defined]
            raise
        except Exception as e:
            if (relayed := cache_use.usage()) is not None:
                yield _cache_use_event(relayed)
            error_message = format_exception_message(e)
            logger.error(f"LiteLLM streaming error: {error_message}")
            yield StreamEvent(
                event_type="error",
                data={
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": self._public_error_message(e, error_message),
                    },
                },
            )

    async def close(self) -> None:  # noqa: B027
        """Clean up (no-op for LiteLLM)."""
        pass

    async def send_openai_message(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> BackendResponse:
        """Send OpenAI-format message via LiteLLM.

        Unlike send_message(), this takes OpenAI-format input and returns
        OpenAI-format output (no Anthropic conversion).

        Args:
            body: OpenAI chat completion request body
            headers: Request headers (ignored, auth from env vars)

        Returns:
            BackendResponse with OpenAI-format body
        """
        original_model = body.get("model", "gpt-4")
        litellm_model = self.map_model_id(original_model)

        try:
            # Build kwargs - messages already in OpenAI format
            kwargs: dict[str, Any] = {
                "model": litellm_model,
                "messages": body.get("messages", []),
            }

            # Pass through OpenAI parameters
            for param in _OPENAI_STANDARD_PARAMS:
                if param in body:
                    kwargs[param] = body[param]

            extra_body = _build_openai_extra_body(body)
            # Anthropic's native thinking config is a litellm kwarg where the
            # adapter supports it; left in `extra_body` it does not reach the
            # Anthropic Messages request as the top-level `thinking` field.
            if "thinking" in extra_body and _accepts_native_thinking(litellm_model):
                kwargs["thinking"] = extra_body.pop("thinking")
            if extra_body:
                kwargs["extra_body"] = extra_body

            if self._openai_prompt_caching and supports_prompt_caching(model=litellm_model):
                kwargs["messages"] = _place_system_cache_control(kwargs["messages"])

            # Provider-specific region config
            if self.region:
                if self.provider == "bedrock":
                    kwargs["aws_region_name"] = self.region
                elif self.provider in ("vertex_ai", "vertex_ai_beta"):
                    kwargs["vertex_location"] = self.region

            if self.provider == "bedrock" and self.profile_name:
                kwargs["aws_profile_name"] = self.profile_name

            # Forward API key from request headers if present.
            # Skip for Bedrock/Vertex: they use env-based auth (AWS SigV4 / Google ADC).
            # Forwarding x-api-key (e.g. sk-ant-dummy) would override their credentials.
            _env_auth_providers = ("bedrock", "vertex_ai", "vertex_ai_beta", "sagemaker")
            if self.provider not in _env_auth_providers:
                _caller_key = _caller_key_from_headers(headers)
                # Only forward it if it can actually authenticate the TARGET.
                if (
                    _caller_key
                    and not self._is_bearer_for_another_upstream(_caller_key)
                    and _caller_key_travels_to(litellm_model, _caller_key)
                ):
                    kwargs["api_key"] = _caller_key

            logger.debug(f"LiteLLM OpenAI request: model={litellm_model}")

            # Make the call
            # Bounded, always: an upstream that never answers must not
            # block the caller forever. setdefault so an explicit value wins.
            kwargs.setdefault("timeout", _upstream_timeout())
            response = await acompletion(**kwargs)

            # Build the usage block. LiteLLM normalizes prompt-cache stats from
            # multiple providers (Anthropic, Bedrock-Claude, OpenAI prompt-caching,
            # DeepSeek) onto its Usage object — top-level
            # cache_read_input_tokens / cache_creation_input_tokens for the
            # Anthropic-style dialect, and prompt_tokens_details.cached_tokens /
            # cache_creation_tokens for the OpenAI nested dialect. Surface both
            # so PrefixCacheTracker.update_from_response on the backend-routed
            # path observes a stable shape instead of branching on key presence.
            # None-guard the core counts (same defensive style as the cache
            # fields just below). A provider can leave any of these None on the
            # Usage object; emitting None here flows into the OpenAI-shape body,
            # and the backend-routed OpenAI handler reads them straight into
            # arithmetic and RequestOutcome (output_tokens=..., and
            # max(0, prompt_tokens - ...)), which raises TypeError on None.
            usage_block: dict[str, Any] = {
                "prompt_tokens": int(getattr(response.usage, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(response.usage, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(response.usage, "total_tokens", 0) or 0),
            }

            # Defensive getattr: LiteLLM only attaches these top-level attrs
            # when the underlying provider returned cache stats. Zero is the
            # cold-start / no-cache value.
            cache_read = int(getattr(response.usage, "cache_read_input_tokens", 0) or 0)
            cache_write = int(getattr(response.usage, "cache_creation_input_tokens", 0) or 0)

            # OpenAI nested dialect — fall back here if the top-level dialect is
            # absent (pure OpenAI prompt caching).
            ptd_obj = getattr(response.usage, "prompt_tokens_details", None)
            ptd_cached = 0
            ptd_cache_creation = 0
            if ptd_obj is not None:
                ptd_cached = int(getattr(ptd_obj, "cached_tokens", 0) or 0)
                ptd_cache_creation = int(getattr(ptd_obj, "cache_creation_tokens", 0) or 0)

            final_cache_read = cache_read or ptd_cached
            final_cache_write = cache_write or ptd_cache_creation

            if final_cache_read or final_cache_write:
                usage_block["cache_read_input_tokens"] = final_cache_read
                usage_block["cache_creation_input_tokens"] = final_cache_write
                # Mirror into the OpenAI nested shape so callers that only know
                # the OpenAI dialect can read it without branching.
                usage_block["prompt_tokens_details"] = {"cached_tokens": final_cache_read}
                logger.debug(
                    f"LiteLLM OpenAI cache stats: cache_read={final_cache_read} "
                    f"cache_write={final_cache_write} model={litellm_model}"
                )

            # Convert ModelResponse to dict (OpenAI format)
            response_dict = {
                "id": response.id,
                "object": "chat.completion",
                "created": response.created,
                "model": original_model,
                "choices": [
                    {
                        "index": c.index,
                        "message": {
                            "role": c.message.role,
                            "content": c.message.content,
                            # Carry reasoning through for the OpenAI-in ->
                            # Anthropic-out direction (e.g. Codex routed to a
                            # Claude model): the model's thinking would otherwise
                            # be dropped from the OpenAI-shape response. Keep
                            # both dialects — reasoning_content (text) and the
                            # signed thinking_blocks — so a caller can display or
                            # replay it.
                            **(
                                {"reasoning_content": c.message.reasoning_content}
                                if getattr(c.message, "reasoning_content", None)
                                else {}
                            ),
                            **(
                                {
                                    "thinking_blocks": [
                                        _thinking_block_to_dict(b)
                                        for b in c.message.thinking_blocks
                                    ]
                                }
                                if getattr(c.message, "thinking_blocks", None)
                                else {}
                            ),
                            **(
                                {
                                    "tool_calls": [
                                        {
                                            "id": tc.id,
                                            "type": "function",
                                            "function": {
                                                "name": tc.function.name,
                                                "arguments": tc.function.arguments,
                                            },
                                        }
                                        for tc in c.message.tool_calls
                                    ]
                                }
                                if c.message.tool_calls
                                else {}
                            ),
                        },
                        "finish_reason": c.finish_reason,
                    }
                    for c in response.choices
                ],
                "usage": usage_block,
            }

            return BackendResponse(
                body=response_dict,
                status_code=200,
                headers={"content-type": "application/json"},
            )

        except Exception as e:
            error_message = format_exception_message(e)
            logger.error(f"LiteLLM OpenAI error: {error_message}")
            error_message = self._public_error_message(e, error_message)

            # Map to OpenAI error format
            error_type = "api_error"
            status_code = 500

            error_str = str(e).lower()
            upstream = _upstream_client_error(e, _OPENAI_ERROR_TYPES)
            if upstream is not None:
                status_code, error_type = upstream
            elif "authentication" in error_str or "credentials" in error_str:
                error_type = "invalid_api_key"
                status_code = 401
            elif "rate" in error_str or "limit" in error_str:
                error_type = "rate_limit_exceeded"
                status_code = 429
            elif "not found" in error_str:
                error_type = "model_not_found"
                status_code = 404

            return BackendResponse(
                body={
                    "error": {
                        "message": error_message,
                        "type": error_type,
                        "code": error_type,
                    }
                },
                status_code=status_code,
                error=error_message,
            )

    async def stream_openai_message(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
    ) -> AsyncIterator[str | StreamEvent]:
        """Stream OpenAI-format chat completion via LiteLLM.

        Yields SSE-formatted strings ready to send to the client, and internal
        ``UPSTREAM_ANSWERED`` events for the proxy.
        """
        original_model = body.get("model", "gpt-4")
        litellm_model = self.map_model_id(original_model)
        cache_use = _CacheUseRelay()

        try:
            kwargs: dict[str, Any] = {
                "model": litellm_model,
                "messages": body.get("messages", []),
                "stream": True,
            }

            for param in _OPENAI_STANDARD_PARAMS:
                if param in body:
                    kwargs[param] = body[param]

            if "stream_options" in body:
                kwargs["stream_options"] = body["stream_options"]

            extra_body = _build_openai_extra_body(body)
            # Anthropic's native thinking config is a litellm kwarg where the
            # adapter supports it; left in `extra_body` it does not reach the
            # Anthropic Messages request as the top-level `thinking` field.
            if "thinking" in extra_body and _accepts_native_thinking(litellm_model):
                kwargs["thinking"] = extra_body.pop("thinking")
            if extra_body:
                kwargs["extra_body"] = extra_body

            if self._openai_prompt_caching and supports_prompt_caching(model=litellm_model):
                kwargs["messages"] = _place_system_cache_control(kwargs["messages"])

            # Provider-specific region config
            if self.region:
                if self.provider == "bedrock":
                    kwargs["aws_region_name"] = self.region
                elif self.provider in ("vertex_ai", "vertex_ai_beta"):
                    kwargs["vertex_location"] = self.region

            if self.provider == "bedrock" and self.profile_name:
                kwargs["aws_profile_name"] = self.profile_name

            # Forward API key from request headers if present.
            # Skip for Bedrock/Vertex: they use env-based auth (AWS SigV4 / Google ADC).
            # Forwarding x-api-key (e.g. sk-ant-dummy) would override their credentials.
            _env_auth_providers = ("bedrock", "vertex_ai", "vertex_ai_beta", "sagemaker")
            if self.provider not in _env_auth_providers:
                _caller_key = _caller_key_from_headers(headers)
                # Only forward it if it can actually authenticate the TARGET.
                if (
                    _caller_key
                    and not self._is_bearer_for_another_upstream(_caller_key)
                    and _caller_key_travels_to(litellm_model, _caller_key)
                ):
                    kwargs["api_key"] = _caller_key

            # Bounded, always: an upstream that never answers must not
            # block the caller forever. setdefault so an explicit value wins.
            kwargs.setdefault("timeout", _upstream_timeout())
            response = await acompletion(**kwargs)
            cache_use.stream = response

            async for chunk in response:
                if (relayed := cache_use.usage()) is not None:
                    yield _cache_use_event(relayed)
                chunk_dict = chunk.model_dump(exclude_none=True, exclude_unset=True)
                # Report the model the client requested, not the LiteLLM-mapped
                # provider slug (e.g. "openrouter/qwen3",
                # "bedrock/us.anthropic.claude-..."). send_openai_message already
                # rewrites the model to original_model on the non-streaming path;
                # without this the streaming and non-streaming responses disagree
                # and OpenAI clients that key cost/telemetry on the model field
                # see an unrecognized name for every streamed request.
                if "model" in chunk_dict:
                    chunk_dict["model"] = original_model
                yield f"data: {json.dumps(chunk_dict)}\n\n"

            yield "data: [DONE]\n\n"

        except asyncio.CancelledError as e:
            e.cache_usage = cache_use.usage()  # type: ignore[attr-defined]
            raise
        except Exception as e:
            if (relayed := cache_use.usage()) is not None:
                yield _cache_use_event(relayed)
            error_message = format_exception_message(e)
            logger.error(f"LiteLLM OpenAI streaming error: {error_message}")
            error_data = {
                "error": {
                    "message": self._public_error_message(e, error_message),
                    "type": "api_error",
                    "code": "backend_error",
                }
            }
            yield f"data: {json.dumps(error_data)}\n\n"
            yield "data: [DONE]\n\n"
