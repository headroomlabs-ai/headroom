"""Gateway turn contract — one model turn split across two HTTP calls.

An external gateway (Kong, LiteLLM, a custom sidecar) owns routing, so Headroom
never sees the provider response on the ``/v1/compress`` path. The turn
contract closes that gap in two halves:

* the **request half** (``POST /v1/compress`` with a top-level ``gateway``
  object) returns the complete provider body, a ``turn_id``, routing advice
  and the *obligations* the gateway must redeem for the transforms Headroom
  applied;
* the **response half** (``POST /v1/compress/response``) takes the provider's
  answer under that ``turn_id`` and either finishes the turn (``done``) or
  asks the gateway to call the provider again (``redrive``).

The rule behind it is the proxy's own "no shrink without reload", moved to the
API boundary: a transform whose reload step needs the response runs only when
the gateway said it can re-drive (``gateway.can_redrive``). A body without a
``gateway`` key is *legacy mode* and this module is never consulted — the
handler keeps today's stateless/session behaviour byte-for-byte.

The subtle part is :class:`SuspendedHookRunner`. Turn hooks (``turn_hooks``)
re-drive the model by ``await call_model(messages)`` inside one coroutine. On
the proxy path that await is an upstream HTTP call; here the "call" is the
gateway's next request, so the hook coroutine is parked as an ``asyncio.Task``
between the two HTTP requests and handed the provider's JSON when it arrives.
The hook never learns the difference, which is what keeps the extension
packages unchanged.

Everything here is in-process state with the same replica-affinity requirement
as the replay cache and prefix tracker: the gateway must pin a session to one
Headroom replica (``gateway.session_affinity``); when it cannot, re-driving
transforms are switched off for the turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import dataclasses
import functools
import itertools
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from headroom.cache.memory_budget import approx_bytes, budget_bytes
from headroom.cache.prefix_replay import prefix_replay_enabled
from headroom.cache.prefix_tracker import _requested_cache_ttl, _RequestedCacheTtl
from headroom.proxy.gateway_native import VIEW_MARKER as GATEWAY_NATIVE_VIEW_MARKER
from headroom.proxy.gateway_native import native_shape, view_shape
from headroom.proxy.gateway_replicas import FORWARDED_HEADER, owner_of
from headroom.proxy.gateway_responses import TOOLS_PLAN_KEY as GATEWAY_TOOLS_PLAN_KEY
from headroom.proxy.gateway_responses import VIEW_MARKER as GATEWAY_RESPONSES_VIEW_MARKER
from headroom.proxy.gateway_responses import (
    carries_view,
    has_tool_carriers,
    is_responses_body,
    restore_additional_tools,
    set_responses_tools,
    view_maps_back,
)
from headroom.proxy.gateway_shared_turns import (
    AMBIGUOUS,
    CLAIMED,
    GRACE_SECONDS,
    TAKEN,
    TOMBSTONE_SECONDS,
    UNAVAILABLE,
    answers_tombstone,
    claim_window_open,
    decode_outcome,
    encode_outcome,
    handler_labels,
)
from headroom.proxy.memory_tool_stream import drop_hidden_round_thinking
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.row_write import ROW_WRITE, RowWrite
from headroom.proxy.tool_schema_savings_policy import (
    billed_tools,
    hook_tool_counts,
    loading_history,
    tools_before_hook,
)
from headroom.proxy.turn_hooks import (
    TurnContext,
    accounting_call,
    count_system_tokens,
    merge_provider_headers,
    registered_turn_hooks,
    run_request_hooks,
    run_response_hooks,
)

if TYPE_CHECKING:
    from headroom.memory.tracker import ComponentStats

logger = logging.getLogger(__name__)

# Keys that steer Headroom itself and must never reach the provider.
BODY_CONTROL_KEYS: frozenset[str] = frozenset(
    {
        "config",
        "gateway",
        "token_budget",
        GATEWAY_RESPONSES_VIEW_MARKER,
        GATEWAY_TOOLS_PLAN_KEY,
        GATEWAY_NATIVE_VIEW_MARKER,
    }
)

OBLIGATION_REDRIVE = "redrive"
OBLIGATION_RELAY_USAGE = "relay_usage"

ANTHROPIC_BETA_HEADER = "anthropic-beta"
# Request headers the gateway may hand over; every other name is ignored.
GATEWAY_REQUEST_HEADERS: frozenset[str] = frozenset({ANTHROPIC_BETA_HEADER})

# Long agent turns (big outputs, slow providers, retries) outlive minutes; a
# gateway may ask for a turn-specific TTL up to the cap (gateway.turn_ttl_seconds).
DEFAULT_TURN_TTL_SECONDS = 900.0
MAX_TURN_TTL_SECONDS = 3600.0
TURN_SWEEP_ENV = "HEADROOM_GATEWAY_TURN_SWEEP_SECONDS"
DEFAULT_TURN_SWEEP_SECONDS = 30.0
DEFAULT_MAX_PENDING_TURNS = 10_000
GATEWAY_PENDING_MAX_MB_ENV = "HEADROOM_GATEWAY_PENDING_MAX_MB"
DEFAULT_GATEWAY_PENDING_MAX_MB = 256
DEFAULT_MAX_REDRIVES = 8
# An owner that could not confirm its claim on a shared turn (Redis answered
# neither the take nor the delete) tries again this long after.
CLAIM_RETRY_SECONDS = 30.0

# Strong references to fire-and-forget bookkeeping tasks (outcome recording
# for an expired turn, cancelling its parked coroutine). asyncio keeps only a
# weak reference to a task, so without this set a GC pass could drop the task
# before it ran.
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


# --------------------------------------------------------------------------- #
# Capabilities                                                                 #
# --------------------------------------------------------------------------- #


class GatewayRequestError(ValueError):
    """A malformed ``gateway`` block; the handler answers 400 with the message."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = str(message)


@dataclass(frozen=True)
class GatewayUpstream:
    """``gateway.upstream``: where the gateway will send this turn (optional).

    ``provider`` is lowercased (``"anthropic"``, ``"bedrock"``, ``"openai"`` …);
    ``base_url`` is the provider endpoint the gateway calls. Either may be
    absent. Today only tool-search deferral reads it: the first-party
    ``tool_search_tool_*`` shape is valid only on Anthropic's own API.
    """

    provider: str | None = None
    base_url: str | None = None


@dataclass(frozen=True)
class GatewayCapabilities:
    """What the gateway declared it can do for this turn.

    ``redrive_allowed`` is the one the transforms gate on: a gateway that
    cannot pin the session to this replica cannot be asked to come back with
    the provider response, so ``session_affinity=False`` disables re-driving
    even when ``can_redrive`` is set.
    """

    can_redrive: bool = False
    can_relay_response: bool = False
    session_affinity: bool = True
    plugin_version: str | None = None
    # The gateway's own idea of how long this turn's response half may take
    # (capped at MAX_TURN_TTL_SECONDS); None uses the registry TTL.
    turn_ttl_seconds: float | None = None
    # Client request headers the gateway forwarded (lowercase name -> value),
    # only the ones Headroom merges into the ``headers`` it hands back
    # (``anthropic-beta`` today). Never forwarded anywhere by Headroom.
    request_headers: dict[str, str] = field(default_factory=dict)
    # Opt-in: place a cache breakpoint on an Anthropic body whose client marked
    # no message. Off by default, because a cache write bills 1.25x input and a
    # client that chose not to cache must not pay it (#4678).
    place_breakpoint: bool = False
    # ``None`` when the gateway did not say; core then never defers tools.
    upstream: GatewayUpstream | None = None
    compact_response: bool = False

    @property
    def redrive_allowed(self) -> bool:
        return self.can_redrive and self.session_affinity

    @property
    def client_anthropic_beta(self) -> str | None:
        return self.request_headers.get(ANTHROPIC_BETA_HEADER)

    def echo(self) -> dict[str, bool]:
        """The capabilities Headroom honoured, echoed back to the gateway."""
        return {
            "can_redrive": self.can_redrive,
            "can_relay_response": self.can_relay_response,
            **({"compact_response": True} if self.compact_response else {}),
            "session_affinity": self.session_affinity,
        }


_BOOL_FIELDS: tuple[tuple[str, bool], ...] = (
    ("can_redrive", False),
    ("compact_response", False),
    ("can_relay_response", False),
    ("session_affinity", True),
    ("place_breakpoint", False),
)


def parse_gateway_block(body: dict[str, Any]) -> GatewayCapabilities | None:
    """``None`` in legacy mode (no ``gateway`` key); raises on a malformed block.

    Presence of the key is the mode switch, so ``{"gateway": {}}`` is gateway
    mode with every default. Unknown keys inside the block are ignored so a
    newer plugin can talk to an older Headroom.
    """
    if "gateway" not in body:
        return None
    raw = body["gateway"]
    if not isinstance(raw, dict):
        raise GatewayRequestError(f"gateway must be an object, got {type(raw).__name__}.")
    values: dict[str, Any] = {}
    for name, default in _BOOL_FIELDS:
        value = raw.get(name, default)
        if not isinstance(value, bool):
            raise GatewayRequestError(f"gateway.{name} must be a boolean, got {value!r}.")
        values[name] = value
    plugin_version = raw.get("plugin_version")
    values["plugin_version"] = str(plugin_version) if plugin_version is not None else None
    values["request_headers"] = _parse_request_headers(raw.get("request_headers"))
    ttl = raw.get("turn_ttl_seconds")
    if ttl is not None and (
        isinstance(ttl, bool)
        or not isinstance(ttl, (int, float))
        or not math.isfinite(ttl)
        or ttl <= 0
    ):
        raise GatewayRequestError(
            f"gateway.turn_ttl_seconds must be a positive finite number, got {ttl!r}."
        )
    values["turn_ttl_seconds"] = min(float(ttl), MAX_TURN_TTL_SECONDS) if ttl else None
    values["upstream"] = _parse_upstream(raw.get("upstream"))
    return GatewayCapabilities(**values)


def _parse_upstream(raw: Any) -> GatewayUpstream | None:
    """``gateway.upstream``: an object with optional string ``provider`` and
    ``base_url``; unknown keys are ignored, a wrong type is a 400."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise GatewayRequestError(f"gateway.upstream must be an object, got {type(raw).__name__}.")
    values: dict[str, str | None] = {}
    for name in ("provider", "base_url"):
        value = raw.get(name)
        if value is not None and not isinstance(value, str):
            raise GatewayRequestError(f"gateway.upstream.{name} must be a string, got {value!r}.")
        values[name] = (value.strip() or None) if isinstance(value, str) else None
    provider = values["provider"]
    return GatewayUpstream(
        provider=provider.lower() if provider else None, base_url=values["base_url"]
    )


def _parse_request_headers(raw: Any) -> dict[str, str]:
    """``gateway.request_headers``: an object of header name -> string value.

    Names are lowercased; only the ones in :data:`GATEWAY_REQUEST_HEADERS` are
    kept (a gateway may hand over the whole client header map). A non-object
    block or a non-string value is a 400, like the boolean flags.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise GatewayRequestError(
            f"gateway.request_headers must be an object, got {type(raw).__name__}."
        )
    out: dict[str, str] = {}
    for name, value in raw.items():
        key = str(name).strip().lower()
        if key not in GATEWAY_REQUEST_HEADERS:
            continue
        if value is None:
            continue
        if not isinstance(value, str):
            raise GatewayRequestError(
                f"gateway.request_headers[{key!r}] must be a string, got {value!r}."
            )
        out[key] = value
    return out


def provider_for_model(model_name: str) -> str:
    """The provider a model name implies, for routing advice and event pricing."""
    lowered = (model_name or "").lower()
    return "anthropic" if ("claude" in lowered or "anthropic" in lowered) else "openai"


_OPENAI_ONLY_ROLES = frozenset({"system", "developer", "tool", "function"})
_OPENAI_ONLY_BLOCKS = frozenset({"image_url", "input_audio", "input_text"})
_ANTHROPIC_ONLY_BLOCKS = frozenset(
    {"tool_use", "tool_result", "thinking", "redacted_thinking", "server_tool_use", "document"}
)


# Anthropic's own tools (server tools such as ``web_search_20250305`` and
# client tools such as ``bash_20250124``) carry a dated ``type`` and no
# ``input_schema``; OpenAI chat tools are ``function`` or ``custom``.
_ANTHROPIC_DATED_TOOL_TYPE = re.compile(r"_\d{8}$")


def _wire_provider_from_shape(body: dict[str, Any]) -> str | None:
    """The provider a body's shape proves, or None when only the model can tell."""
    # A view (Responses, Gemini, Converse) is chat-shaped: the pipeline and
    # hooks see OpenAI chat messages, whatever the provider body looks like.
    if carries_view(body) or is_responses_body(body) or view_shape(body) or native_shape(body):
        return "openai"
    if body.get("system") is not None:
        return "anthropic"
    tools = body.get("tools")
    for tool in tools if isinstance(tools, list) else ():
        if isinstance(tool, dict) and "input_schema" in tool:
            return "anthropic"
        tool_type = tool.get("type") if isinstance(tool, dict) else None
        if isinstance(tool_type, str) and _ANTHROPIC_DATED_TOOL_TYPE.search(tool_type):
            return "anthropic"
        if isinstance(tool, dict) and "function" in tool:
            return "openai"
    messages = body.get("messages")
    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, dict):
            continue
        if message.get("role") in _OPENAI_ONLY_ROLES or message.get("tool_calls"):
            return "openai"
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            block_type = block.get("type") if isinstance(block, dict) else None
            if not isinstance(block_type, str):
                continue
            if block_type in _ANTHROPIC_ONLY_BLOCKS or block_type.endswith("_tool_result"):
                return "anthropic"
            if block_type in _OPENAI_ONLY_BLOCKS:
                return "openai"
    return None


def provider_for_body(body: dict[str, Any], model_name: str) -> str:
    """The wire shape hooks and steering must treat a gateway body as.

    A gateway can send any client's shape to any model: Claude Code's Anthropic
    body to Gemini, an OpenAI chat body to Claude. The shape wins over the model
    name; ``route.provider`` stays advice about the model.
    """
    return _wire_provider_from_shape(body) or provider_for_model(model_name)


# --------------------------------------------------------------------------- #
# Usage normalization                                                          #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NormalizedUsage:
    """Provider usage reduced to the four counters Headroom acts on.

    ``None`` means the provider (or the gateway's relay) did not report the
    field — distinct from 0, which is an assertion. That distinction is what
    keeps an OpenAI relay with no cache fields from being read as "provider
    confirmed fully cold" and wiping the tracker's cached-prefix state.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read: int | None = None
    cache_write: int | None = None
    # Whether ``input_tokens`` already counts the cached prompt. Anthropic's
    # ``input_tokens`` is the uncached remainder (reads and writes are reported
    # beside it); OpenAI's ``prompt_tokens`` is the whole prompt with
    # ``cached_tokens`` as a subset of it. Billing the prompt correctly needs to
    # know which of the two arrived, so normalize_usage records it rather than
    # letting each consumer guess.
    input_includes_cache: bool = False

    @property
    def has_cache_signal(self) -> bool:
        return self.cache_read is not None or self.cache_write is not None

    @property
    def should_apply(self) -> bool:
        """Same rule as ``/v1/usage``: a positive count, or BOTH fields at 0.

        A relay whose only present cache field is 0 (an OpenAI-mapped gateway
        naturally sends ``cached_tokens: 0`` with no write field) carries no
        positive signal and must not reset the tracker.
        """
        read, write = self.cache_read or 0, self.cache_write or 0
        if read + write > 0:
            return True
        return self.cache_read is not None and self.cache_write is not None

    def _merged_includes_cache(self, other: NormalizedUsage) -> bool:
        """Accounting dialect across rounds. A usage block without cache fields
        carries no dialect (``normalize_usage`` defaults it to inclusive, which
        is wrong for a cacheless Anthropic round), so the round that reported
        cache fields decides; the latest such round wins."""
        if other.has_cache_signal or not self.has_cache_signal:
            return other.input_includes_cache
        return self.input_includes_cache

    def merged_with(self, other: NormalizedUsage) -> NormalizedUsage:
        """Sum the billed counters across re-drive rounds; cache fields come
        from the latest round that carried them (the last provider call is the
        one whose cache state describes the returned prefix)."""

        def _sum(a: int | None, b: int | None) -> int | None:
            if a is None and b is None:
                return None
            return (a or 0) + (b or 0)

        return NormalizedUsage(
            input_tokens=_sum(self.input_tokens, other.input_tokens),
            output_tokens=_sum(self.output_tokens, other.output_tokens),
            cache_read=other.cache_read if other.has_cache_signal else self.cache_read,
            cache_write=other.cache_write if other.has_cache_signal else self.cache_write,
            input_includes_cache=self._merged_includes_cache(other),
        )

    def summed_with(self, other: NormalizedUsage) -> NormalizedUsage:
        """Sum every counter across re-drive rounds: what the provider billed
        for the whole turn, cache reads and writes of every round included.
        ``merged_with`` keeps the latest cache state for freeze decisions;
        this is the bill."""

        def _sum(a: int | None, b: int | None) -> int | None:
            if a is None and b is None:
                return None
            return (a or 0) + (b or 0)

        return NormalizedUsage(
            input_tokens=_sum(self.input_tokens, other.input_tokens),
            output_tokens=_sum(self.output_tokens, other.output_tokens),
            cache_read=_sum(self.cache_read, other.cache_read),
            cache_write=_sum(self.cache_write, other.cache_write),
            input_includes_cache=self._merged_includes_cache(other),
        )

    def as_anthropic(self) -> dict[str, int]:
        """Anthropic ``usage`` keys, only for the counters that were reported."""
        out: dict[str, int] = {}
        if self.input_tokens is not None:
            out["input_tokens"] = self.input_tokens
        if self.output_tokens is not None:
            out["output_tokens"] = self.output_tokens
        if self.cache_read is not None:
            out["cache_read_input_tokens"] = self.cache_read
        if self.cache_write is not None:
            out["cache_creation_input_tokens"] = self.cache_write
        return out


def _usage_int(usage: dict[str, Any], name: str) -> int | None:
    if name not in usage:
        return None
    value = usage[name]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise GatewayRequestError(f"usage.{name} must be an integer, got {value!r}.")
    if value < 0:
        raise GatewayRequestError(f"usage.{name} must be non-negative, got {value}.")
    return int(value)


def _first_usage_int(usage: dict[str, Any], *names: str) -> int | None:
    for name in names:
        value = _usage_int(usage, name)
        if value is not None:
            return value
    return None


def normalize_usage(usage: dict[str, Any]) -> NormalizedUsage:
    """Accept Anthropic, OpenAI chat, OpenAI Responses, Gemini ``usageMetadata``,
    Bedrock Converse and Kong ``ai.proxy`` usage shapes; raise
    ``GatewayRequestError`` (a ``ValueError``) on booleans or negative counts.

    Descends once into a nested ``usage`` (or Gemini ``usageMetadata``) key so
    a gateway can relay the whole provider response body, or Kong's log
    ``ai.proxy`` block, unchanged.
    """
    if not isinstance(usage, dict):
        raise GatewayRequestError("usage must be an object.")
    for nested_key in ("usage", "usageMetadata"):
        nested = usage.get(nested_key)
        if isinstance(nested, dict):
            usage = nested
            break

    input_tokens = _first_usage_int(usage, "input_tokens", "prompt_tokens", "promptTokenCount")
    if input_tokens is None:
        input_tokens = _usage_int(usage, "inputTokens")
    # Anthropic alone reports the prompt split in two: ``input_tokens`` is the
    # uncached remainder and the cached part sits in its own two counters.
    # Everywhere else the reported prompt total already contains the cached
    # prefix — including OpenAI's Responses API, which names its field
    # ``input_tokens`` too, so the key name cannot be the discriminator. Keying
    # off Anthropic's cache fields can misread only a relay that mixes the two
    # vocabularies, and then it errs towards not inflating the prompt.
    # Responses' ``input_tokens_details`` marks an inclusive total even when a
    # relay also flattened a top-level read beside it.
    # Bedrock Converse splits it the same way (``inputTokens`` beside
    # ``cacheReadInputTokens``/``cacheWriteInputTokens``); Gemini's
    # ``promptTokenCount`` includes ``cachedContentTokenCount``.
    input_includes_cache = "input_tokens_details" in usage or not any(
        key in usage
        for key in (
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "cacheReadInputTokens",
            "cacheWriteInputTokens",
        )
    )
    output_tokens = _first_usage_int(
        usage, "output_tokens", "completion_tokens", "candidatesTokenCount", "outputTokens"
    )

    cache_read = _first_usage_int(
        usage, "cache_read_input_tokens", "cacheReadInputTokens", "cachedContentTokenCount"
    )
    cache_write = _first_usage_int(usage, "cache_creation_input_tokens", "cacheWriteInputTokens")
    if cache_write is None:
        # Responses reports billed writes as input_tokens_details.cache_write_tokens;
        # chat reports none. Read whether or not a top-level read was relayed.
        details = usage.get("input_tokens_details")
        if isinstance(details, dict):
            cache_write = _usage_int(details, "cache_write_tokens")
    if cache_read is None:
        # OpenAI nests reads under prompt_tokens_details (chat),
        # input_tokens_details (Responses) or — in Kong's flattened log shape —
        # puts them at the top level.
        for details_key in ("prompt_tokens_details", "input_tokens_details"):
            details = usage.get(details_key)
            if isinstance(details, dict):
                cache_read = _usage_int(details, "cached_tokens")
                if cache_read is not None:
                    break
        if cache_read is None:
            cache_read = _usage_int(usage, "cached_tokens")

    return NormalizedUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read=cache_read,
        cache_write=cache_write,
        input_includes_cache=input_includes_cache,
    )


# --------------------------------------------------------------------------- #
# Suspended hook runner                                                        #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Step:
    """One driver step: the hook wants the provider called again, or is done.

    ``response`` on a ``done`` step is the replacement the hook produced, or
    ``None`` when the gateway should forward the provider response it already
    holds (the latest one it posted).
    """

    kind: str  # "redrive" | "done"
    messages: list[dict[str, Any]] | None = None
    tools: Any = None
    response: dict[str, Any] | None = None

    @property
    def is_redrive(self) -> bool:
        return self.kind == "redrive"


class SuspendedHookRunner:
    """Run ``run_response_hooks`` as a task that parks at every ``call_model``.

    The hook coroutine and the HTTP handlers share one event loop (uvicorn's),
    so the handshake is two futures: ``_suspend`` resolves when the hook asks
    for a re-drive, ``_resume`` resolves when the gateway brings the answer.
    The driver waits on ``{task, _suspend}`` and reports whichever finished.

    Nothing here leaks: ``cancel()`` cancels the task AND awaits it, and the
    signal futures are plain futures rather than helper tasks, so a cancelled
    turn leaves ``asyncio.all_tasks()`` exactly as it found it.
    """

    def __init__(
        self,
        ctx: TurnContext,
        *,
        run: Callable[..., Any] | None = None,
    ) -> None:
        self._ctx = ctx
        self._run = run or run_response_hooks
        self._task: asyncio.Task[Any] | None = None
        self._suspend: asyncio.Future[None] | None = None
        self._resume: asyncio.Future[dict[str, Any]] | None = None
        # The provider response the gateway holds right now; a hook that hands
        # this exact object back has replaced nothing.
        self._latest: dict[str, Any] | None = None
        self.pending_request: list[dict[str, Any]] | None = None
        self.state = "idle"  # idle | running | awaiting_redrive | done
        self.rounds = 0
        self.last_step: Step | None = None

    async def _call_model(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        self.pending_request = messages
        self._resume = loop.create_future()
        self.state = "awaiting_redrive"
        if self._suspend is not None and not self._suspend.done():
            self._suspend.set_result(None)
        return await self._resume

    async def start(self, response: dict[str, Any]) -> Step:
        if self._task is not None:
            raise RuntimeError("SuspendedHookRunner.start() called twice")
        self._latest = response
        self.state = "running"
        self._task = asyncio.create_task(self._run(self._ctx, response, self._call_model))
        return await self._drive()

    async def resume(self, provider_response: dict[str, Any]) -> Step:
        if self.state != "awaiting_redrive" or self._resume is None:
            raise RuntimeError(f"SuspendedHookRunner.resume() in state {self.state!r}")
        self._latest = provider_response
        self.rounds += 1
        self.state = "running"
        fut, self._resume = self._resume, None
        fut.set_result(provider_response)
        return await self._drive()

    async def _drive(self) -> Step:
        assert self._task is not None
        loop = asyncio.get_running_loop()
        self._suspend = loop.create_future()
        try:
            await asyncio.wait({self._task, self._suspend}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # The driver — the response-half handler — was cancelled (client
            # disconnect, shutdown). Left alone the hook task keeps running:
            # a gateway retry would then find it "awaiting_redrive" and feed
            # it the round-0 response as the answer to a re-drive it never
            # sent, or answer "done" and leave it parked forever. Cancel it
            # with the driver; the retry gets a plain "done" (hooks are
            # best-effort by contract).
            await self.cancel()
            raise
        if not self._task.done():
            # Parked inside call_model: the gateway must call the provider.
            self.last_step = Step("redrive", messages=self.pending_request, tools=self._ctx.tools)
            return self.last_step
        self._suspend = None
        self.state = "done"
        final: Any = None
        if not self._task.cancelled():
            try:
                final = self._task.result()
            except Exception:
                # run_response_hooks already swallows hook exceptions; this
                # catches a broken runner, which must not fail the turn.
                logger.exception("gateway turn: response hook runner failed")
        replaced = final if isinstance(final, dict) and final is not self._latest else None
        self.last_step = Step("done", response=replaced)
        return self.last_step

    async def cancel(self) -> None:
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if self._resume is not None and not self._resume.done():
            self._resume.cancel()
        self._resume = None
        self._suspend = None
        if self.state != "done":
            # A retry must not be handed the last re-drive again.
            self.last_step = Step("done")
        self.state = "done"


# --------------------------------------------------------------------------- #
# Pending turns                                                                #
# --------------------------------------------------------------------------- #


@dataclass
class PendingTurn:
    """Everything the response half needs from the request half."""

    turn_id: str
    session_key: str | None
    session_id: str | None
    provider: str
    model: str
    body: dict[str, Any]
    ctx: TurnContext | None
    obligations: list[str]
    outcome_draft: RequestOutcome | None
    created_at: float
    deadline: float
    ttl_seconds: float = DEFAULT_TURN_TTL_SECONDS
    rounds: int = 0
    max_rounds: int = DEFAULT_MAX_REDRIVES
    runner: SuspendedHookRunner | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    client: str | None = None
    # Usage accumulated across every response-half call for the turn: input
    # and output summed, cache fields from the latest round (freeze state).
    usage: NormalizedUsage | None = None
    # Every counter summed across rounds: the turn's bill.
    billed: NormalizedUsage | None = None
    # Each billed provider call's usage, in order. Booked one call at a time, so a
    # long-context tier follows each call's own prompt, never their sum.
    call_usages: list[NormalizedUsage] = field(default_factory=list)
    # A second response-half call while one is being driven would race the
    # parked coroutine; the handler answers 409 instead. Stays set until every
    # booking is written, also when the handler is cancelled meanwhile.
    in_flight: bool = False
    # Dropped from the registry while in flight (see :func:`on_turn_expired`).
    evicted: bool = False
    # The bookings were handed to :func:`book_turn`: a retry adds no usage.
    booked: bool = False
    # The request half's context. The draft is recorded later, from another
    # request (the response half, or whichever one sweeps the expiry), so it
    # is recorded in this copy: its labels and conversation are the turn's own.
    context: contextvars.Context | None = None
    # config.mode="ccr" with markers inserted and re-drive allowed: the
    # response half answers headroom_retrieve calls itself (see arm_ccr_redrive).
    ccr_armed: bool = False
    # The wire shape this turn arrived in, when it is not the one `provider`
    # implies: "openai_responses" for a Codex body. Deliberately separate from
    # `provider`, the chat-level wire shape (see `provider_for_body`), which
    # wants "openai" for a Responses turn while the tool-call shape and the
    # re-drive body want "openai_responses".
    wire_shape: str | None = None
    # A copy is in the shared store (usage-only turn, see gateway_shared_turns):
    # booking it means taking that copy first.
    shared: bool = False
    # The shared write's reply was lost, so a copy may be in the shared store:
    # booking it asks Redis first, but books when Redis cannot answer.
    maybe_shared: bool = False
    # This replica claimed the shared record and must settle the claim once
    # the turn is booked (see ``SharedTurns.settle``).
    claimed: bool = False
    # The client's original /v1/compress body, held only for this turn:
    # headroom_retrieve is answered from it before the CCR store.
    history: Any = None
    # Approximate bytes of ``body``, set by the registry for its byte budget.
    size_bytes: int = 0
    # The exact steering block output shaping placed on this OpenAI chat or
    # Responses body; a re-drive puts back exactly this. None: shaping placed none.
    steering_block: str | None = None
    # The tracker's key and the cache TTL the request half fetched, so the
    # response half (another request, another context) records this turn's TTL.
    # Never the tracker: this turn can outlive its eviction.
    requested_cache_ttl: _RequestedCacheTtl | None = None
    # Responses turns: how many messages the hooks' view of the pre-shaping
    # body had, so a re-drive can tell the view from what a hook appended.
    view_len: int | None = None
    # ``gateway.place_breakpoint`` marked this Anthropic body's transcript; a
    # re-drive marks its own the same way, or it pays the cached prefix again.
    breakpoint_placed: bool = False
    # Usage of a relay that stopped before booking (usage, billed, calls):
    # booked on expiry, for a shared turn only if this replica then wins the
    # claim; a later relay here replaces it.
    interrupted: tuple[Any, Any, list[Any]] | None = None

    @property
    def tool_call_provider(self) -> str:
        """The shape the CCR helpers read and write tool calls in."""
        return self.wire_shape or self.provider

    @property
    def responses_shape(self) -> bool:
        return self.wire_shape == "openai_responses"

    @property
    def hooks_armed(self) -> bool:
        """The response half has something to run: turn hooks and/or CCR."""
        return OBLIGATION_REDRIVE in self.obligations and self.ctx is not None


class PendingTurnRegistry:
    """In-process, thread-safe registry of turns awaiting their response half.

    Lazy sweep on every ``register``/``get`` (the same pattern as the
    compression-cache registry) so no background task is needed. Expired or
    capacity-evicted turns are handed to ``on_expire`` — the proxy wires it to
    record the deferred outcome draft and cancel a parked coroutine. Never
    raises out of the callback.
    """

    def __init__(
        self,
        *,
        ttl_seconds: float | None = None,
        max_entries: int | None = None,
        max_bytes: int | None = None,
        on_expire: Callable[[PendingTurn], None] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else _env_float("HEADROOM_GATEWAY_TURN_TTL_SECONDS", DEFAULT_TURN_TTL_SECONDS)
        )
        self.max_entries = (
            max_entries
            if max_entries is not None
            else _env_int("HEADROOM_GATEWAY_MAX_PENDING_TURNS", DEFAULT_MAX_PENDING_TURNS)
        )
        # Approximate bytes of the pending bodies; 0 = no byte limit.
        self.max_bytes = (
            max_bytes
            if max_bytes is not None
            else budget_bytes(GATEWAY_PENDING_MAX_MB_ENV, DEFAULT_GATEWAY_PENDING_MAX_MB)
        )
        self._bytes = 0
        # Bytes of turns awaiting a claim: charged beside the live turns.
        self._awaiting_bytes = 0
        self._on_expire = on_expire
        self._clock = clock
        self._turns: OrderedDict[str, PendingTurn] = OrderedDict()
        self._lock = threading.Lock()
        self._expired = 0
        self._evicted = 0
        # Outcome drafts whose expiry ran with no event loop to record them
        # on; flushed by the next expiry that does (see on_turn_expired).
        self.orphaned_outcomes: list[RequestOutcome] = []
        # turn_id -> the task booking that turn's expiry: a late relay waits
        # for it, so its settlement never runs before the estimate it settles.
        self.expiry_bookings: dict[str, asyncio.Task[Any]] = {}
        # Turns booked on expiry, when no shared store holds their tombstone:
        # turn_id -> (expires_at, tombstone). Bounded like the turns.
        self._tombstones: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
        # Shared turns whose owner could not yet confirm its claim (see
        # retry_claim): outside the live-turn cap, so an eviction for room
        # never discards a booking, and bounded like it.
        self._awaiting_claim: OrderedDict[str, PendingTurn] = OrderedDict()

    def bury(self, turn_id: str, tombstone: dict[str, Any], ttl_seconds: float) -> None:
        with self._lock:
            self._tombstones[turn_id] = (self._clock() + ttl_seconds, tombstone)
            while len(self._tombstones) > self.max_entries:
                self._tombstones.popitem(last=False)

    def dig_up(self, turn_id: str, round_no: int | None) -> tuple[dict[str, Any] | None, bool]:
        """``(tombstone, consumed)``: see :func:`dig_up_turn`."""
        with self._lock:
            expires_at, tombstone = self._tombstones.get(turn_id, (0.0, None))
            if tombstone is None or expires_at <= self._clock():
                self._tombstones.pop(turn_id, None)
                return None, False
            if not answers_tombstone(tombstone, round_no):
                return tombstone, False
            del self._tombstones[turn_id]
        return tombstone, True

    def retry_claim(self, turn: PendingTurn, seconds: float) -> None:
        """Keep ``turn`` for another expiry in ``seconds``: its owner could not
        yet confirm that it, and not another replica, books it. Kept apart from
        the live turns, at most ``max_entries`` of them; past that the oldest is
        dropped with a WARNING (a missing row is safer than a double booking).

        Only a usage-only turn is shared, so only one gets here, and booking it
        needs its claim and usage, not the request: the retry keeps a copy
        without the body, history or hook context, so retries never hold
        request content beyond the byte budget."""
        record = dataclasses.replace(
            turn, body={}, ctx=None, history=None, runner=None, steering_block=None
        )
        record.size_bytes = _held_bytes(record)
        with self._lock:
            record.deadline = self._clock() + seconds
            previous = self._awaiting_claim.pop(turn.turn_id, None)
            if previous is not None:
                self._awaiting_bytes -= previous.size_bytes
            self._awaiting_bytes += record.size_bytes
            self._awaiting_claim[turn.turn_id] = record
            overflow = []
            while len(self._awaiting_claim) > self.max_entries:
                _, dropped = self._awaiting_claim.popitem(last=False)
                self._awaiting_bytes -= dropped.size_bytes
                overflow.append(dropped.turn_id)
        for turn_id in overflow:
            logger.warning(
                "gateway turn %s: too many turns awaiting a claim Redis could not "
                "confirm; not booking it, as another replica may have",
                turn_id,
            )

    def register(self, turn: PendingTurn) -> None:
        now = self._clock()
        turn.size_bytes = _held_bytes(turn)
        with self._lock:
            dropped = self._sweep_locked(now)
            if 0 < self.max_bytes < turn.size_bytes:
                # Keep one idle body larger than the budget: the newest.
                for old in [
                    t
                    for t in self._turns.values()
                    if t.size_bytes > self.max_bytes
                    and not t.in_flight
                    and t.turn_id != turn.turn_id
                ]:
                    del self._turns[old.turn_id]
                    self._bytes -= old.size_bytes
                    self._evicted += 1
                    dropped.append(old)
            # Bytes held by turns being driven right now cannot be reclaimed.
            # When the new body does not fit beside them, the waiting turns
            # alone are held to the budget, so evicting never chases room the
            # in-flight turns keep, and waiting bytes stay bounded.
            in_flight_bytes = sum(
                t.size_bytes
                for t in self._turns.values()
                if t.in_flight and t.turn_id != turn.turn_id
            )
            # Turns awaiting a claim hold their bodies too and cannot be
            # evicted for room either: count them like the in-flight ones.
            fits_beside_in_flight = (
                in_flight_bytes + self._awaiting_bytes + turn.size_bytes <= self.max_bytes
            )
            # A body larger than the whole budget does not empty the registry.
            limit_bytes = 0 < turn.size_bytes <= self.max_bytes
            while self._turns:
                over_count = len(self._turns) >= self.max_entries
                counted = (
                    self._bytes + self._awaiting_bytes
                    if fits_beside_in_flight
                    else self._bytes - in_flight_bytes
                )
                over_bytes = limit_bytes and counted + turn.size_bytes > self.max_bytes
                if not over_count and not over_bytes:
                    break
                # Oldest first, but not one being driven right now: evicting
                # it cancels the hook mid-step and its replacement response is
                # lost (the sweep skips in-flight turns for the same reason).
                # Only when every turn is in flight does the count bound win;
                # the byte budget never cancels an in-flight turn.
                oldest = None
                if over_bytes:
                    # A body larger than the whole budget goes first, so it
                    # never pushes out turns registered after it.
                    oldest = next(
                        (
                            t
                            for t in self._turns.values()
                            if not t.in_flight and t.size_bytes > self.max_bytes
                        ),
                        None,
                    )
                if oldest is None:
                    oldest = next((t for t in self._turns.values() if not t.in_flight), None)
                if oldest is None:
                    if not over_count:
                        break
                    _, oldest = self._turns.popitem(last=False)
                    if oldest.turn_id != turn.turn_id:
                        in_flight_bytes -= oldest.size_bytes
                else:
                    del self._turns[oldest.turn_id]
                self._bytes -= oldest.size_bytes
                self._evicted += 1
                dropped.append(oldest)
            previous = self._turns.pop(turn.turn_id, None)
            if previous is not None:
                self._bytes -= previous.size_bytes
            self._turns[turn.turn_id] = turn
            self._bytes += turn.size_bytes
            if dropped:
                logger.debug(
                    "gateway turns: dropped %d pending turns (%d pending, ~%d bytes)",
                    len(dropped),
                    len(self._turns),
                    self._bytes,
                )
        self._notify(dropped)

    def recharge(self, turn: PendingTurn, size_bytes: int) -> None:
        """Charge ``turn`` ``size_bytes`` from now on (a re-drive grew what it holds).

        The next registration evicts against the new total; nothing in flight
        is cancelled for it.
        """
        with self._lock:
            if self._turns.get(turn.turn_id) is turn:
                self._bytes += size_bytes - turn.size_bytes
            turn.size_bytes = size_bytes

    def get(self, turn_id: str) -> PendingTurn | None:
        now = self._clock()
        with self._lock:
            dropped = self._sweep_locked(now)
            turn = self._turns.get(turn_id) or self._awaiting_claim.get(turn_id)
        self._notify(dropped)
        if turn is None and any(t.turn_id == turn_id for t in dropped):
            # Its expiry may have kept it to retry a claim (retry_claim).
            with self._lock:
                turn = self._awaiting_claim.get(turn_id)
        return turn

    def pop(self, turn_id: str) -> PendingTurn | None:
        with self._lock:
            turn = self._turns.pop(turn_id, None)
            if turn is not None:
                self._bytes -= turn.size_bytes
            awaiting = self._awaiting_claim.pop(turn_id, None)
            if awaiting is not None:
                self._awaiting_bytes -= awaiting.size_bytes
            return awaiting or turn

    def sweep(self, now: float | None = None) -> list[PendingTurn]:
        with self._lock:
            dropped = self._sweep_locked(self._clock() if now is None else now)
        self._notify(dropped)
        return dropped

    def _sweep_locked(self, now: float) -> list[PendingTurn]:
        expired = [t for t in self._turns.values() if t.deadline <= now and not t.in_flight]
        for turn in expired:
            self._turns.pop(turn.turn_id, None)
            self._bytes -= turn.size_bytes
        self._expired += len(expired)
        due = [t for t in self._awaiting_claim.values() if t.deadline <= now and not t.in_flight]
        for turn in due:
            del self._awaiting_claim[turn.turn_id]
            self._awaiting_bytes -= turn.size_bytes
        return expired + due

    def _notify(self, dropped: list[PendingTurn]) -> None:
        if not dropped or self._on_expire is None:
            return
        for turn in dropped:
            try:
                self._on_expire(turn)
            except Exception:  # bookkeeping must never break a request
                logger.exception("gateway turn %s: on_expire callback failed", turn.turn_id)

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "pending": len(self._turns),
                "awaiting_claim": len(self._awaiting_claim),
                "expired": self._expired,
                "evicted": self._evicted,
                "ttl_seconds": self.ttl_seconds,
                "max_entries": self.max_entries,
                "bytes": self._bytes + self._awaiting_bytes,
                "max_bytes": self.max_bytes,
            }

    def memory_stats(self) -> ComponentStats:
        """Entry count and approximate bytes for ``/debug/memory``."""
        from headroom.memory.tracker import ComponentStats

        with self._lock:
            return ComponentStats(
                name="gateway_pending_turns",
                entry_count=len(self._turns),
                size_bytes=self._bytes + self._awaiting_bytes,
                budget_bytes=self.max_bytes or None,
                evictions=self._evicted,
            )


def _held_bytes(turn: PendingTurn) -> int:
    """Approximate bytes a parked turn holds: its body plus what it keeps beside it.

    The retrieval history (the client's original body) and the continuation
    share objects with the body (an unchanged system prompt, the transcript
    under ``messages`` or a Responses ``input``), so anything already
    reachable from the body is not charged again; only new objects (original
    tool outputs, retrieved originals, tool results) are.
    """
    held = approx_bytes(turn.body)
    pending = turn.runner.pending_request if turn.runner is not None else None
    extras = [item for item in (turn.history, pending) if item]
    if not extras:
        return held
    charged: set[int] = set()
    stack: list[Any] = [turn.body]
    while stack:
        item = stack.pop()
        if id(item) in charged:
            continue
        charged.add(id(item))
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    stack = extras
    while stack:
        item = stack.pop()
        if id(item) in charged:
            continue
        charged.add(id(item))
        if isinstance(item, (str, bytes, bytearray)):
            held += len(item)
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return held


def _request_labels(turn: PendingTurn | None = None) -> dict[str, Any]:
    """The attribution of ``turn``'s request half (default: the current request),
    for a record booked where that request's context is gone: another replica,
    or a relay that arrives after the turn expired."""
    from headroom.proxy.attribution import get_current_attribution, get_current_conversation
    from headroom.proxy.project_context import get_current_project

    def read() -> dict[str, Any]:
        return {
            "labels": dict(get_current_attribution()),
            "project": get_current_project(),
            "conversation": get_current_conversation(),
        }

    if turn is None:
        return read()
    return turn.context.copy().run(read) if turn.context is not None else {}


def _bind_labels(record: dict[str, Any]) -> None:
    """Replace the context's attribution with what :func:`_request_labels` kept
    in ``record``; none for a record without any. Call it in a task or context
    of the booking's own."""
    from headroom.proxy.attribution import (
        normalize_attribution,
        set_current_attribution,
        set_current_conversation,
    )
    from headroom.proxy.project_context import set_current_project

    set_current_attribution(normalize_attribution(record.get("labels")))
    set_current_project(record.get("project"))
    set_current_conversation(record.get("conversation"))


def _forget_booking(bookings: dict[str, Any], turn_id: str, _task: Any) -> None:
    bookings.pop(turn_id, None)


def _spawn(coro: Any, context: contextvars.Context | None = None) -> asyncio.Task[Any] | None:
    """Schedule bookkeeping on the running loop; ``None`` when there is none."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        coro.close()
        return None
    task = loop.create_task(coro, context=context)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


async def _shielded(coro: Any, context: contextvars.Context | None = None) -> Any:
    """Await ``coro`` as a task that a cancel of the caller leaves running
    (and that :data:`_BACKGROUND_TASKS` keeps alive until it ends)."""
    task = asyncio.get_running_loop().create_task(coro, context=context)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return await asyncio.shield(task)


async def drain_bookings(timeout: float) -> None:
    """At shutdown, before the shared store closes: let the bookings still
    running on this loop finish. One still waiting after ``timeout`` seconds is
    cancelled: it leaves the rows it had not written to another replica."""
    loop = asyncio.get_running_loop()
    tasks = {t for t in _BACKGROUND_TASKS if t.get_loop() is loop}
    if not tasks:
        return
    _, unfinished = await asyncio.wait(tasks, timeout=timeout)
    if unfinished:
        logger.warning("gateway turns: %d booking(s) cut short by shutdown", len(unfinished))
        for task in unfinished:
            task.cancel()
        await asyncio.gather(*unfinished, return_exceptions=True)


async def sweep_turns_periodically(
    proxy: Any, registry: PendingTurnRegistry, interval: float
) -> None:
    """Expire pending turns on a timer, so a turn whose relay never comes is
    booked even when no later request runs the lazy sweep, and book the rows
    another replica's shutdown left."""
    while True:
        await asyncio.sleep(interval)
        registry.sweep()
        await book_left_over(proxy)


def start_gateway_tasks(proxy: Any) -> list[asyncio.Task[Any]]:
    """Background tasks on the running loop: the turn sweep
    (``HEADROOM_GATEWAY_TURN_SWEEP_SECONDS``, ``0`` turns it off) and, when
    this replica advertises a URL, its heartbeat."""
    loop = asyncio.get_running_loop()
    tasks: list[asyncio.Task[Any]] = []
    registry = getattr(proxy, "gateway_turns", None)
    interval = _env_float(TURN_SWEEP_ENV, DEFAULT_TURN_SWEEP_SECONDS)
    if registry is not None and interval > 0:
        sweep = sweep_turns_periodically(proxy, registry, interval)
        tasks.append(loop.create_task(sweep, name="headroom-gateway-turn-sweeper"))
    directory = getattr(proxy, "gateway_replica", None)
    if directory is not None and directory.url is not None:
        tasks.append(loop.create_task(directory.heartbeat(), name="headroom-replica-heartbeat"))
    return tasks


async def forward_to_owner(
    proxy: Any, request: Any, turn_id: str, body: dict[str, Any]
) -> tuple[Any, str | None]:
    """The owner's answer to a response half that landed on another replica:
    ``(answer, None)``; ``(None, reason)`` when another replica owns the turn
    but could not answer; ``(None, None)`` when no other replica owns it (this
    one does, or the turn id names none)."""
    directory = getattr(proxy, "gateway_replica", None)
    owner = owner_of(turn_id)
    if directory is None or owner is None or owner == directory.replica_id:
        return None, None
    forwarded_from = request.headers.get(FORWARDED_HEADER)
    if forwarded_from:
        return None, f"replica {forwarded_from} already forwarded it here"
    url = directory.url_of(owner, turn_id)
    if url is None:
        return None, "no URL for the owner in the shared store (no pin, advertisement lapsed)"
    answer, reason = await directory.forward(url, body)
    if answer is not None and answer.status_code == 404:
        return answer, "the owner does not know the turn either"
    return answer, (reason or None)


def bury_turn(proxy: Any, turn: PendingTurn, draft: RequestOutcome) -> None:
    """Leave a tombstone for a turn booked without usage, so its late relay
    can still book the usage (see :func:`book_late_relay`)."""
    relayed = bool(turn.call_usages)
    bound = _request_labels(turn)
    tombstone = {
        "request_id": draft.request_id,
        "provider": draft.provider,
        "model": draft.model,
        "client": draft.client,
        "project": draft.project or bound.get("project"),
        "labels": bound.get("labels"),
        # What the expiry booked as an estimated prompt (none once rounds
        # had relayed their billed usage); a late relay books only the
        # provider's input beyond it.
        "booked_input_tokens": 0 if relayed else draft.optimized_tokens,
        # The round the turn was waiting for: a late relay must answer it.
        "round": turn.rounds,
        # The budget ledger that booked the estimate: only a relay landing on
        # this replica can replace it (each replica has its own budget). None
        # once calls had relayed: the expiry booked those calls, never the
        # one still owed, so the late call adds its own bill and settles
        # nothing (an earlier call's estimated prompt is that call's spend).
        "ledger": None
        if relayed
        else getattr(getattr(proxy, "cost_tracker", None), "ledger_id", None),
    }
    store_tombstone(proxy, turn.turn_id, tombstone)


def store_tombstone(proxy: Any, turn_id: str, tombstone: dict[str, Any]) -> None:
    """Keep ``tombstone`` for a late relay: in the shared store, else locally."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    if shared is not None and shared.bury(turn_id, tombstone):
        return
    registry = getattr(proxy, "gateway_turns", None)
    if registry is not None:
        registry.bury(turn_id, tombstone, TOMBSTONE_SECONDS)


def dig_up_turn(
    proxy: Any, turn_id: str, round_no: int | None
) -> tuple[dict[str, Any] | None, bool, bool]:
    """``(tombstone, consumed, retry)`` for a late relay naming ``round_no``.
    The tombstone is taken only when the relay answers its round, so a stale
    round leaves it and its deadline as they were for the right one. A shared
    one is claimed (see :meth:`SharedTurns.dig_up`) until the relay settles
    or releases it. ``retry`` is True when Redis could not answer or another
    delivery's claim is unsettled: the gateway should send the relay again."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    found: Any = None
    if shared is not None:
        found, consumed = shared.dig_up(turn_id, round_no)
        if isinstance(found, dict):
            return found, consumed, False
    registry = getattr(proxy, "gateway_turns", None)
    tombstone, consumed = (
        registry.dig_up(turn_id, round_no) if registry is not None else (None, False)
    )
    return tombstone, consumed, tombstone is None and (found is UNAVAILABLE or found is CLAIMED)


def _usage_correction(
    request_id: str,
    usage: NormalizedUsage,
    of: dict[str, Any],
    *,
    status: int,
    latency_ms: float | None,
) -> RequestOutcome:
    """A booking of ``usage`` for a request already counted: tokens and cost
    only (``usage_correction``), never a request, failure or saving. ``of``
    names the request: its provider, model, client and project."""
    correction = RequestOutcome(
        request_id=request_id,
        provider=str(of.get("provider") or ""),
        model=str(of.get("model") or ""),
        original_tokens=0,
        optimized_tokens=0,
        output_tokens=0,
        tokens_saved=0,
        attempted_input_tokens=0,
        client=of.get("client"),
        project=of.get("project"),
        usage_correction=True,
    )
    return complete_outcome(correction, usage, status=status, latency_ms=latency_ms)


def turn_bookings(
    turn: PendingTurn, draft: RequestOutcome, *, status: int, latency_ms: float | None
) -> list[RequestOutcome]:
    """What booking ``turn`` records: its outcome, then one usage correction
    per further billed call. The turn counts once as a request and a saving,
    and each call is priced at its own prompt, as the provider billed it.

    The outcome carries the first call's usage, the call whose prompt
    Headroom compressed and estimated, so the estimate stands in only for
    that call's missing input and never for a later call's. A turn whose
    final call failed books every billed call as a correction, because the
    failed outcome itself books no spend."""
    calls = turn.call_usages
    head = calls[0] if calls and status < 400 else None
    outcome = complete_outcome(draft, head, status=status, latency_ms=latency_ms)
    further = calls[1:] if head is not None else calls
    of = {
        "provider": draft.provider,
        "model": draft.model,
        "client": draft.client,
        "project": draft.project,
    }
    later = [
        _usage_correction(f"{draft.request_id}:call{n}", usage, of, status=200, latency_ms=None)
        for n, usage in enumerate(further, start=len(calls) - len(further))
    ]
    return [outcome, *later]


async def book_rows(proxy: Any, turn_id: str, rows: list[RequestOutcome]) -> None:
    """Write ``rows`` in order. A write that fails does not drop the ones after
    it; the first failure is raised once all have been tried. Cancelled
    (shutdown), the rows not written go to the shared store for another replica
    (:func:`book_left_over`)."""
    failed: Exception | None = None
    for n, outcome in enumerate(rows):
        row = RowWrite()
        token = ROW_WRITE.set(row)
        try:
            await proxy._record_request_outcome(outcome)
        except asyncio.CancelledError:
            leave_rows(proxy, turn_id, rows[n:] if row.withdraw() else rows[n + 1 :])
            raise
        except Exception as exc:
            logger.exception("gateway turn %s: booking %s failed", turn_id, outcome.request_id)
            failed = failed or exc
        finally:
            ROW_WRITE.reset(token)
    if failed is not None:
        raise failed


def leave_rows(proxy: Any, turn_id: str, rows: list[RequestOutcome]) -> None:
    """Hand ``rows``, not written here, to whichever replica books them next."""
    if not rows:
        return
    shared = getattr(proxy, "gateway_shared_turns", None)
    # The budget holding an expiry's estimate ends with this process: the next
    # one books what the bill adds to that estimate, as any other replica does.
    records = [encode_outcome(dataclasses.replace(r, expiry_estimate_ref=None)) for r in rows]
    labels = {**_request_labels(), "attributions": [handler_labels(r) for r in rows]}
    if shared is None or not shared.leave(turn_id, records, labels):
        logger.error(
            "gateway turn %s: %d usage row(s) not booked before shutdown are lost: %s",
            turn_id,
            len(rows),
            "no shared session store" if shared is None else "the shared store did not take them",
        )


async def book_left_over(proxy: Any, turn_id: str | None = None) -> tuple[bool, bool]:
    """Book the rows a shut-down replica left, for ``turn_id`` or for every
    turn. ``(booked, retry)``: whether any were booked here, and whether
    another booking of them is still running."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    booked = retry = False
    if shared is None:
        return booked, retry
    for name in shared.left_over(turn_id):
        record = shared.take_left(name)
        if not isinstance(record, dict):
            retry = retry or record is CLAIMED or record is UNAVAILABLE
            continue
        try:
            own = itertools.chain(record.get("attributions") or (), itertools.repeat(None))
            rows = [decode_outcome(row, labels) for row, labels in zip(record["rows"], own)]
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("gateway turns: left rows %s unusable here (%s)", name, exc)
            shared.release_left(name)  # a replica of the version that wrote them can
            continue
        bound = _request_labels()
        _bind_labels(record)  # not those of the relay or sweep that found them
        try:
            await book_rows(proxy, str(record["turn_id"]), rows)
        except Exception:  # logged by book_rows; what failed may have run in part
            logger.warning("gateway turns: left rows %s were not all booked", name)
        finally:
            _bind_labels(bound)
            shared.settle_left(name)
        booked = True
    return booked, retry


async def book_turn(proxy: Any, turn: PendingTurn, bookings: list[RequestOutcome]) -> None:
    """:func:`book_rows`, then settle ``turn``'s claim and let a retry in. Run
    as its own task: a handler cancelled between two writes must not drop the
    rest."""
    try:
        await book_rows(proxy, turn.turn_id, bookings)
    finally:
        # A write that failed may have run in part, and rows cut short were
        # handed over by themselves: the claim is never handed out again.
        settle_claim(proxy, turn)
        turn.in_flight = False


def _late_answer(turn_id: str, usage: NormalizedUsage | None) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse(
        {
            "action": "done",
            "status": "late",
            "turn_id": turn_id,
            "response": None,
            "frozen_message_count": None,
            "usage_applied": False,
            "rounds": 0,
            "billed_usage": usage.as_anthropic() if usage is not None else None,
        }
    )


async def book_late_relay(
    proxy: Any,
    turn_id: str,
    tombstone: dict[str, Any],
    usage: NormalizedUsage | None,
    *,
    status: int,
    latency_ms: float | None,
) -> Any:
    """Answer a relay for a turn already booked on expiry. Its usage is booked
    as a correction (``usage_correction``): tokens and cost only, never a
    second request, failure or saving, because the expiry booked those."""
    failed = status >= 400
    # A failed call is billed nothing, usage or not: settle the estimate to that.
    booking = NormalizedUsage() if usage is None and failed else usage
    if booking is not None:
        completed = _usage_correction(
            f"{tombstone.get('request_id') or turn_id}:late",
            booking,
            tombstone,
            status=status,
            latency_ms=latency_ms,
        )
        booked = int(tombstone.get("booked_input_tokens") or 0)
        tracker = getattr(proxy, "cost_tracker", None)
        estimated_on = tombstone.get("ledger")
        # On the replica that expired the turn, or the one that booked the
        # estimate it left at shutdown.
        holds = (
            tracker is not None
            and estimated_on is not None
            and (
                tracker.ledger_id == estimated_on
                or tracker.holds_estimate(str(tombstone.get("request_id")))
            )
        )
        # Settle only with an input count to settle to: a relay without one
        # (cache counts alone are not a prompt) leaves the estimate as the
        # prompt's cost; an explicit 0, or a failed call, replaces it.
        input_reported = booking.input_tokens is not None or failed
        here = holds and input_reported
        correction = dataclasses.replace(
            completed,
            expiry_booked_input_tokens=booked,
            expiry_estimate_ref=str(tombstone.get("request_id")) if here else None,
        )
        _bind_labels(tombstone)  # the turn's, not this relay's
        await book_rows(proxy, turn_id, [correction])
    logger.info("gateway turn %s: late relay booked as a usage correction", turn_id)
    return _late_answer(turn_id, usage)


async def book_claimed_late_relay(
    proxy: Any,
    turn_id: str,
    tombstone: dict[str, Any],
    usage: NormalizedUsage | None,
    *,
    status: int,
    latency_ms: float | None,
) -> Any:
    """:func:`book_late_relay`, then settle this replica's claim on the shared
    tombstone, in a task of its own: once the tombstone is taken the correction
    is booked even when the handler is cancelled, and the claim stays guarded
    until then. A booking that failed settles it too, as it may have booked
    part of the usage."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    registry = getattr(proxy, "gateway_turns", None)

    async def book() -> Any:
        try:
            pending = registry.expiry_bookings.get(turn_id) if registry is not None else None
            if pending is not None:
                # The relay can arrive in the same sweep that expired the turn,
                # before the expiry's booking has run: settle after it.
                try:
                    await asyncio.wait({pending})
                except asyncio.CancelledError:  # shutdown: nothing written yet
                    if shared is not None:
                        shared.release_dug_up(turn_id)
                    raise
            return await book_late_relay(
                proxy, turn_id, tombstone, usage, status=status, latency_ms=latency_ms
            )
        finally:
            if shared is not None:
                shared.settle_dug_up(turn_id)

    return await _shielded(book())


def on_turn_expired(proxy: Any, turn: PendingTurn) -> None:
    """Registry ``on_expire`` hook: record the deferred outcome, drop the coroutine.

    The sweep runs inside ``register``/``get``, which only the HTTP handlers
    call, so in production there is always a running loop and both the
    outcome record (``proxy._record_request_outcome`` is async — it shields the
    funnel and appends to the ledger in a worker thread) and the coroutine
    cancel are scheduled as tasks on it. Without a loop (direct registry use
    from a thread or a test) the draft cannot be recorded safely — the funnel's
    async primitives belong to the server loop — so it is parked on the
    registry's ``orphaned_outcomes`` list and flushed by the next expiry that
    does run on the loop. Recording is the safe direction to fail: a dropped
    draft is a missing row, a misrecorded one is a wrong dashboard.
    """
    if turn.in_flight:
        # Evicted for room while a relay drives it: that handler books what
        # the relay reported, or expires the turn itself if it stops first.
        turn.evicted = True
        return
    registry = getattr(proxy, "gateway_turns", None)
    orphans: list[RequestOutcome] | None = getattr(registry, "orphaned_outcomes", None)

    draft = turn.outcome_draft
    recovered = False
    if draft is not None:
        claimed = claim_shared_turn(proxy, turn)
        if claimed is None:
            # Redis could not say whether another replica took the turn:
            # book it only once that is known, not on a guess.
            if registry is not None:
                registry.retry_claim(turn, CLAIM_RETRY_SECONDS)
                return
        if not claimed:
            draft = None  # another replica took the relay and booked it
        elif turn.interrupted is not None:
            # This replica's own relay stopped before booking and nobody
            # retried it: book the provider usage it carried. A billed call is
            # usage, not an estimate, so no late correction is left for it; a
            # failed call (none billed) keeps its correction tombstone.
            turn.usage, turn.billed, calls = turn.interrupted
            turn.call_usages.extend(calls)
            turn.interrupted = None
            recovered = bool(calls)
    turn.outcome_draft = None
    if turn.runner is not None:
        _spawn(turn.runner.cancel())

    bookings: list[RequestOutcome] = []
    if draft is not None:
        # Calls relayed before expiry are billed usage, not an estimate.
        try:
            bookings = turn_bookings(turn, draft, status=200, latency_ms=None)
            draft = bookings[0]
            if not recovered:
                bury_turn(proxy, turn, draft)
        except Exception:
            unclaim_turn(proxy, turn)  # nothing booked: a relay elsewhere may
            raise
        settle_claim(proxy, turn)
    waiting = list(orphans) if orphans else []
    if orphans:
        orphans.clear()
    # Never the sweeping request's context: an orphan's own is gone, so it is
    # recorded with none (no labels beats someone else's).
    own = turn.context.copy() if turn.context else contextvars.Context()
    for rows, context in ((waiting, contextvars.Context()), (bookings, own)):
        if not rows:
            continue
        task = _spawn(book_rows(proxy, turn.turn_id, rows), context=context)
        if task is not None and rows is bookings and registry is not None:
            registry.expiry_bookings[turn.turn_id] = task
            task.add_done_callback(
                functools.partial(_forget_booking, registry.expiry_bookings, turn.turn_id)
            )
        if task is None:
            if orphans is not None:
                orphans.extend(rows)
            logger.warning(
                "gateway turn %s expired outside an event loop; outcome deferred",
                turn.turn_id,
            )


# --------------------------------------------------------------------------- #
# Request half                                                                 #
# --------------------------------------------------------------------------- #


def _count_tools_with(tokenizer: Any) -> Callable[[Any], int]:
    return lambda value: tokenizer.count_text(json.dumps(value, default=str)) if value else 0


def compact_gateway_tools(tools: Any) -> tuple[Any, list[str]]:
    """Deterministic, request-only tool schema compaction (chat-handler parity).

    Layer 1 (annotation stripping) always runs; layer 2 (description
    truncation) only behind ``HEADROOM_TOOL_DESC_MAX_CHARS``. The compaction
    module caches by tools digest and hands back the SAME cached list on every
    hit, so the result is deep-copied before a hook may mutate it in place —
    otherwise one turn's hook edits would leak into every later turn's
    "identical" compaction and break byte stability.

    Native tool-search deferral runs AFTER this, in :func:`defer_gateway_tools`,
    in the chat handler's order (compaction, deferral, hooks, history repair).
    """
    if not isinstance(tools, list) or not tools:
        return tools, []
    from headroom.proxy.tool_schema_compaction import (
        compact_tool_descriptions,
        compact_tools,
        tool_desc_max_chars,
    )

    transforms: list[str] = []
    payload, modified, _, _ = compact_tools({"tools": tools})
    if modified and payload.get("tools") is not None:
        tools = copy.deepcopy(payload["tools"])
        transforms.append("tool_schema_compaction")
    max_chars = tool_desc_max_chars()
    if max_chars > 0:
        payload, modified, _, _ = compact_tool_descriptions({"tools": tools}, max_chars)
        if modified and payload.get("tools") is not None:
            tools = copy.deepcopy(payload["tools"])
            if "tool_schema_compaction" not in transforms:
                transforms.append("tool_schema_compaction")
            transforms.append("tool_desc_compaction")
    return tools, transforms


# Emitted when tool schemas were deferred, by core (:func:`defer_gateway_tools`)
# or by a turn hook (the tool-search extension's native tier). Both write core's
# ``tool_search_deferred_*`` tags and the label is derived from them, so /stats,
# the outcome and the response half see what the chat path's deferral produces.
NATIVE_DEFERRAL_LABEL = "tool_search:native_deferral"
# Sent beside a deferred tools array. The first-party API does not need it
# (tool search is GA there) and accepts it; the tool-search extension has
# always sent it on this path, so gateways see the same headers either way.
TOOL_SEARCH_BETA = "advanced-tool-use-2025-11-20"


# Tag the request hooks read: True/False when ``gateway.upstream`` says whether
# the upstream takes the first-party tool-search shape, absent when unknown.
TOOL_SEARCH_UPSTREAM_TAG = "tool_search_upstream_ok"


def gateway_upstream_accepts_tool_search(upstream: GatewayUpstream | None) -> bool | None:
    """Whether this turn's upstream takes Anthropic's first-party tool search
    shape (``tool_search_tool_*`` + ``defer_loading``); ``None`` when the
    gateway did not say.

    Only the gateway knows where the turn goes: ``provider == "anthropic"``,
    and when a ``base_url`` is given it must be one the proxy would defer for
    itself. Without ``gateway.upstream`` core does not guess from its own
    configuration (a gateway may route a plain ``claude-*`` name to Bedrock or
    Vertex, which reject the shape), so core never defers then.
    """
    if upstream is None:
        return None
    if upstream.provider != "anthropic":
        return False
    from headroom.proxy.helpers import anthropic_first_party_tool_search_supported

    return upstream.base_url is None or anthropic_first_party_tool_search_supported(
        upstream.base_url
    )


def defer_gateway_tools(
    tools: Any, *, tags: dict[str, Any], count_text: Callable[[str], int] | None
) -> tuple[Any, list[str], dict[str, str]]:
    """Core's native Anthropic tool deferral on the gateway contract (D1).

    The chat path's deferral (:func:`~headroom.proxy.helpers.apply_tool_search_deferral`,
    same resident set, threshold, tags and estimated ``tool_search`` booking).
    The caller has checked the provider, the upstream and the shape. Returns
    ``(tools, transforms, provider_headers)``; ``tools`` by identity when
    nothing was deferred. A pure function of ``tools``, so the tools prefix
    stays byte-stable across turns. Skipped when a hook declares
    ``owns_tool_deferral``; a hook that does not and runs later sees the
    search tool and stands down, so nothing is booked twice.
    """
    from headroom.proxy.helpers import apply_tool_search_deferral, tools_are_anthropic_shaped

    if not tools_are_anthropic_shaped(tools):
        return tools, [], {}
    deferred_tools, count, tokens = apply_tool_search_deferral(
        tools, tags, count_text or (lambda _text: 0)
    )
    if not count:
        return tools, [], {}
    return (
        deferred_tools,
        [f"{NATIVE_DEFERRAL_LABEL}:{count}tools:{tokens}tok"],
        {ANTHROPIC_BETA_HEADER: TOOL_SEARCH_BETA},
    )


TOOL_SEARCH_REPAIR_LABEL = "router:tool_search_repair"
TOOL_SEARCH_REF_REPAIR_LABEL = "router:tool_search_ref_repair"
CCR_RETRIEVE_REPAIR_LABEL = "router:ccr_retrieve_repair"


def repair_history(
    messages: list[dict[str, Any]], tools: Any, *, provider: str
) -> tuple[list[dict[str, Any]], Any, list[str]]:
    """The proxy's three history repairs, in its order (request-only).

    Returns ``(messages, tools, labels)``; inputs come back by identity when
    nothing needed repairing. Anthropic validates every reference in the
    request against THIS request's tools, and a client replays one transcript
    on side requests with a different, smaller tools array (Claude Code's
    Stop-hook evaluator, ``/compact``), so each would 400 without its repair:

    1. ``tools``: a ``tool_reference`` naming a typed search tool (the search
       mechanism is never a reference target) is dropped. First, because it
       shrinks what the history references below can resolve against.
    2. ``server_tool_use`` / ``tool_search_tool_result`` blocks the tools
       cannot support become text in place.
    3. ``headroom_retrieve`` ``tool_use`` / ``tool_result`` pairs become text
       when the tools do not declare it. CCR's own injection
       (:func:`arm_ccr_redrive`) runs later and only adds the tool, so a
       neutralized pair stays valid.

    Deterministic (same request, same output), and it must be the LAST stage
    that can invalidate a reference: after deferral and after the hooks.
    """
    if provider != "anthropic":
        return messages, tools, []
    from headroom.proxy.helpers import (
        strip_unsupported_ccr_retrieve_blocks,
        strip_unsupported_tool_search_blocks,
        strip_unsupported_tool_search_references,
    )

    labels: list[str] = []
    repaired_tools, refs = strip_unsupported_tool_search_references(tools)
    if refs:
        tools = repaired_tools
        labels.append(f"{TOOL_SEARCH_REF_REPAIR_LABEL}:{int(refs)}refs")
    repaired, stripped = strip_unsupported_tool_search_blocks(messages, tools)
    if stripped:
        messages = repaired
        labels.append(f"{TOOL_SEARCH_REPAIR_LABEL}:{int(stripped)}blocks")
    repaired, neutralized = strip_unsupported_ccr_retrieve_blocks(messages, tools)
    if neutralized:
        messages = repaired
        labels.append(f"{CCR_RETRIEVE_REPAIR_LABEL}:{int(neutralized)}blocks")
    return messages, tools, labels


@dataclass
class RequestTransformResult:
    messages: list[dict[str, Any]]
    tools: Any
    ctx: TurnContext | None
    transforms: list[str]
    redrive_armed: bool
    # Headers the gateway must SET on the provider request (name -> value);
    # empty when no transform needs one.
    headers: dict[str, str] = field(default_factory=dict)
    # Messages were rewritten by a stage the pipeline's own count never saw
    # (a hook fold, history repair): the caller must recount ``tokens_after``.
    messages_rewritten: bool = False
    # The Anthropic top-level ``system`` after the hooks (the input object when
    # no hook replaced it); ``None`` for other providers.
    system: Any = None


class RequestTransformer:
    """Tool compaction + request-side turn hooks for one gateway turn.

    Synchronous and CPU-bound (token counts, schema walks), so the handler
    runs it on the compression executor — in session mode after
    ``finalize_turn`` and before the tracker snapshots, because the hook
    output is what the gateway forwards and therefore what ``record_returned``
    must remember. A hook that is not a pure function of its input will bust
    the replayed prefix in session mode, exactly as it would on the proxy path.
    """

    def __init__(
        self,
        *,
        provider: str,
        model_name: str,
        tools: Any,
        config: Any,
        tags: dict[str, Any],
        caps: GatewayCapabilities,
        system: Any = None,
        conversation: str | None = None,
        tool_search_upstream_ok: bool | None = None,
    ) -> None:
        self.provider = provider
        self.system = system
        self.model_name = model_name
        self.tools = tools
        self.config = config
        self.tags = tags
        self.caps = caps
        # ``TurnContext.conversation``: the gateway session, when one is named.
        self.conversation = conversation
        # :func:`gateway_upstream_accepts_tool_search` for this turn.
        self.tool_search_upstream_ok = tool_search_upstream_ok
        self.result: RequestTransformResult | None = None
        # Tool-definition tokens the request hooks ADDED (e.g. a search tool).
        # The compress handler adds it to ``tokens_after``: it is sent too.
        self.tool_growth_tokens = 0
        # Message tokens the request hooks ADDED (only counted by the handler
        # when it did not recount the messages), and tool tokens they removed
        # (booked on turn_hook_tools_saved_tokens), for signed netting.
        self.message_growth_tokens = 0
        self.hook_tool_saved_tokens = 0
        # Tool-definition tokens before and after schema compaction, both 0 when
        # it changed nothing or could not be counted. The compress handler folds
        # them into ``tokens_before``/``tokens_after``, as the chat handlers do.
        self.compaction_tokens_before = 0
        self.compaction_tokens_after = 0
        # System-prompt tokens before and after the hooks, both 0 when no hook
        # changed it or it could not be counted; folded like compaction.
        self.system_tokens_before = 0
        self.system_tokens_after = 0
        self._tokenizer: Any = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from headroom.tokenizers import get_tokenizer

            self._tokenizer = get_tokenizer(self.model_name)
        return self._tokenizer

    def count_messages(self, messages: list[dict[str, Any]], fallback: int) -> int:
        """Recount after a hook folded; the pipeline's own count is stale then.
        Same per-model tokenizer the derived pipelines use, so the scale
        matches ``tokens_before``. Falls back to the pipeline count."""
        try:
            return int(self._get_tokenizer().count_messages(messages))
        except Exception:
            return fallback

    @property
    def folded_messages(self) -> bool:
        return self.result is not None and self.result.messages_rewritten

    @property
    def hook_changed_request(self) -> bool:
        """A request hook changed what is sent: system prompt, messages or tools."""
        return (
            self.system_tokens_before != self.system_tokens_after
            or self.folded_messages
            or self.message_growth_tokens > 0
            or self.tool_growth_tokens > 0
            or self.hook_tool_saved_tokens > 0
        )

    def run(
        self, messages: list[dict[str, Any]], *, sent: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        """``sent``: see :meth:`headroom.proxy.compress_turn.CompressTurn.transform`."""
        # Copies by value: a hook may replace a list slot or edit a message (or
        # a nested block) in place, and ``sent`` can share those dicts.
        before_hooks = copy.deepcopy(messages) if sent is not None else messages
        sent = copy.deepcopy(sent)
        transforms: list[str] = []
        headers: dict[str, str] = {}
        messages_rewritten = False
        tools, tool_transforms = compact_gateway_tools(self.tools)
        transforms.extend(tool_transforms)

        ctx: TurnContext | None = None
        redrive_armed = False
        # Replay mode re-runs hooks over the whole history each turn, which
        # reproduces only prefix-stable rewrites; the others are skipped.
        replay = prefix_replay_enabled()
        hooks = [
            h
            for h in registered_turn_hooks()
            if not replay or getattr(h, "prefix_stable", True) is not False
        ]
        count_messages: Callable[[list[dict[str, Any]]], int] | None = None
        count_tools: Callable[[Any], int] | None = None
        count_text: Callable[[str], int] | None = None
        try:
            tokenizer = self._get_tokenizer()
            count_messages = tokenizer.count_messages
            count_tools = _count_tools_with(tokenizer)
            count_text = tokenizer.count_text
        except Exception:
            logger.debug("gateway turn: tokenizer unavailable; hook savings uncounted")
        if tool_transforms:
            # Counted before any hook runs: a hook may edit the compacted list.
            # Tools the client already deferred are not billed, so their
            # compaction saves nothing.
            history = loading_history(self.provider, messages)
            compacted_before = _safe_count(count_tools, billed_tools(self.tools, history))
            compacted_after = _safe_count(count_tools, billed_tools(tools, history))
            if compacted_before is not None and compacted_after is not None:
                self.compaction_tokens_before = compacted_before
                self.compaction_tokens_after = compacted_after

        # Core deferral after compaction and before the hooks: the chat
        # handler's order. Booked on the tags, not on the compaction counts.
        # Hooks read the upstream decision from the tags; a hook that owns
        # deferral (the tool-search extension, with its own resident set and
        # threshold) replaces core's.
        from headroom.proxy.helpers import tool_search_deferral_enabled

        if self.tool_search_upstream_ok is not None:
            self.tags[TOOL_SEARCH_UPSTREAM_TAG] = self.tool_search_upstream_ok
        deferral_headers: dict[str, str] = {}
        if (
            self.tool_search_upstream_ok
            and self.provider == "anthropic"
            and not any(getattr(h, "owns_tool_deferral", False) for h in hooks)
            and tool_search_deferral_enabled()
        ):
            tools, deferral_transforms, deferral_headers = defer_gateway_tools(
                tools, tags=self.tags, count_text=count_text
            )
            transforms.extend(deferral_transforms)

        # Built even with no hook registered: the response half drives CCR
        # retrieval through the same context (messages + live tools).
        ctx = TurnContext(
            provider=self.provider,
            model=self.model_name,
            messages=messages,
            tools=tools,
            config=self.config,
            tags=self.tags,
            count_messages=count_messages,
            count_tools=count_tools,
            system=self.system,
            conversation=self.conversation,
        )
        ctx.provider_headers.update(deferral_headers)
        if hooks:
            msg_before = _safe_count(count_messages, messages)
            system_before = count_system_tokens(count_messages, self.system)
            tools_snapshot = (
                accounting_call(
                    tools_before_hook,
                    tools,
                    loading_history(self.provider, messages),
                    count_tools,
                    self.tags,
                )
                if count_tools is not None
                else None
            )
            deferred_before = self.tags.get("tool_search_deferred_tools")
            run_request_hooks(
                ctx, stream_safe_only=not self.caps.redrive_allowed, prefix_stable_only=replay
            )
            messages = ctx.messages
            tools = ctx.tools
            system_after = count_system_tokens(count_messages, ctx.system)
            if (
                system_before is not None
                and system_after is not None
                and system_before != system_after
            ):
                self.system_tokens_before = system_before
                self.system_tokens_after = system_after
                transforms.append("turn_hook:system")
            deferred_after = self.tags.get("tool_search_deferred_tools")
            if deferred_after and deferred_after != deferred_before:
                transforms.append(
                    f"{NATIVE_DEFERRAL_LABEL}:{int(deferred_after)}tools:"
                    f"{int(self.tags.get('tool_search_deferred_tokens', 0) or 0)}tok"
                )
            msg_after = _safe_count(count_messages, messages)
            if msg_before is not None and msg_after is not None:
                self.message_growth_tokens = max(0, msg_after - msg_before)
            if msg_before is not None and msg_after is not None and msg_after < msg_before:
                transforms.append("turn_hook")
                messages_rewritten = True
            counts = (
                accounting_call(
                    hook_tool_counts,
                    tools_snapshot,
                    tools,
                    loading_history(self.provider, messages),
                    count_tools,
                )
                if tools_snapshot is not None and count_tools is not None
                else None
            )
            if counts is not None:
                tools_before, tools_after = counts
                self.tool_growth_tokens = max(0, tools_after - tools_before)
                saved = max(0, tools_before - tools_after)
                self.hook_tool_saved_tokens = saved
                if saved > 0:
                    self.tags["turn_hook_tools_saved_tokens"] = (
                        int(self.tags.get("turn_hook_tools_saved_tokens", 0) or 0) + saved
                    )
                    transforms.append(f"turn_hook:tools:{saved}tok")
            # Only hooks that ran can re-drive, and with redrive allowed every
            # hook ran; a fold-only (stream_safe) hook never comes back.
            redrive_armed = self.caps.redrive_allowed and any(
                _hook_needs_redrive(h, ctx) for h in hooks
            )

        # Provider headers core and the hooks asked for become the contract's
        # ``headers`` object; the gateway sets them on the provider call.
        headers = merge_provider_headers(self.caps.request_headers, ctx.provider_headers)

        if sent is not None:
            # A hook must not rewrite what the session already sent (that
            # busts the provider's cache from there on). Restored BEFORE the
            # repair below, so a reference the repair drops stays dropped.
            from headroom.proxy.session_engine import restore_hook_prefix

            restored = restore_hook_prefix(before_hooks, messages, sent)
            if restored is not messages:
                messages = restored
                if ctx is not None:
                    ctx.messages = messages

        # History repair last: nothing past this point may change the tools
        # the references are validated against (CCR injection only adds).
        try:
            repaired, tools, repair_labels = repair_history(messages, tools, provider=self.provider)
            transforms.extend(repair_labels)
            ctx.tools = tools
            if repaired is not messages:
                messages = repaired
                messages_rewritten = True
                ctx.messages = messages
        except Exception:
            logger.exception("gateway turn: history repair failed; messages unchanged")

        self.result = RequestTransformResult(
            messages=messages,
            tools=tools,
            ctx=ctx,
            transforms=transforms,
            redrive_armed=redrive_armed,
            headers=headers,
            messages_rewritten=messages_rewritten,
            system=ctx.system,
        )
        return messages


def _hook_needs_redrive(hook: Any, ctx: TurnContext) -> bool:
    """Whether ``hook`` needs this turn's response half to re-drive the model.

    A hook that declares re-drive per turn (``declares_redrive``) needs it only
    when its ``on_request`` called ``ctx.request_redrive``; any other buffered
    hook with an ``on_response`` is assumed to need it on every turn."""
    if getattr(hook, "on_response", None) is None or getattr(hook, "stream_safe", False):
        return False
    if not getattr(hook, "declares_redrive", False):
        return True
    return getattr(hook, "name", type(hook).__name__) in ctx.redrive_requests


def _safe_count(counter: Callable[[Any], int] | None, value: Any) -> int | None:
    if counter is None:
        return None
    try:
        return int(counter(value))
    except Exception:
        return None


def arm_ccr_redrive(
    result: RequestTransformResult,
    *,
    provider: str,
    caps: GatewayCapabilities,
    mode: str | None,
    ccr_hashes: list[str],
    responses_shape: bool = False,
) -> bool:
    """``config.mode="ccr"`` on the gateway contract: inject ``headroom_retrieve``
    and make the response half answer it.

    Only when markers were actually inserted (nothing to retrieve otherwise)
    and the gateway can re-drive — a marker the model cannot resolve is a
    shrink without reload. The tool goes into the live ``ctx.tools`` too, so a
    re-drive request carries it. Chat-completions and Anthropic tool shapes
    only (``create_ccr_tool_definition``); the Responses API flat shape is
    not produced here.
    """
    if mode != "ccr" or not caps.redrive_allowed or not ccr_hashes:
        return False
    from headroom.ccr import CCR_TOOL_NAME
    from headroom.ccr.tool_injection import create_ccr_tool_definition

    tools = list(result.tools) if isinstance(result.tools, list) else []
    present = any(
        isinstance(t, dict)
        and (
            t.get("name") == CCR_TOOL_NAME
            or (isinstance(t.get("function"), dict) and t["function"].get("name") == CCR_TOOL_NAME)
        )
        for t in tools
    )
    if not present:
        tools.append(
            create_ccr_tool_definition("openai_responses" if responses_shape else provider)
        )
        result.transforms.append("ccr_tool_injected")
    result.tools = tools
    if result.ctx is not None:
        result.ctx.tools = tools
    return True


def make_response_runner(proxy: Any, turn: PendingTurn) -> Callable[..., Any]:
    """The coroutine the ``SuspendedHookRunner`` parks for this turn.

    CCR retrieval first (the model asked for original bytes; it must have them
    before any hook sees a "final" answer), then the registered turn hooks —
    the order the chat path uses. Both re-drive through the same suspending
    ``call_model``. A CCR failure never propagates: the gateway forwards the
    response it holds, tool call and all, which is what the proxy path does
    when a continuation fails.
    """

    async def run(ctx: TurnContext, response: dict[str, Any], call_model: Any) -> Any:
        current = response
        handler = getattr(proxy, "ccr_response_handler", None)
        if turn.ccr_armed and handler is not None:
            try:
                if handler.has_ccr_tool_calls(current, turn.tool_call_provider):

                    async def api_call_fn(messages: list[dict[str, Any]], tools: Any) -> Any:
                        # Mirrors the chat path's continuation closure: the
                        # re-drive request carries the handler's tools.
                        if tools is not None:
                            ctx.tools = tools
                        return await call_model(messages)

                    current = await handler.handle_response(
                        current,
                        ctx.messages,
                        ctx.tools,
                        api_call_fn,
                        provider=turn.tool_call_provider,
                        history=turn.history,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("gateway turn %s: CCR retrieval failed", turn.turn_id)
        final = await run_response_hooks(
            ctx, current, call_model, prefix_stable_only=prefix_replay_enabled()
        )
        return drop_hidden_round_thinking(final, response)

    return run


def build_provider_body(
    body: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: Any,
) -> dict[str, Any]:
    """The complete provider request: every pass-through field, final
    ``messages`` and ``tools``; never the Headroom control keys.

    A Responses body (Codex) reached the handler as ``input`` and was given a
    chat-shaped view under ``messages`` so the pipeline could work on it. Here
    that goes back: the compressed text is written into ``input`` and the view
    is dropped, so the gateway forwards the shape its client actually sent. If
    the view cannot be mapped back confidently the original ``input`` is
    forwarded uncompressed -- a smaller request is worth nothing next to a
    transcript the provider will reject.
    """
    from headroom.proxy.gateway_native import apply_view as apply_native_view
    from headroom.proxy.gateway_responses import apply_view as apply_responses_view

    out = {k: v for k, v in body.items() if k not in BODY_CONTROL_KEYS}
    if view_shape(body):
        # Gemini and Converse: same contract as Responses, and their tools
        # are not a chat `tools` list, so they are forwarded as sent.
        out, aligned = apply_native_view(out, body[GATEWAY_NATIVE_VIEW_MARKER], messages)
        if not aligned:
            logger.warning(
                "gateway turn: %s view did not map back; forwarding the original transcript",
                view_shape(body),
            )
        return out
    if carries_view(body):
        out, applied = apply_responses_view(out, messages)
        out.pop("messages", None)
        if not applied and not view_maps_back(out, messages):
            # The transcript goes out as it arrived while the answer's
            # `tokens_after` says otherwise, so say so once rather than let a
            # gateway quietly report a saving that was not taken. A view that
            # lines up but had nothing to shorten (a one-line `input` string,
            # most short turns) is not this and is not worth a warning.
            logger.warning(
                "gateway turn: Responses view did not map back; forwarding the original input"
            )
    elif is_responses_body(out) or native_shape(out):
        # A Responses body that never got a view: the bypass header returns
        # before one is built. Adding `messages` here is a guaranteed 400
        # ("Unsupported parameter: 'messages'"), so the safest path in the
        # handler would have been the one that broke every Codex request.
        pass
    else:
        out["messages"] = messages
    if tools is not None:
        out["tools"] = tools
    restore_additional_tools(out, body.get(GATEWAY_TOOLS_PLAN_KEY))
    return out


def build_route(request: Any, provider_body: dict[str, Any], provider: str) -> dict[str, Any]:
    """Routing advice for the gateway. Headroom only advises — the gateway
    picks the upstream — but a routing extension's model choice is written
    into the body, as ``BackendResolver.for_request`` does on the proxy path,
    so ``route.model`` and ``body.model`` never disagree."""
    from headroom.proxy.route_advice import advice_from

    advice = advice_from(request)
    if advice is not None:
        provider_body["model"] = advice.model
    return {
        "model": provider_body.get("model"),
        "provider": (advice.provider if advice is not None and advice.provider else provider),
        "service_tier": provider_body.get("service_tier"),
        "reason": advice.reason if advice is not None else "",
    }


def compute_obligations(caps: GatewayCapabilities, *, redrive_armed: bool) -> list[str]:
    obligations: list[str] = []
    if caps.redrive_allowed and redrive_armed:
        obligations.append(OBLIGATION_REDRIVE)
    if caps.can_relay_response:
        obligations.append(OBLIGATION_RELAY_USAGE)
    return obligations


def new_turn_id() -> str:
    return uuid.uuid4().hex


def gateway_response_fields(
    *,
    request: Any,
    body: dict[str, Any],
    caps: GatewayCapabilities,
    messages: list[dict[str, Any]],
    tools: Any,
    obligations: list[str],
    turn_id: str,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The keys gateway mode adds to every ``/v1/compress`` answer, including
    the fail-open ones (originals, no obligations, no headers)."""
    provider_body = build_provider_body(body, messages, tools)
    return {
        "body": provider_body,
        "turn_id": turn_id,
        "route": build_route(
            request, provider_body, provider_for_model(str(provider_body.get("model") or ""))
        ),
        "obligations": list(obligations),
        "gateway": caps.echo(),
        "headers": dict(headers or {}),
        "wire_shape": wire_shape(body),
    }


def wire_shape(body: dict[str, Any]) -> str:
    """The request shape this turn read: ``gemini``, ``converse``,
    ``openai_responses``, or ``messages`` (Chat Completions or Anthropic).

    Echoed so a caller can tell an answer in its own shape from one by an
    older Headroom that read the body as something else."""
    if carries_view(body):
        return "openai_responses"
    return view_shape(body) or "messages"


# --------------------------------------------------------------------------- #
# Cache breakpoint placement                                                   #
# --------------------------------------------------------------------------- #


def _marks_a_message(messages: list[Any]) -> bool:
    return any(
        isinstance(block, dict) and "cache_control" in block
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for block in message["content"]
    )


def place_unmarked_breakpoint(provider_body: dict[str, Any], client_messages: Any) -> bool:
    """Give an Anthropic body whose client marked no message one breakpoint.

    Only on ``gateway.place_breakpoint: true``: a cache write bills 1.25x the
    input rate, so a gateway whose client chose not to cache keeps that
    choice by default (#4678, ``place_unmarked=False`` in session mode).
    Proxy parity when opted in: ``/v1/messages`` runs ``normalize_message_cache_control``
    with ``place_unmarked`` on, so a client that sends no ``cache_control``
    (a plain SDK caller behind a gateway) still gets its growing transcript
    prompt-cached instead of billed in full on every turn. The marker goes on
    the newest block-style message, deterministically, so turn N+1 reads what
    turn N wrote. A client that marked any message keeps its own placement,
    and a body already at Anthropic's breakpoint limit (system and tools
    markers) gets nothing, so the budget guard never has to undo this.
    """
    messages = provider_body.get("messages")
    if not isinstance(messages, list) or not isinstance(client_messages, list):
        return False
    if _marks_a_message(client_messages):
        return False
    from headroom.cache.prefix_tracker import normalize_message_cache_control
    from headroom.proxy.helpers import ANTHROPIC_MAX_CACHE_BREAKPOINTS, count_cache_breakpoints

    counts = count_cache_breakpoints(
        provider_body.get("system"), messages, provider_body.get("tools")
    )
    if counts["total"] >= ANTHROPIC_MAX_CACHE_BREAKPOINTS:
        return False
    placed = normalize_message_cache_control(messages, None, client_messages=client_messages)
    if placed is messages:
        return False
    provider_body["messages"] = placed
    return True


# --------------------------------------------------------------------------- #
# Output shaping                                                               #
# --------------------------------------------------------------------------- #


def shape_gateway_body(
    provider_body: dict[str, Any],
    *,
    provider: str,
    model_name: str,
    config: Any,
    input_tokens: int,
    transforms: list[str],
) -> str | None:
    """Verbosity steering on the provider body (chat-handler parity, request-only).

    Same gates as both chat handlers: ``shaper_enabled_for(config)`` (the
    ``proxy_output_shaper`` rollout / ``HEADROOM_OUTPUT_SHAPER``),
    ``steering_allowed_for(config)`` (off in ``mode="cache"``), the
    conversation-stable ``HEADROOM_OUTPUT_HOLDOUT`` arm, and the level from
    ``resolve_verbosity_level``. Anthropic bodies get the block appended to
    ``system``; OpenAI chat bodies to the last system/developer message;
    Responses bodies to ``instructions``.

    The (arm, stratum) label always goes on ``transforms`` when the shaper is
    enabled — treatment or control — because that label is what the outcome
    funnel (``record_from_labels`` / ``estimate_request_savings``) reads to
    turn the relayed ``output_tokens`` into output savings. The steering block
    is byte-stable per level, so turn N+1 reproduces turn N's prefix.

    Mutates ``provider_body`` in place on copies of the fields it writes, so a
    session snapshot taken before this call (``record_returned``) never sees
    the steering block: the client resends its own system prompt every turn
    and the block is re-appended deterministically. Never raises.

    Returns the steering block placed on an OpenAI chat or Responses body,
    which a re-drive must put back exactly (see ``PendingTurn.steering_block``):
    both rebuild that field from the hook's view, which predates shaping.
    None when none was placed or the body is Anthropic's, whose ``system``
    a re-drive sends unchanged.
    """
    try:
        from headroom.proxy.output_savings import (
            assign_arm,
            conversation_key_from_body,
            conversation_key_from_responses_body,
            conversation_label,
            stratum_key,
            stratum_label,
        )
        from headroom.proxy.output_shaper import (
            OutputShaperSettings,
            classify_responses_turn,
            classify_turn,
            output_holdout_fraction,
            resolve_verbosity_level,
            shape_openai_chat_request,
            shape_request,
            shape_responses_request,
            shaper_enabled_for,
            steering_allowed_for,
        )
        from headroom.proxy.output_steering import openai_chat_steering_target_index
        from headroom.proxy.output_verbosity_policy import steering_text

        settings = OutputShaperSettings.from_env(
            enabled=shaper_enabled_for(config),
            steering_enabled=steering_allowed_for(config),
        )
        if not settings.enabled:
            return None
        responses = is_responses_body(provider_body)
        conversation = (
            conversation_key_from_responses_body(provider_body)
            if responses
            else conversation_key_from_body(provider_body)
        )
        arm = assign_arm(conversation, output_holdout_fraction())
        messages = provider_body.get("messages")
        turn_kind = (
            classify_responses_turn(provider_body.get("input"))
            if responses
            else classify_turn(messages if isinstance(messages, list) else [])
        ).value
        stratum = stratum_key(
            turn_kind=turn_kind,
            input_tokens=int(input_tokens or 0),
            model=model_name,
            # A Codex body declares its tools in `additional_tools` items.
            has_tools=bool(provider_body.get("tools")) or has_tool_carriers(provider_body),
        )
        # The conversation rides with the stratum, as on the proxy: it is the
        # unit the arm was assigned to, so the ledger counts conversations.
        transforms.append(stratum_label(arm, stratum))
        transforms.append(conversation_label(conversation))
        if arm != "treatment":
            return None
        level, _src = resolve_verbosity_level(settings)

        block = None
        if responses:
            # Steering goes on the ``instructions`` tail (the Responses cache
            # hot zone); a copy keeps the client's own value untouched.
            if provider_body.get("instructions") is not None:
                provider_body["instructions"] = copy.deepcopy(provider_body["instructions"])
            result = shape_responses_request(provider_body, settings, level_override=level)
            if result.changed:
                block = steering_text(level)
        elif provider == "anthropic":
            if provider_body.get("system") is not None:
                provider_body["system"] = copy.deepcopy(provider_body["system"])
            result = shape_request(provider_body, settings, level_override=level)
        else:
            if isinstance(messages, list):
                # The injector mutates the target message dict in place; give
                # it a private copy so the session snapshot stays pristine.
                shallow = list(messages)
                target_index = openai_chat_steering_target_index(shallow)
                if target_index is not None:
                    shallow[target_index] = copy.deepcopy(shallow[target_index])
                provider_body["messages"] = shallow
            result = shape_openai_chat_request(provider_body, settings, level_override=level)
            if result.changed:
                block = steering_text(level)
        if result.changed:
            transforms.extend(result.labels or [])
        return block
    except Exception:  # shaping is best-effort; never fail the turn
        logger.exception("gateway turn: output shaping failed; body left as built")
        return None


def register_pending_turn(
    proxy: Any,
    *,
    turn_id: str,
    session_key: str | None,
    session_id: str | None,
    provider: str,
    model: str,
    body: dict[str, Any],
    ctx: TurnContext | None,
    obligations: list[str],
    outcome_draft: RequestOutcome | None,
    tags: dict[str, Any],
    client: str | None,
    ccr_armed: bool = False,
    wire_shape: str | None = None,
    ttl_seconds: float | None = None,
    history: Any = None,
    steering_block: str | None = None,
    breakpoint_placed: bool = False,
) -> PendingTurn | None:
    """Register the turn when there is something to wait for; ``None`` otherwise.
    ``ttl_seconds`` is the gateway's hint, already capped; else the registry's."""
    registry = getattr(proxy, "gateway_turns", None)
    if registry is None or not obligations:
        return None
    now = time.time()
    ttl = ttl_seconds or registry.ttl_seconds
    turn = PendingTurn(
        turn_id=turn_id,
        session_key=session_key,
        session_id=session_id,
        provider=provider,
        model=model,
        body=body,
        ctx=ctx,
        obligations=list(obligations),
        outcome_draft=outcome_draft,
        created_at=now,
        deadline=now + ttl,
        ttl_seconds=ttl,
        max_rounds=_env_int("HEADROOM_GATEWAY_MAX_REDRIVES", DEFAULT_MAX_REDRIVES),
        tags=tags,
        client=client,
        ccr_armed=ccr_armed,
        wire_shape=wire_shape,
        context=contextvars.copy_context(),
        history=history if ccr_armed else None,
        steering_block=steering_block,
        requested_cache_ttl=_requested_cache_ttl.get(),
        breakpoint_placed=breakpoint_placed,
        view_len=(
            len(ctx.messages)
            if ctx is not None and wire_shape == "openai_responses" and ctx.messages is not None
            else None
        ),
    )
    registry.register(turn)
    shared = getattr(proxy, "gateway_shared_turns", None)
    if shared is not None and outcome_draft is not None and obligations == [OBLIGATION_RELAY_USAGE]:
        record = {
            "outcome": encode_outcome(outcome_draft),
            "session_key": session_key,
            "session_id": session_id,
            "provider": provider,
            "model": model,
            "client": client,
            "wire_shape": wire_shape,
            **_request_labels(),
            "attribution": handler_labels(outcome_draft),
        }
        stored = shared.put(turn_id, record, ttl)
        turn.shared = stored is True
        turn.maybe_shared = stored is AMBIGUOUS
    if not turn.shared:
        pin_owner(proxy, turn)  # written before /v1/compress answers
    return turn


def pin_owner(proxy: Any, turn: PendingTurn) -> None:
    """Only the owner can answer ``turn``: pin its URL to the turn for the
    turn's remaining life, so a response half on another replica still finds
    it when the owner's advertisement has lapsed."""
    directory = getattr(proxy, "gateway_replica", None)
    if directory is not None:
        directory.pin_turn(turn.turn_id, turn.ttl_seconds + GRACE_SECONDS)


def claim_shared_turn(proxy: Any, turn: PendingTurn) -> bool | None:
    """Take a shared turn's record before booking it; ``False`` when another
    replica already took it. A record that is simply gone (it expired before
    anyone took it, as when this replica's sweep ran late) is booked here: no
    one else could have. Without the store the local copy is the only one that
    can book, so it may. When the take fails, the record is deleted instead,
    atomically keeping another replica's claim; ``None`` when Redis answers
    neither, so the caller books nothing until it can tell (the turn stays
    shared). Past the window a taken marker lives, it gives up with a WARNING,
    as for a record that is gone. A turn that only may be shared (its write's
    reply was lost) is booked whenever Redis does not show another replica's
    claim: counted when unsure, never left unbooked."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    if not (turn.shared or turn.maybe_shared) or shared is None:
        return True
    maybe = turn.maybe_shared
    turn.shared = turn.maybe_shared = False
    record = shared.take(turn.turn_id)
    if record is CLAIMED:
        # another replica is booking it, or will lose its lease
        turn.shared, turn.maybe_shared = not maybe, maybe
        return None
    if isinstance(record, dict):
        turn.claimed = True
    if record is UNAVAILABLE:
        discarded = shared.discard(turn.turn_id)
        if discarded is TAKEN:
            return False  # the take failed, but another replica's claim is there
        if not discarded:
            if maybe:
                logger.warning(
                    "gateway turn %s: Redis could not say whether another replica took "
                    "this turn, whose shared write was never confirmed; booking it here",
                    turn.turn_id,
                )
                return True
            if claim_window_open(turn.created_at, turn.ttl_seconds, time.time()):
                turn.shared = True  # still to be claimed
                return None
            logger.warning(
                "gateway turn %s: Redis could not confirm this replica's claim before "
                "any taken marker expired; not booking it, as another replica may have",
                turn.turn_id,
            )
            return False
        return True
    if (
        record is None
        and not maybe
        and not claim_window_open(turn.created_at, turn.ttl_seconds, time.time())
    ):
        logger.warning(
            "gateway turn %s: its shared record and any taken marker have expired; "
            "not booking it, as another replica may already have",
            turn.turn_id,
        )
        return False
    return record is not TAKEN


def settle_claim(proxy: Any, turn: PendingTurn) -> None:
    """After booking ``turn``: its shared claim no longer needs the record."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    if turn.claimed and shared is not None:
        turn.claimed = False
        shared.settle(turn.turn_id)


def unclaim_turn(proxy: Any, turn: PendingTurn) -> None:
    """Nothing was booked for ``turn``: any replica may claim it again."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    if turn.claimed and shared is not None:
        turn.claimed = False
        shared.unclaim(turn.turn_id)


def turn_from_shared_store(proxy: Any, turn_id: str) -> tuple[PendingTurn | None, bool]:
    """A usage-only turn another replica registered, taken from the shared
    store so this replica books it; ``None`` when there is none. The flag is
    True when Redis could not answer or another replica's claim is still
    unsettled: the relay may yet be booked, so the gateway should retry."""
    shared = getattr(proxy, "gateway_shared_turns", None)
    if shared is None:
        return None, False
    record = shared.take(turn_id)
    if not isinstance(record, dict):
        return None, record is UNAVAILABLE or record is CLAIMED
    try:
        draft = decode_outcome(record["outcome"], record.get("attribution"))
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("gateway turn %s: shared record unusable (%s)", turn_id, exc)
        shared.unclaim(turn_id)  # its owner can still book its own copy
        return None, False
    now = time.time()
    context = contextvars.Context()
    context.run(_bind_labels, record)
    return PendingTurn(
        turn_id=turn_id,
        session_key=record.get("session_key"),
        session_id=record.get("session_id"),
        provider=str(record.get("provider") or draft.provider),
        model=str(record.get("model") or draft.model),
        body={},
        ctx=None,
        obligations=[OBLIGATION_RELAY_USAGE],
        outcome_draft=draft,
        created_at=now,
        deadline=now,
        client=record.get("client"),
        wire_shape=record.get("wire_shape"),
        claimed=True,
        context=context,
    ), False


# --------------------------------------------------------------------------- #
# Response half                                                                #
# --------------------------------------------------------------------------- #


def _error(status: int, error_type: str, message: str) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=status, content={"error": {"type": error_type, "message": message}}
    )


async def apply_session_usage(
    proxy: Any, turn: PendingTurn, usage: NormalizedUsage | None
) -> tuple[int | None, bool]:
    """Feed provider-confirmed cache counts to the session tracker.

    Same rules and same locking as ``/v1/usage``: only under the session turn
    lock, on the executor, and only when the usage carries a positive cache
    signal or a genuine both-zero cold assertion. Returns
    ``(frozen_message_count, applied)``; ``(None, False)`` for a stateless
    turn or an expired session. A lock timeout is reported as not applied
    rather than raised: the turn is finishing and the gateway has nothing to
    retry with.
    """
    if turn.session_key is None:
        return None, False
    tracker: Any = proxy.session_tracker_store.peek(turn.session_key)
    shared = proxy.shared_compress_sessions
    # A replica that took over a shared turn may hold no tracker for its
    # session; with a shared store the session's state is fetched below.
    if tracker is None and shared is None:
        return None, False
    if usage is None or not usage.should_apply:
        frozen = tracker.get_frozen_message_count() if tracker is not None else None
        return frozen, False
    comp_cache = proxy._peek_compression_cache(turn.session_key)
    cache_read = usage.cache_read or 0
    cache_write = usage.cache_write or 0

    from headroom.proxy.handlers.openai import _SESSION_TURN_LOCK_TIMEOUT_SECONDS
    from headroom.proxy.helpers import COMPRESSION_TIMEOUT_SECONDS

    store = proxy.session_tracker_store

    def _frozen_now() -> int | None:
        return tracker.get_frozen_message_count() if tracker is not None else None

    def _apply() -> int | None:
        nonlocal tracker
        lock = comp_cache.session_turn_lock if comp_cache is not None else None
        if lock is not None and not lock.acquire(timeout=_SESSION_TURN_LOCK_TIMEOUT_SECONDS):
            raise TimeoutError(f"session turn lock busy for {turn.session_id!r}")
        shared_lock = ""
        try:
            if shared is not None:
                # As /v1/usage does: confirm the session's current state, shared
                # by every replica, and publish the confirmation back to it.
                shared_lock = shared.lock(
                    turn.session_key,
                    _SESSION_TURN_LOCK_TIMEOUT_SECONDS,
                    COMPRESSION_TIMEOUT_SECONDS + _SESSION_TURN_LOCK_TIMEOUT_SECONDS,
                )
                newer = shared.fetch(store, turn.session_key, tracker)
                if newer is not None:
                    # Replaces only the local tracker still in place: a replica
                    # that never compressed this session, or whose tracker was
                    # evicted meanwhile, applies and publishes without keeping a
                    # copy, so relays cannot grow its store past the tracker cap.
                    if tracker is not None:
                        store.replace(turn.session_key, tracker, newer)
                    tracker = newer
            if tracker is None:
                return None  # expired everywhere
            # Runs in a copied context, so the set stays with this call.
            _requested_cache_ttl.set(turn.requested_cache_ttl)
            last_returned = tracker.get_last_forwarded_messages()
            if not last_returned:
                return None
            tracker.update_from_response(
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                messages=last_returned,
                original_messages=tracker.get_last_original_messages(),
                cache_usage_reported=usage.cache_read is not None and usage.cache_write is not None,
            )
            if shared is not None:
                shared.publish(store, turn.session_key, tracker)
            return int(tracker.get_frozen_message_count())
        finally:
            try:
                if shared is not None:
                    shared.unlock(turn.session_key, shared_lock)
            finally:
                if lock is not None:
                    lock.release()

    try:
        frozen = await proxy._run_compression_in_executor(
            _apply, timeout=COMPRESSION_TIMEOUT_SECONDS
        )
    except TimeoutError:
        logger.warning(
            "gateway turn %s: session %r busy; usage relay not applied",
            turn.turn_id,
            turn.session_id,
        )
        return _frozen_now(), False
    if frozen is None:
        return _frozen_now(), False
    return frozen, True


def complete_outcome(
    draft: RequestOutcome,
    usage: NormalizedUsage | None,
    *,
    status: int,
    latency_ms: float | None,
) -> RequestOutcome:
    """Fill the response-side fields of a deferred outcome draft.

    Only fields ``RequestOutcome`` already carries: billed input lands in
    ``provider_input_tokens`` (never ``optimized_tokens`` — different
    tokenizer scale), output and the two cache counters as reported, provider
    status so a 5xx is funnelled as a failure, and the gateway's provider
    latency added to the compress-side wall clock.

    ``provider_input_tokens`` is the WHOLE billed prompt, cached part included,
    matching what the direct Anthropic handler records. Anthropic's
    ``input_tokens`` counts only the uncached remainder, so on that shape the
    cache counters are added back; every other shape already contains them, so
    the cached part is subtracted to get ``uncached_input_tokens``.
    Recording only the uncached sliver here left every ratio built on the input
    counter (notably ``/stats`` ``tokens.savings_percent``) dividing savings by
    a denominator tens of times too small on cache-heavy agent traffic.
    """
    usage = usage or NormalizedUsage()
    cache_read = usage.cache_read or 0
    cache_write = usage.cache_write or 0
    reported_input = usage.input_tokens or 0
    if usage.input_includes_cache:
        billed_input = reported_input
        uncached_input = max(reported_input - cache_read - cache_write, 0)
    else:
        billed_input = reported_input + cache_read + cache_write
        uncached_input = reported_input
    return dataclasses.replace(
        draft,
        output_tokens=usage.output_tokens or 0,
        provider_input_tokens=billed_input,
        provider_input_reported=usage.input_tokens is not None,
        uncached_input_tokens=uncached_input,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        status_code=status,
        total_latency_ms=draft.total_latency_ms + float(latency_ms or 0.0),
    )


def _emit_response_received(proxy: Any, turn: PendingTurn, response: Any, status: int) -> None:
    pipeline = getattr(proxy, "pipeline_extensions", None)
    if pipeline is None or not getattr(pipeline, "enabled", False):
        return
    try:
        from headroom.pipeline import PipelineStage

        pipeline.emit(
            PipelineStage.RESPONSE_RECEIVED,
            operation="gateway.turn",
            request_id=(turn.outcome_draft.request_id if turn.outcome_draft else turn.turn_id),
            provider=provider_for_model(turn.model),
            model=turn.model,
            response=response,
            metadata={
                "path": "/v1/compress/response",
                "stream": False,
                "status_code": status,
                "turn_id": turn.turn_id,
                "rounds": turn.rounds,
            },
        )
    except Exception:  # telemetry must never break a response
        logger.debug("RESPONSE_RECEIVED emit failed", exc_info=True)


def _redrive_payload(turn: PendingTurn, step: Step) -> dict[str, Any]:
    """The ``redrive`` answer for ``step``; also what a stale retry gets again.

    Mirrors ``_hook_call_model`` on the proxy path: the hook's message list plus
    its (possibly reloaded) tools, everything else exactly as the gateway sent.
    """
    redrive_body = dict(turn.body)
    if turn.responses_shape:
        # `turn.body` is the provider body: a Responses turn's transcript lives
        # in `input`, and writing `messages` beside it -- even a null one --
        # hands the gateway the shape the provider rejects. Fold the hook's
        # messages back the way the request half did, and when a step carries
        # none, leave the transcript exactly as it is.
        if step.messages is not None:
            from headroom.proxy.gateway_responses import append_input, continuation_items
            from headroom.proxy.gateway_responses import apply_view as apply_responses_view
            from headroom.proxy.gateway_responses import build_view as build_responses_view

            # The hook saw a view of the pre-shaping body: when shaping created
            # the instructions slot, that view has no slot for it. (Blank client
            # instructions did get one, so the view's length decides.) Anything
            # after those slots is a continuation the hook appended.
            hook_len = turn.view_len if turn.view_len is not None else len(step.messages)
            base = redrive_body
            if (
                turn.steering_block is not None
                and redrive_body.get("instructions") == turn.steering_block
            ):
                unshaped = {k: v for k, v in redrive_body.items() if k != "instructions"}
                if len(build_responses_view(unshaped).slots) == hook_len:
                    base = unshaped
            slots = len(build_responses_view(base).slots)
            appended = (
                continuation_items(step.messages[slots:]) if len(step.messages) >= slots else None
            )
            if appended is None:
                logger.warning(
                    "gateway turn %s: re-drive view did not map back; sending the original input",
                    turn.turn_id,
                )
            else:
                redrive_body, applied = apply_responses_view(base, step.messages[:slots])
                if not applied and not view_maps_back(base, step.messages[:slots]):
                    logger.warning(
                        "gateway turn %s: re-drive view did not map back; "
                        "sending the original input",
                        turn.turn_id,
                    )
                if appended:
                    redrive_body = append_input(redrive_body, appended)
            # The view's instructions slot predates output shaping: put the
            # block back on whatever instructions the hook left, or this round
            # busts the prefix the provider just cached.
            from headroom.proxy.output_steering import with_responses_steering

            instructions = with_responses_steering(
                redrive_body.get("instructions"), turn.steering_block
            )
            if instructions is not None:
                redrive_body["instructions"] = instructions
    else:
        # The hook's view predates output shaping: put back the steering block
        # the provider already has cached, or this round busts the prefix.
        from headroom.proxy.output_steering import with_openai_chat_steering

        redrive_body["messages"] = with_openai_chat_steering(step.messages, turn.steering_block)
        if turn.breakpoint_placed:
            place_unmarked_breakpoint(redrive_body, step.messages)
    if step.tools is not None and turn.responses_shape:
        set_responses_tools(redrive_body, step.tools)
    elif step.tools is not None:
        redrive_body["tools"] = step.tools
    return {
        "action": "redrive",
        "turn_id": turn.turn_id,
        "request": redrive_body,
        "round": turn.rounds,
    }


def _usage_in_shape(existing: dict[str, Any], billed: NormalizedUsage) -> dict[str, Any]:
    """Overwrite ``existing`` usage counters with ``billed``, keeping its shape.

    An OpenAI chat usage block (``prompt_tokens``) gets chat keys; anything
    else gets Anthropic keys. Counters the provider never reported stay out.
    """
    out = dict(existing)
    if "prompt_tokens" in existing or "completion_tokens" in existing:
        if billed.input_tokens is not None:
            out["prompt_tokens"] = billed.input_tokens
        if billed.output_tokens is not None:
            out["completion_tokens"] = billed.output_tokens
        if billed.input_tokens is not None or billed.output_tokens is not None:
            out["total_tokens"] = (billed.input_tokens or 0) + (billed.output_tokens or 0)
        if billed.cache_read is not None:
            details = existing.get("prompt_tokens_details")
            out["prompt_tokens_details"] = {
                **(details if isinstance(details, dict) else {}),
                "cached_tokens": billed.cache_read,
            }
        return out
    out.update(billed.as_anthropic())
    return out


async def handle_compress_response(proxy: Any, request: Any) -> Any:
    """``POST /v1/compress/response`` — finish or re-drive a pending turn."""
    from fastapi.responses import JSONResponse

    from headroom.ccr.context_mode import save_from_history, written_ids
    from headroom.proxy.helpers import _read_request_json, invalid_request_body_message

    try:
        body = await _read_request_json(request)
    except Exception as exc:
        return _error(400, "invalid_request", invalid_request_body_message(exc))

    turn_id = body.get("turn_id")
    if not isinstance(turn_id, str) or not turn_id.strip() or len(turn_id) > 128:
        return _error(400, "invalid_request", "Missing or invalid turn_id.")

    status = body.get("status", 200)
    if status is None:
        status = 200
    if isinstance(status, bool) or not isinstance(status, int) or not (100 <= status <= 599):
        return _error(400, "invalid_request", "status must be an HTTP status code.")
    latency_ms = body.get("latency_ms")
    if latency_ms is not None and (
        isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float)) or latency_ms < 0
    ):
        return _error(400, "invalid_request", "latency_ms must be a non-negative number.")
    raw_usage = body.get("usage")
    if raw_usage is not None and not isinstance(raw_usage, dict):
        return _error(400, "invalid_request", "usage must be an object when present.")
    response = body.get("response")
    if response is not None and not isinstance(response, dict):
        return _error(400, "invalid_request", "response must be an object when present.")
    # Validate the usage before touching the turn: a bad relay must not leave
    # a half-driven coroutine behind.
    usage: NormalizedUsage | None = None
    if raw_usage is not None:
        try:
            usage = normalize_usage(raw_usage)
        except GatewayRequestError as e:
            return _error(400, "invalid_request", e.message)

    round_no = body.get("round")
    if round_no is not None and (
        isinstance(round_no, bool) or not isinstance(round_no, int) or round_no < 0
    ):
        return _error(400, "invalid_request", "round must be a non-negative integer.")

    registry = getattr(proxy, "gateway_turns", None)
    turn: PendingTurn | None = registry.get(turn_id) if registry is not None else None
    claim_unsettled = False
    if turn is None and round_no in (None, 0):
        # A usage-only turn registered on another replica (no affinity). Taken
        # only once nothing below can reject the call, or the turn is lost.
        turn, claim_unsettled = turn_from_shared_store(proxy, turn_id)
    if turn is None:
        # Rows a shut-down replica left of this turn. The relay goes on below:
        # they may be the expiry's, with this relay's usage still to be booked.
        left_booked, left_unsettled = await _shielded(book_left_over(proxy, turn_id))
        if left_unsettled:
            # The usage below may replace an estimate among them: rows first.
            return _error(
                503,
                "shared_store_unavailable",
                f"Turn {turn_id!r} is still being booked by another replica; retry the same relay.",
            )
        # A re-drive turn parked on its owner (turn_id names it).
        forwarded, reason = await forward_to_owner(proxy, request, turn_id, body)
        tombstone, consumed, late_unsettled = (
            dig_up_turn(proxy, turn_id, round_no) if forwarded is None else (None, False, False)
        )
        if tombstone is not None and not consumed:
            # Not this turn's pending round: the correction stays for it.
            return _error(
                400,
                "round_out_of_sequence",
                f"Turn {turn_id!r} expired waiting for round {tombstone.get('round')}, "
                f"got {round_no}.",
            )
        if tombstone is not None:
            return await book_claimed_late_relay(
                proxy, turn_id, tombstone, usage, status=status, latency_ms=latency_ms
            )
        if reason is not None and not left_booked:
            # Another replica's turn that nobody answers: its usage is lost.
            logger.warning(
                "gateway turn %s: answering unknown_turn, no shared record here; owner "
                "replica %s: %s",
                turn_id,
                owner_of(turn_id),
                reason,
            )
        if forwarded is not None and not (left_booked and forwarded.status_code == 404):
            return forwarded
        if claim_unsettled or late_unsettled:
            # The shared record may be claimed with nobody booking it yet (a
            # claim whose reply was lost): a retry recovers or takes it over.
            return _error(
                503,
                "shared_store_unavailable",
                f"Turn {turn_id!r} cannot be confirmed as booked yet; retry the same relay.",
            )
        if left_booked:  # and nothing else is owed for the turn
            return _late_answer(turn_id, usage)
        return _error(
            404,
            "unknown_turn",
            f"No pending turn {turn_id!r} (never registered, already finished, or expired).",
        )
    # A failed provider call has nothing to re-drive: its status (and usage,
    # if any) closes the turn. Only a successful response must carry the body.
    if OBLIGATION_REDRIVE in turn.obligations and response is None and 200 <= status < 300:
        return _error(
            400,
            "missing_response",
            "This turn carries the 'redrive' obligation; the provider response is required.",
        )
    if turn.in_flight:
        return _error(409, "turn_busy", f"Turn {turn_id!r} is already being driven.")

    # `round` makes the half idempotent. It names which provider call this
    # response answers: 0 is the original forward, n is the n-th re-drive
    # (the `round` this endpoint returned). Without it a gateway whose socket
    # dropped after we answered "redrive" would re-post round 0 and the parked
    # hook would take it as the answer to a re-drive the gateway never sent —
    # and the usage below would bill that response twice. (Validated above.)
    if round_no is not None and round_no != turn.rounds:
        if round_no > turn.rounds:
            return _error(
                400,
                "round_out_of_sequence",
                f"Turn {turn_id!r} is waiting for round {turn.rounds}, got {round_no}.",
            )
        # A stale retry: repeat the last answer without consuming anything.
        last = turn.runner.last_step if turn.runner is not None else None
        if last is not None and last.is_redrive:
            return JSONResponse(_redrive_payload(turn, last))
        return _error(
            409,
            "round_already_answered",
            f"Round {round_no} of turn {turn_id!r} was already answered.",
        )

    claimed = claim_shared_turn(proxy, turn)
    if claimed is None:
        return _error(
            503,
            "shared_store_unavailable",
            f"Turn {turn_id!r} cannot be confirmed as unbooked while Redis is unavailable; "
            "retry the same relay.",
        )
    if not claimed:
        if registry is not None:
            registry.pop(turn_id)
        if (await _shielded(book_left_over(proxy, turn_id)))[0]:
            return _late_answer(turn_id, usage)
        return _error(
            404, "unknown_turn", f"Turn {turn_id!r} was already finished on another replica."
        )
    # What this relay adds, so a hand-back below can take it out again.
    turn.interrupted = None  # this relay's usage replaces an interrupted one's
    held_usage = (turn.usage, turn.billed, len(turn.call_usages))
    held_rounds = turn.rounds
    redriven = booking = False
    turn.in_flight = True
    try:
        if turn.history and (written := written_ids(response)):
            await asyncio.to_thread(save_from_history, turn.history, written)
        if usage is not None and not turn.booked:
            turn.usage = usage if turn.usage is None else turn.usage.merged_with(usage)
            turn.billed = usage if turn.billed is None else turn.billed.summed_with(usage)
            if status < 400:  # a failed call is not billed
                turn.call_usages.append(usage)

        step: Step | None = None
        if turn.hooks_armed and turn.ctx is not None:
            runner = turn.runner
            try:
                if runner is None:
                    if status == 200 and isinstance(response, dict):
                        runner = turn.runner = SuspendedHookRunner(
                            turn.ctx, run=make_response_runner(proxy, turn)
                        )
                        step = await runner.start(response)
                elif runner.state == "awaiting_redrive":
                    step = await runner.resume(response)  # type: ignore[arg-type]
                else:
                    # A repeated call after the hooks finished (gateway retry):
                    # answer the same thing again rather than re-running.
                    step = runner.last_step
            except Exception:
                # A failure to start/resume ends the turn with the gateway's
                # own response; hooks are best-effort by contract.
                logger.exception("gateway turn %s: hook driver failed", turn_id)
                if runner is not None:
                    await runner.cancel()
                step = Step("done", response=None)

        if step is not None and step.is_redrive and turn.evicted:
            # No registry holds the turn, so the next round could not resume
            # the hook: finish with the response the gateway already has.
            logger.warning(
                "gateway turn %s: evicted while its hook ran; returning latest response", turn_id
            )
            if turn.runner is not None:
                await turn.runner.cancel()
            step = Step("done", response=None)
        if step is not None and step.is_redrive:
            turn.rounds += 1
            if turn.rounds > turn.max_rounds:
                logger.warning(
                    "gateway turn %s: hit max re-drive rounds (%d); returning latest response",
                    turn_id,
                    turn.max_rounds,
                )
                if turn.runner is not None:
                    await turn.runner.cancel()
                step = Step("done", response=None)
            else:
                redriven = True  # this round is answered: its usage stays
                # Refresh the deadline: the gateway is actively working the
                # turn. The owner's URL pin must last as long.
                turn.deadline = time.time() + turn.ttl_seconds
                pin_owner(proxy, turn)
                if registry is not None:
                    registry.recharge(turn, _held_bytes(turn))
                return JSONResponse(_redrive_payload(turn, step))

        final_response = step.response if step is not None else None
        frozen, applied = await apply_session_usage(proxy, turn, turn.usage)
        if turn.outcome_draft is not None:
            bookings = turn_bookings(turn, turn.outcome_draft, status=status, latency_ms=latency_ms)
            turn.outcome_draft = None
            turn.booked = booking = True
            # This is the response half's request; book the turn's own labels.
            own = turn.context.copy() if turn.context else None
            await _shielded(book_turn(proxy, turn, bookings), context=own)
        _emit_response_received(
            proxy, turn, final_response if final_response is not None else response, status
        )
        if registry is not None:
            registry.pop(turn_id)
        billed = turn.billed.as_anthropic() if turn.billed is not None else None
        # After a re-drive the answer is either the hook's replacement or, when
        # the hook handed back the latest provider response (``response: null``),
        # the response the gateway posted on this call. Either way the client made
        # one call, so its response reports what the provider billed for all of
        # it, the way a server-side tool loop does, in the response's own usage
        # shape. A turn with no re-drive keeps ``response: null``: the gateway's
        # held response already carries the whole bill.
        answer = final_response if final_response is not None else response
        if (
            turn.rounds > 0
            and billed
            and turn.billed is not None
            and isinstance(answer, dict)
            and isinstance(answer.get("usage"), dict)
        ):
            final_response = {
                **answer,
                "usage": _usage_in_shape(answer["usage"], turn.billed),
            }
        return JSONResponse(
            {
                "action": "done",
                "turn_id": turn_id,
                "response": final_response,
                "frozen_message_count": frozen,
                "usage_applied": applied,
                "rounds": turn.rounds,
                # Every counter summed across rounds, Anthropic keys.
                "billed_usage": billed,
            }
        )
    finally:
        if not booking:  # else book_turn ends the claim and in_flight
            turn.in_flight = False
            if turn.outcome_draft is not None and not redriven:
                # Stopped (cancelled or failed) before booking began: forget
                # what this relay added, as the retry adds it again, but keep
                # it for the expiry in case no retry comes.
                calls = held_usage[2]
                turn.interrupted = (turn.usage, turn.billed, turn.call_usages[calls:])
                turn.usage, turn.billed = held_usage[0], held_usage[1]
                del turn.call_usages[calls:]
                turn.rounds = held_rounds
                if turn.claimed:
                    # Hand the claim back so a retry on any replica books the
                    # usage; a retained copy asks Redis again before it books.
                    turn.shared = True
                    unclaim_turn(proxy, turn)
            if turn.evicted:  # no registry will expire it
                on_turn_expired(proxy, turn)
