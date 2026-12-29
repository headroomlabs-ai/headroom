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
import copy
import dataclasses
import json
import logging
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
from headroom.proxy.gateway_native import VIEW_MARKER as GATEWAY_NATIVE_VIEW_MARKER
from headroom.proxy.gateway_native import native_shape, view_shape
from headroom.proxy.gateway_responses import VIEW_MARKER as GATEWAY_RESPONSES_VIEW_MARKER
from headroom.proxy.gateway_responses import carries_view, is_responses_body
from headroom.proxy.outcome import RequestOutcome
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
        GATEWAY_NATIVE_VIEW_MARKER,
    }
)

OBLIGATION_REDRIVE = "redrive"
OBLIGATION_RELAY_USAGE = "relay_usage"

ANTHROPIC_BETA_HEADER = "anthropic-beta"
# Request headers the gateway may hand over; every other name is ignored.
GATEWAY_REQUEST_HEADERS: frozenset[str] = frozenset({ANTHROPIC_BETA_HEADER})

DEFAULT_TURN_TTL_SECONDS = 120.0
DEFAULT_MAX_PENDING_TURNS = 10_000
GATEWAY_PENDING_MAX_MB_ENV = "HEADROOM_GATEWAY_PENDING_MAX_MB"
DEFAULT_GATEWAY_PENDING_MAX_MB = 256
DEFAULT_MAX_REDRIVES = 8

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
    # Client request headers the gateway forwarded (lowercase name -> value),
    # only the ones Headroom merges into the ``headers`` it hands back
    # (``anthropic-beta`` today). Never forwarded anywhere by Headroom.
    request_headers: dict[str, str] = field(default_factory=dict)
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
    return GatewayCapabilities(**values)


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
    # A second response-half call while one is being driven would race the
    # parked coroutine; the handler answers 409 instead.
    in_flight: bool = False
    # config.mode="ccr" with markers inserted and re-drive allowed: the
    # response half answers headroom_retrieve calls itself (see arm_ccr_redrive).
    ccr_armed: bool = False
    # The wire shape this turn arrived in, when it is not the one `provider`
    # implies: "openai_responses" for a Codex body. Deliberately separate from
    # `provider`, the chat-level wire shape (see `provider_for_body`), which
    # wants "openai" for a Responses turn while the tool-call shape and the
    # re-drive body want "openai_responses".
    wire_shape: str | None = None
    # The client's original /v1/compress body, held only for this turn:
    # headroom_retrieve is answered from it before the CCR store.
    history: Any = None
    # Approximate bytes of ``body``, set by the registry for its byte budget.
    size_bytes: int = 0
    # The exact steering block output shaping placed on this OpenAI chat body;
    # a chat re-drive puts back exactly this. None: shaping placed none.
    steering_block: str | None = None
    # Whether the client's original /v1/compress request carried any 1h
    # cache_control marker; re-drive bodies validate Anthropic TTL ordering
    # against this original lane just like GatewayTurn.finish does.
    client_uses_1h: bool = False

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
        self._on_expire = on_expire
        self._clock = clock
        self._turns: OrderedDict[str, PendingTurn] = OrderedDict()
        self._lock = threading.Lock()
        self._expired = 0
        self._evicted = 0
        # Outcome drafts whose expiry ran with no event loop to record them
        # on; flushed by the next expiry that does (see on_turn_expired).
        self.orphaned_outcomes: list[RequestOutcome] = []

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
            fits_beside_in_flight = in_flight_bytes + turn.size_bytes <= self.max_bytes
            # A body larger than the whole budget does not empty the registry.
            limit_bytes = 0 < turn.size_bytes <= self.max_bytes
            while self._turns:
                over_count = len(self._turns) >= self.max_entries
                counted = self._bytes if fits_beside_in_flight else self._bytes - in_flight_bytes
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
            turn = self._turns.get(turn_id)
        self._notify(dropped)
        return turn

    def pop(self, turn_id: str) -> PendingTurn | None:
        with self._lock:
            turn = self._turns.pop(turn_id, None)
            if turn is not None:
                self._bytes -= turn.size_bytes
            return turn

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
        return expired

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
                "expired": self._expired,
                "evicted": self._evicted,
                "ttl_seconds": self.ttl_seconds,
                "max_entries": self.max_entries,
                "bytes": self._bytes,
                "max_bytes": self.max_bytes,
            }

    def memory_stats(self) -> ComponentStats:
        """Entry count and approximate bytes for ``/debug/memory``."""
        from headroom.memory.tracker import ComponentStats

        with self._lock:
            return ComponentStats(
                name="gateway_pending_turns",
                entry_count=len(self._turns),
                size_bytes=self._bytes,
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


def _spawn(coro: Any) -> asyncio.Task[Any] | None:
    """Schedule bookkeeping on the running loop; ``None`` when there is none."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        coro.close()
        return None
    task = loop.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task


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
    registry = getattr(proxy, "gateway_turns", None)
    orphans: list[RequestOutcome] | None = getattr(registry, "orphaned_outcomes", None)

    if turn.runner is not None:
        _spawn(turn.runner.cancel())

    draft = turn.outcome_draft
    turn.outcome_draft = None
    to_record: list[RequestOutcome] = []
    if orphans:
        to_record.extend(orphans)
        orphans.clear()
    if draft is not None:
        to_record.append(draft)
    for outcome in to_record:
        if _spawn(proxy._record_request_outcome(outcome)) is None:
            if orphans is not None:
                orphans.append(outcome)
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


# Emitted when a turn hook (the tool-search extension's native tier) deferred
# tool schemas: it writes core's ``tool_search_deferred_*`` tags and the label
# is derived from them here, so /stats, the outcome and the response half see
# exactly what the chat path's built-in deferral produces.
NATIVE_DEFERRAL_LABEL = "tool_search:native_deferral"
TOOL_SEARCH_REPAIR_LABEL = "router:tool_search_repair"


def repair_tool_search_history(
    messages: list[dict[str, Any]], tools: Any, *, provider: str
) -> tuple[list[dict[str, Any]], int]:
    """Tool-search history repair (chat-handler parity, request-only).

    Once a turn deferred, the client's transcript carries Anthropic's
    ``server_tool_use`` / ``tool_search_tool_result`` blocks for good, and
    upstream validates every ``tool_reference`` in them against THIS request's
    tools. A side request with a different, smaller tools array (Claude Code's
    Stop-hook evaluator, ``/compact``) would 400 — so, as on the chat path,
    the blocks the outbound tools cannot support are dropped. Deterministic
    (same request -> same output), and it must be the LAST stage that can
    invalidate a reference: after deferral and after the hooks.
    """
    if provider != "anthropic":
        return messages, 0
    from headroom.proxy.helpers import strip_unsupported_tool_search_blocks

    repaired, stripped = strip_unsupported_tool_search_blocks(messages, tools)
    if not stripped:
        return messages, 0
    return repaired, int(stripped)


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
        tool_choice: Any = None,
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
        self.tool_choice = tool_choice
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

    def run(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        transforms: list[str] = []
        headers: dict[str, str] = {}
        messages_rewritten = False
        tools, tool_transforms = compact_gateway_tools(self.tools)
        transforms.extend(tool_transforms)

        ctx: TurnContext | None = None
        redrive_armed = False
        hooks = registered_turn_hooks()
        count_messages: Callable[[list[dict[str, Any]]], int] | None = None
        count_tools: Callable[[Any], int] | None = None
        try:
            tokenizer = self._get_tokenizer()
            count_messages = tokenizer.count_messages
            count_tools = _count_tools_with(tokenizer)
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
            tool_choice=self.tool_choice,
        )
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
            run_request_hooks(ctx, stream_safe_only=not self.caps.redrive_allowed)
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
            # Provider headers the hooks asked for become the contract's
            # ``headers`` object; the gateway sets them on the provider call.
            headers = merge_provider_headers(self.caps.request_headers, ctx.provider_headers)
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
                getattr(h, "on_response", None) is not None and not getattr(h, "stream_safe", False)
                for h in hooks
            )

        # History repair last: nothing past this point may change the tools
        # the references are validated against (CCR injection only adds).
        try:
            messages, stripped = repair_tool_search_history(messages, tools, provider=self.provider)
            if stripped:
                transforms.append(f"{TOOL_SEARCH_REPAIR_LABEL}:{stripped}blocks")
                messages_rewritten = True
                ctx.messages = messages
        except Exception:
            logger.exception("gateway turn: tool-search history repair failed; messages unchanged")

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
        return await run_response_hooks(ctx, current, call_model)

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
        if not applied and messages:
            # The transcript goes out as it arrived while the answer's
            # `tokens_after` says otherwise, so say so once rather than let a
            # gateway quietly report a saving that was not taken.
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
    ``system``; OpenAI chat bodies to the last system/developer message.

    The (arm, stratum) label always goes on ``transforms`` when the shaper is
    enabled — treatment or control — because that label is what the outcome
    funnel (``record_from_labels`` / ``estimate_request_savings``) reads to
    turn the relayed ``output_tokens`` into output savings. The steering block
    is byte-stable per level, so turn N+1 reproduces turn N's prefix.

    Mutates ``provider_body`` in place on copies of the fields it writes, so a
    session snapshot taken before this call (``record_returned``) never sees
    the steering block: the client resends its own system prompt every turn
    and the block is re-appended deterministically. Never raises.

    Returns the steering block placed on an OpenAI chat body, which a chat
    re-drive must put back exactly (see ``PendingTurn.steering_block``);
    None when none was placed or the body is Anthropic's, whose ``system``
    a re-drive sends unchanged.
    """
    try:
        from headroom.proxy.output_savings import (
            assign_arm,
            conversation_key_from_body,
            stratum_key,
            stratum_label,
        )
        from headroom.proxy.output_shaper import (
            OutputShaperSettings,
            classify_turn,
            output_holdout_fraction,
            resolve_verbosity_level,
            shape_openai_chat_request,
            shape_request,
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
        arm = assign_arm(conversation_key_from_body(provider_body), output_holdout_fraction())
        messages = provider_body.get("messages")
        turn_kind = classify_turn(messages if isinstance(messages, list) else []).value
        stratum = stratum_key(
            turn_kind=turn_kind,
            input_tokens=int(input_tokens or 0),
            model=model_name,
            has_tools=bool(provider_body.get("tools")),
        )
        transforms.append(stratum_label(arm, stratum))
        if arm != "treatment":
            return None
        level, _src = resolve_verbosity_level(settings)

        block = None
        if provider == "anthropic":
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
    history: Any = None,
    steering_block: str | None = None,
    client_uses_1h: bool = False,
) -> PendingTurn | None:
    """Register the turn when there is something to wait for; ``None`` otherwise."""
    registry = getattr(proxy, "gateway_turns", None)
    if registry is None or not obligations:
        return None
    now = time.time()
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
        deadline=now + registry.ttl_seconds,
        max_rounds=_env_int("HEADROOM_GATEWAY_MAX_REDRIVES", DEFAULT_MAX_REDRIVES),
        tags=tags,
        client=client,
        ccr_armed=ccr_armed,
        wire_shape=wire_shape,
        history=history if ccr_armed else None,
        steering_block=steering_block,
        client_uses_1h=client_uses_1h,
    )
    registry.register(turn)
    return turn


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
    tracker = proxy.session_tracker_store.peek(turn.session_key)
    if tracker is None:
        return None, False
    if usage is None or not usage.should_apply:
        return tracker.get_frozen_message_count(), False
    comp_cache = proxy._peek_compression_cache(turn.session_key)
    cache_read = usage.cache_read or 0
    cache_write = usage.cache_write or 0

    from headroom.proxy.handlers.openai import _SESSION_TURN_LOCK_TIMEOUT_SECONDS
    from headroom.proxy.helpers import COMPRESSION_TIMEOUT_SECONDS

    def _apply() -> int | None:
        lock = comp_cache.session_turn_lock if comp_cache is not None else None
        if lock is not None and not lock.acquire(timeout=_SESSION_TURN_LOCK_TIMEOUT_SECONDS):
            raise TimeoutError(f"session turn lock busy for {turn.session_id!r}")
        try:
            last_returned = tracker.get_last_forwarded_messages()
            if not last_returned:
                return None
            tracker.update_from_response(
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
                messages=last_returned,
                original_messages=tracker.get_last_original_messages(),
            )
            return int(tracker.get_frozen_message_count())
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
        return tracker.get_frozen_message_count(), False
    if frozen is None:
        return tracker.get_frozen_message_count(), False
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
            from headroom.proxy.gateway_responses import apply_view as apply_responses_view

            redrive_body, applied = apply_responses_view(redrive_body, step.messages)
            if not applied and step.messages:
                logger.warning(
                    "gateway turn %s: re-drive view did not map back; sending the original input",
                    turn.turn_id,
                )
    else:
        # The hook's view predates output shaping: put back the steering block
        # the provider already has cached, or this round busts the prefix.
        from headroom.proxy.output_steering import with_openai_chat_steering

        redrive_body["messages"] = with_openai_chat_steering(step.messages, turn.steering_block)
    if step.tools is not None:
        redrive_body["tools"] = step.tools
    if not turn.responses_shape and "anthropic" in (
        turn.provider,
        provider_for_model(turn.model),
    ):
        # Last stop before a re-drive body leaves: CCR retrieval or a response
        # hook may restore/reload tools or append messages whose cache_control
        # markers exceed Anthropic's budget or put a 5m breakpoint before a 1h
        # one. Mirror GatewayTurn.finish using the client's original TTL lane.
        from headroom.proxy.helpers import (
            enforce_cache_breakpoint_budget,
            enforce_cache_control_ttl_order,
        )

        system, guarded, tools, budget = enforce_cache_breakpoint_budget(
            redrive_body.get("system"),
            redrive_body.get("messages"),
            redrive_body.get("tools"),
            client_messages=None,
            request_id=turn.turn_id,
        )
        if budget["repaired"]:
            if redrive_body.get("system") is not None:
                redrive_body["system"] = system
            if redrive_body.get("messages") is not None:
                redrive_body["messages"] = guarded
            if redrive_body.get("tools") is not None:
                redrive_body["tools"] = tools

        ttl_system, ttl_messages, ttl_tools, ttl_stats = enforce_cache_control_ttl_order(
            redrive_body.get("system"),
            redrive_body.get("messages"),
            redrive_body.get("tools"),
            client_uses_1h=turn.client_uses_1h,
            request_id=turn.turn_id,
        )
        if ttl_stats["violation"]:
            if redrive_body.get("system") is not None:
                redrive_body["system"] = ttl_system
            if redrive_body.get("messages") is not None:
                redrive_body["messages"] = ttl_messages
            if redrive_body.get("tools") is not None:
                redrive_body["tools"] = ttl_tools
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

    registry = getattr(proxy, "gateway_turns", None)
    turn = registry.get(turn_id) if registry is not None else None
    if turn is None:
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
    # and the usage below would bill that response twice.
    round_no = body.get("round")
    if round_no is not None and (
        isinstance(round_no, bool) or not isinstance(round_no, int) or round_no < 0
    ):
        return _error(400, "invalid_request", "round must be a non-negative integer.")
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

    turn.in_flight = True
    try:
        if usage is not None:
            turn.usage = usage if turn.usage is None else turn.usage.merged_with(usage)
            turn.billed = usage if turn.billed is None else turn.billed.summed_with(usage)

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
                # Refresh the deadline: the gateway is actively working the turn.
                turn.deadline = time.time() + (registry.ttl_seconds if registry else 0)
                if registry is not None:
                    registry.recharge(turn, _held_bytes(turn))
                return JSONResponse(_redrive_payload(turn, step))

        final_response = step.response if step is not None else None
        frozen, applied = await apply_session_usage(proxy, turn, turn.usage)
        if turn.outcome_draft is not None:
            outcome = complete_outcome(
                turn.outcome_draft,
                turn.billed or turn.usage,
                status=status,
                latency_ms=latency_ms,
            )
            turn.outcome_draft = None
            await proxy._record_request_outcome(outcome)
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
        turn.in_flight = False
