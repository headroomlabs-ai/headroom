"""Turn hooks — observe and optionally re-drive a single model turn.

A *turn hook* wraps the proxy's buffered upstream call: it sees the outbound
request and the model's response, and may call the model again (via
``call_model``) to return a *replacement* response — transparently to the client.
That covers a range of turn-level behaviors an extension might want: resolving an
injected tool call, enforcing a guardrail, retrying on a bad response, serving a
cached answer, or running a small model→proxy→model loop before handing back the
final answer.

Hooks are registered by opt-in proxy extensions (``proxy/extensions.py``). This
module is **inert unless a hook is registered**: the runner helpers return their
input unchanged, so with no hooks the proxy behaves exactly as if this module did
not exist. Hooks must never raise — a failing hook is logged and skipped so it
cannot take the proxy down.

Stability: the ``TurnHook`` protocol and the registry/runner functions are part
of the extension surface (see ``proxy/extensions.py``); signature changes follow
the same deprecation policy.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from headroom.log_safety import describe_exception
from headroom.proxy.tool_schema_savings_policy import (
    HOOK_TOOL_DETAIL,
    deferred_booking,
    hook_tool_counts,
    loading_history,
    reconcile_deferred_tokens,
    tools_before_hook,
)
from headroom.tokenizers.base import hook_token_counts

log = logging.getLogger(__name__)

# Re-drive the model with a message list; returns the provider's response JSON.
# The exact message/response shapes are provider-native (Anthropic / OpenAI /
# Google), matching whatever the surrounding handler already works with.
CallModel = Callable[[list[dict[str, Any]]], Awaitable[dict[str, Any]]]


def conversation_from(namespace: str, client_id: object) -> str | None:
    """``TurnContext.conversation`` for a client-supplied id: a sha256 of
    ``namespace`` and the id, so hooks get a stable opaque key and two sources
    can never alias; ``None`` when there is no id."""
    if not isinstance(client_id, str) or not client_id:
        return None
    return hashlib.sha256(f"{namespace}\0{client_id}".encode("utf-8", "ignore")).hexdigest()


@dataclass
class TurnContext:
    """The request side of one model turn, as the proxy forwards it upstream.

    ``tools`` and ``messages`` are the live objects the handler is about to send
    (or just sent); a hook's ``on_request`` may mutate them in place.
    """

    provider: str  # the wire shape, not the model's vendor: "anthropic" | "openai" | ...
    model: str
    messages: list[dict[str, Any]]
    tools: Any = None  # provider-native tools value (list, or None)
    config: Any = None
    # The handler's live request tags and provider-native counters let the hook
    # runner attribute savings with the exact same tokenizer as the canonical
    # RequestOutcome. Optional defaults preserve the public extension API.
    tags: dict[str, Any] = field(default_factory=dict)
    count_messages: Callable[[list[dict[str, Any]]], int] | None = None
    count_tools: Callable[[Any], int] | None = None
    # Outbound headers a request hook wants on the provider request, name ->
    # value. The handler merges them through :func:`merge_provider_headers`:
    # only allow-listed names are honoured, and ``anthropic-beta`` is merged as
    # a token set behind the client's own value rather than overwritten. On the
    # gateway contract the merged map is the response's ``headers`` object.
    provider_headers: dict[str, str] = field(default_factory=dict)
    # A translating backend drops ``defer_loading`` and bills every tool, so the
    # history does not say which are billed.
    deferred_tools_billed: bool = False
    # The request's system prompt: Anthropic's top-level ``system`` (a string or
    # ``text`` blocks), or on the proxy's Responses path ``instructions`` or a
    # leading system or developer input item (``input_text`` blocks); ``None``
    # elsewhere. A hook may rewrite it in place or replace it; the handler forwards
    # the result, and the hook runner books its token delta with the message and
    # tool deltas. Anthropic's response hooks see it as the request hooks left it,
    # which may or may not include the output shaper's later steering block; on
    # Responses they see ``None``. It comes before the messages in the cache key: a
    # rewrite that differs between turns of a conversation busts the whole message
    # prefix, so it must be deterministic.
    system: Any = None
    # An opaque key, stable for one client conversation (every turn and retry
    # of it), or None when the client names none. A digest, never the client's
    # raw id: from Claude Code's session header, Codex's thread or session id,
    # ``x-headroom-session-id``, or the gateway session. A hook that pins per
    # conversation (e.g. wording it must not change mid-cache) keys on it.
    # Keys compare within one endpoint: the same session header gives a
    # different key on /v1/messages and /v1/responses.
    conversation: str | None = None
    # The effective provider-native ``tool_choice`` forwarded upstream, or
    # ``None`` when the request did not set one (e.g. ``"auto"``,
    # ``{"type": "function", "function": {"name": "..."}}`` on OpenAI Chat
    # Completions, ``{"type": "function", "name": "..."}`` on OpenAI Responses,
    # or ``{"type": "tool", "name": "..."}`` on Anthropic Messages). Request
    # hooks inspect this so they never defer or drop a tool the caller forced.
    tool_choice: Any = None

    def record_savings(
        self,
        source: str,
        *,
        tokens: int = 0,
        usd: float = 0.0,
        realized: bool = True,
        estimated: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Attribute savings without changing the request's headline totals."""
        from headroom.proxy.savings_attribution import record_savings

        record_savings(
            self.tags,
            source,
            tokens=tokens,
            usd=usd,
            realized=realized,
            estimated=estimated,
            details=details,
        )


@dataclass(frozen=True)
class ResponsesCreate:
    """One OpenAI Responses create request, before the proxy rewrites it.

    ``body`` is a read-only view of the Responses payload (for a WebSocket
    ``response.create`` frame, the inner ``response`` object). ``headers``
    are the client's request headers, or the WebSocket handshake headers,
    looked up by lowercase name. ``connection_id`` names the WebSocket
    connection the frame arrived on (``None`` over HTTP): a
    ``previous_response_id`` chain lives within one connection, so it is the
    key for anything a hook must hold across a chain's frames. A reconnect
    gets a new id; Codex's first frame on it replays the full transcript
    rather than continuing the old chain, so it arrives as a fresh request.
    """

    body: Mapping[str, Any]
    headers: Mapping[str, str]
    transport: Literal["http", "websocket"]
    connection_id: str | None = None


@runtime_checkable
class TurnHook(Protocol):
    """A registered turn observer. Every method is optional (a hook may define
    any of them); missing methods are simply skipped."""

    name: str

    # Optional: set True if this hook's ``on_request`` needs no later re-drive
    # (a fold-only hook). Such hooks run on streaming turns too; hooks that may
    # re-drive in ``on_response`` leave it unset and run buffered-only. Absent ⇒
    # False (conservative). See :func:`run_request_hooks`.
    stream_safe: bool

    # Optional: run order among registered hooks, lowest first (stable for
    # ties; absent ⇒ DEFAULT_HOOK_PRIORITY). Convention: routers 10-49 (an
    # OpenAI Responses router rewrites the model in ``on_responses_create``,
    # which runs before every ``on_request``), message folds 50-99,
    # tool-catalog shaping that is gated on the final model (deferral) 200+. Registration order is
    # entry-point discovery order, which an operator does not control, so a
    # hook whose correctness depends on running after another must say so.
    priority: int

    def on_request(self, ctx: TurnContext) -> None:
        """Inspect / mutate ``ctx`` (e.g. ``ctx.tools``) before it goes upstream."""

    async def on_response(
        self, ctx: TurnContext, response: dict[str, Any], call_model: CallModel
    ) -> dict[str, Any] | None:
        """Return a replacement response, or ``None`` to leave it unchanged.

        May ``await call_model(messages)`` to re-drive the model (e.g. to resolve
        an injected tool call), looping as needed before returning the final."""

    async def on_responses_create(self, request: ResponsesCreate) -> dict[str, Any] | None:
        """Return a replacement body for an OpenAI Responses create request,
        or ``None`` to leave it unchanged.

        Called once per HTTP ``/v1/responses`` body and once per WebSocket
        ``response.create`` frame, on the event loop, before compression and
        every model-gated stage (not when the client sent the Headroom bypass
        header). This is where a router changes the model or reasoning effort:
        unlike ``on_request`` it runs whether or not compression is enabled.

        Everything after it -- memory, compression, tool-search deferral,
        token counting, pricing, metrics, the WS continuation template -- sees
        the replacement; the next hook gets it as its ``request.body``. The
        view is read-only at the top level and nested values are shared with
        the live request, so build replacements (``{**body, "reasoning":
        {...}}``) rather than mutating nested dicts or lists. A hook that
        raises then leaves nothing half-applied, and a request no hook
        replaced keeps the client's original bytes. Keep it fast: it is awaited inline on every frame, so
        no network I/O."""


_hooks: list[TurnHook] = []

DEFAULT_HOOK_PRIORITY = 100

#: Provider header names a hook may request through ``TurnContext.provider_headers``.
PROVIDER_HEADER_ALLOWLIST: frozenset[str] = frozenset({"anthropic-beta"})


def _priority(hook: Any) -> int:
    try:
        return int(getattr(hook, "priority", DEFAULT_HOOK_PRIORITY))
    except (TypeError, ValueError):
        return DEFAULT_HOOK_PRIORITY


def register_turn_hook(hook: TurnHook) -> None:
    """Register a hook. Called by an extension's ``install(app, config)``."""
    _hooks.append(hook)
    log.info(
        "registered turn hook: %s (priority %d)",
        getattr(hook, "name", type(hook).__name__),
        _priority(hook),
    )


def registered_turn_hooks() -> list[TurnHook]:
    """Registered hooks in run order: ``priority`` ascending, registration
    order for ties."""
    return sorted(_hooks, key=_priority)


def merge_provider_headers(
    client_headers: dict[str, str] | None, requested: dict[str, str] | None
) -> dict[str, str]:
    """Reduce hook-requested provider headers to what the handler may set.

    Names outside :data:`PROVIDER_HEADER_ALLOWLIST` are dropped (debug log).
    ``anthropic-beta`` merges as a token set: the client's tokens first, the
    hook's appended, deduplicated — a hook may add a beta the feature needs
    but never strip one the client asked for. Other allow-listed names are set
    verbatim. Returns only the headers to set; an empty map means "nothing".
    """
    out: dict[str, str] = {}
    if not isinstance(requested, dict) or not requested:
        return out
    client = {str(k).strip().lower(): v for k, v in (client_headers or {}).items()}
    for name, value in requested.items():
        key = str(name).strip().lower()
        if key not in PROVIDER_HEADER_ALLOWLIST:
            log.debug("turn hook requested header %r outside the allowlist; dropped", name)
            continue
        if not isinstance(value, str) or not value.strip():
            continue
        if key == "anthropic-beta":
            from headroom.proxy.beta_header_merge import merge_anthropic_beta

            tokens = [t.strip() for t in value.split(",") if t.strip()]
            out[key] = merge_anthropic_beta(client.get(key) or None, tokens)
        else:
            out[key] = value
    return out


def clear_turn_hooks() -> None:
    """Test/reset helper."""
    _hooks.clear()


def _tool_entry_name(tool: Any) -> str | None:
    """Return the declared tool name for a provider-native tool entry, or None."""
    if not isinstance(tool, dict):
        return None
    name = tool.get("name")
    if isinstance(name, str) and name:
        return name
    fn = tool.get("function")
    if isinstance(fn, dict):
        fn_name = fn.get("name")
        if isinstance(fn_name, str) and fn_name:
            return fn_name
    return None


def forced_tool_names(tool_choice: Any) -> frozenset[str]:
    """Tool/function names explicitly referenced by a provider ``tool_choice``.

    Handles OpenAI Chat Completions (``{"type": "function", "function": {"name": ...}}``),
    OpenAI Responses (``{"type": "function", "name": ...}``), Anthropic Messages
    (``{"type": "tool", "name": ...}``), and OpenAI ``allowed_tools`` shapes.
    Strings such as ``"auto"`` / ``"required"`` / ``"none"`` force no specific
    function name and return an empty set.
    """
    if not isinstance(tool_choice, dict):
        return frozenset()
    choice_type = tool_choice.get("type")
    if choice_type == "function":
        fn = tool_choice.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            if isinstance(name, str) and name:
                return frozenset({name})
        name = tool_choice.get("name")
        if isinstance(name, str) and name:
            return frozenset({name})
        return frozenset()
    if choice_type == "tool":
        name = tool_choice.get("name")
        if isinstance(name, str) and name:
            return frozenset({name})
        return frozenset()
    if choice_type == "allowed_tools":
        allowed = tool_choice.get("allowed_tools")
        entries = allowed.get("tools") if isinstance(allowed, dict) else tool_choice.get("tools")
        if isinstance(entries, list):
            names: set[str] = set()
            for entry in entries:
                names.update(forced_tool_names(entry))
            return frozenset(names)
    return frozenset()


def _snapshot_forced_tools(tools: Any, forced_names: frozenset[str]) -> dict[str, dict[str, Any]]:
    """Copy pre-hook definitions of tools named by ``forced_names``."""
    if not forced_names or not isinstance(tools, list):
        return {}
    found: dict[str, dict[str, Any]] = {}
    for tool in tools:
        name = _tool_entry_name(tool)
        if name in forced_names and name not in found:
            found[name] = copy.deepcopy(tool)
    return found


def _restore_forced_tools(ctx: TurnContext, pre_hook_forced: dict[str, dict[str, Any]]) -> None:
    """Keep tools forced by ``ctx.tool_choice`` declared if a hook deferred or dropped them.

    Even before an extension reads ``ctx.tool_choice``, forwarding a request
    whose ``tool_choice`` names a function no longer present in ``tools`` causes
    an upstream 400. Restoring only tools that existed before the hook ran keeps
    the outbound request valid without inventing tools for malformed client input.
    """
    if not pre_hook_forced:
        return
    active_forced = forced_tool_names(ctx.tool_choice)
    needed = {name: tool for name, tool in pre_hook_forced.items() if name in active_forced}
    if not needed:
        return

    current = ctx.tools
    if current is None:
        ctx.tools = [copy.deepcopy(tool) for tool in needed.values()]
        log.debug(
            "turn hook cleared tools while tool_choice forced %s; restored forced tool definitions",
            sorted(needed),
        )
        return
    if not isinstance(current, list):
        return

    declared: dict[str, int] = {}
    for idx, tool in enumerate(current):
        name = _tool_entry_name(tool)
        if name in needed and name not in declared:
            declared[name] = idx

    restored: list[str] = []
    for name, original in needed.items():
        existing_idx = declared.get(name)
        if existing_idx is None:
            current.append(copy.deepcopy(original))
            restored.append(name)
        elif (
            isinstance(current[existing_idx], dict)
            and current[existing_idx].get("defer_loading")
            and not original.get("defer_loading")
        ):
            # A hook marked a forced tool defer_loading=True; keep it resident.
            current[existing_idx] = copy.deepcopy(original)
            restored.append(name)
    if restored:
        log.debug(
            "turn hook deferred or removed forced tool(s) %s; kept them declared for tool_choice",
            sorted(restored),
        )


def _tool_loading_history(ctx: TurnContext) -> object:
    if ctx.deferred_tools_billed:
        return None
    return loading_history(ctx.provider, ctx.messages)


def count_system_tokens(
    count_messages: Callable[[list[dict[str, Any]]], int] | None, system: Any
) -> int | None:
    """Tokens of a request's system prompt (string or blocks), 0 when absent.

    Counted as one message with the same counter as the messages, so a hook's
    system delta is on the scale of its message delta. ``None`` when there is
    no counter or it fails: accounting never fails a request.
    """
    if count_messages is None:
        return None
    if not system:
        return 0
    try:
        return int(count_messages([{"role": "system", "content": system}]))
    except Exception as exc:
        # The prompt may be in the exception's message: log only where it failed.
        log.debug(
            "system prompt token count failed; its delta is not booked: %s",
            describe_exception(exc),
        )
        return None


def accounting_call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)``, or ``None`` when it raises: accounting never
    fails a request or keeps a hook from running.

    For the token counts around turn hooks (here, in the gateway turn and in
    the OpenAI handlers), whose counters tokenize prompts and client tool
    schemas and can raise whatever their tokenizer raises.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        # The arguments are prompts and tool schemas: never their text in a log.
        log.debug(
            "turn-hook accounting: %s failed; savings uncounted: %s",
            getattr(fn, "__name__", type(fn).__name__),
            describe_exception(exc),
        )
        return None


@hook_token_counts(reuse=True)
def run_request_hooks(
    ctx: TurnContext,
    *,
    stream_safe_only: bool = False,
    system_forwarded: Callable[[TurnContext], bool] | None = None,
    measured_messages: Callable[[TurnContext], Any] | None = None,
) -> None:
    """Run each hook's ``on_request``. Inert when none registered; never raises.

    ``system_forwarded``, asked once every hook has run, says whether the
    handler will send ``ctx.system`` as the hooks left it. When it will not
    (the Responses system item a hook removed), the system deltas are not
    booked: what reaches the provider is the message delta alone.

    ``measured_messages`` gives the messages whose delta is booked, when that is
    not ``ctx.messages`` itself: a Responses system item the handler overwrites
    with ``ctx.system`` is booked as a system delta, so an edit of the item
    through the messages must not be booked as a message delta as well.

    ``on_request`` mutates the outbound request before the upstream send, so it is
    safe on a streamed turn *as long as the hook needs no later re-drive*. A hook
    that may re-drive the model in ``on_response`` (e.g. defer a tool, then reload
    it when the model asks) can't run on a stream — the bytes are already flowing,
    there's nothing to re-drive. So on streaming turns the handler passes
    ``stream_safe_only=True`` and only hooks that opt in via a truthy ``stream_safe``
    attribute run; fold-only hooks (which never re-drive) set it and thus keep
    working on streamed OpenAI-compatible traffic. Default off ⇒ conservative:
    a hook is treated as buffered-only unless it declares itself stream-safe.
    """
    # Deferral booked before or by a hook; reconciled once every hook has run,
    # since a later hook may un-defer booked tools (tool search's hot tools).
    booking = deferred_booking(ctx.tags, ctx.tools, _tool_loading_history(ctx))
    # Positive nets wait until every hook has run: a later hook that grows the
    # request (adds a tool) offsets earlier savings, so the ledger never credits
    # more than the whole sequence actually removed.
    gains: list[tuple[str, int, dict[str, int]]] = []
    sequence_net = system_net = 0
    count_messages = ctx.count_messages
    measured = measured_messages or (lambda c: c.messages)
    # A successful post-hook measurement is the next hook's baseline.
    # Tool billing has separate deferral rules and must be recomputed.
    after_messages: int | None = None
    after_system: int | None = None
    for hook in registered_turn_hooks():
        if stream_safe_only and not getattr(hook, "stream_safe", False):
            continue
        fn = getattr(hook, "on_request", None)
        if fn is None:
            continue
        booked_tag = ctx.tags.get("tool_search_deferred_tokens")
        # Measurements go through accounting_call: a counter that fails leaves
        # that delta unbooked, never the hook unrun.
        before_tools = None
        before_messages, before_system = after_messages, after_system
        # Exceptions and failed measurements must force a fresh baseline.
        after_messages = after_system = None
        if count_messages is not None and before_messages is None:
            before_messages = accounting_call(count_messages, measured(ctx))
        if before_system is None:
            before_system = count_system_tokens(count_messages, ctx.system)
        if ctx.count_tools is not None:
            before_tools = accounting_call(
                tools_before_hook,
                ctx.tools,
                _tool_loading_history(ctx),
                ctx.count_tools,
                ctx.tags,
                deferred_billed=ctx.deferred_tools_billed,
            )
        pre_hook_forced = _snapshot_forced_tools(ctx.tools, forced_tool_names(ctx.tool_choice))
        try:
            fn(ctx)
        except Exception:  # a hook must never break the proxy
            log.exception("turn hook %r on_request failed", getattr(hook, "name", hook))
        else:
            _restore_forced_tools(ctx, pre_hook_forced)
            # Signed deltas, netted: a hook that folds messages but ADDS a tool
            # (skill search's ``search_skills``) saved the difference, not the
            # fold alone. Booked only when the net is a saving.
            message_saved = system_saved = tool_saved = 0
            if count_messages is not None and before_messages is not None:
                after_messages = accounting_call(count_messages, measured(ctx))
                if after_messages is not None:
                    message_saved = before_messages - after_messages
            after_system = count_system_tokens(count_messages, ctx.system)
            if before_system is not None and after_system is not None:
                system_saved = before_system - after_system
            if before_tools is not None and ctx.count_tools is not None:
                counts = accounting_call(
                    hook_tool_counts,
                    before_tools,
                    ctx.tools,
                    _tool_loading_history(ctx),
                    ctx.count_tools,
                )
                if counts is not None:
                    tools_was, tools_now = counts
                    tool_saved = tools_was - tools_now
            net_saved = message_saved + system_saved + tool_saved
            sequence_net += net_saved
            system_net += system_saved
            details = {"message_tokens_saved": message_saved, HOOK_TOOL_DETAIL: tool_saved}
            if system_saved:
                details["system_tokens_saved"] = system_saved
            gains.append(
                (
                    getattr(hook, "savings_source", getattr(hook, "name", type(hook).__name__)),
                    net_saved,
                    details,
                )
            )
        if ctx.tags.get("tool_search_deferred_tokens") != booked_tag:
            # This hook booked (or re-booked) the deferral: it is the new baseline.
            booking = deferred_booking(ctx.tags, ctx.tools, _tool_loading_history(ctx))
    reconcile_deferred_tokens(
        ctx.tags, booking, ctx.tools, ctx.count_tools, _tool_loading_history(ctx)
    )
    if system_net and system_forwarded is not None and not system_forwarded(ctx):
        sequence_net -= system_net
        gains = [
            (source, net - details.pop("system_tokens_saved", 0), details)
            for source, net, details in gains
        ]
    gains = [gain for gain in gains if gain[1] > 0]
    # Book gains in run order up to the sequence's net saving; a loss that
    # exceeds them all books nothing (never a negative entry).
    budget = max(0, sequence_net)
    for source, net_saved, details in gains:
        tokens = min(net_saved, budget)
        if tokens <= 0:
            break
        budget -= tokens
        if tokens < net_saved:
            # Later hooks' cost comes off this credit; share it across the
            # message, system and tool parts so the breakdown still sums to
            # ``tokens`` (the tool part takes the rounding). The uncapped
            # deltas stay for diagnosis.
            capped = {key: round(value * tokens / net_saved) for key, value in details.items()}
            capped[HOOK_TOOL_DETAIL] = tokens - sum(
                value for key, value in capped.items() if key != HOOK_TOOL_DETAIL
            )
            details = {**capped, **{f"uncapped_{key}": value for key, value in details.items()}}
        try:
            ctx.record_savings(source, tokens=tokens, details=details)
        except Exception:
            log.exception("turn hook savings for %r not recorded", source)


async def run_response_hooks(
    ctx: TurnContext, response: dict[str, Any], call_model: CallModel
) -> dict[str, Any]:
    """Run every hook's ``on_response``, chaining any replacements.

    Returns the (possibly replaced) response. Inert when no hooks are registered
    (returns ``response`` unchanged); a failing hook is logged and skipped.
    """
    current = response
    for hook in registered_turn_hooks():
        fn = getattr(hook, "on_response", None)
        if fn is None:
            continue
        try:
            replacement = await fn(ctx, current, call_model)
        except Exception:
            log.exception("turn hook %r on_response failed", getattr(hook, "name", hook))
            continue
        if replacement is not None:
            current = replacement
    return current


async def run_responses_create_hooks(
    body: dict[str, Any],
    *,
    headers: Mapping[str, str],
    transport: Literal["http", "websocket"],
    connection_id: str | None = None,
) -> bool:
    """Run every hook's ``on_responses_create`` and apply the final body to
    ``body`` in place. True if any hook replaced it.

    Inert (returns False) when no hook defines the method. A failing hook is
    logged and skipped. A sync method is accepted as well as a coroutine.
    """
    current: dict[str, Any] = body
    for hook in registered_turn_hooks():
        fn = getattr(hook, "on_responses_create", None)
        if fn is None:
            continue
        request = ResponsesCreate(
            body=MappingProxyType(current),
            headers=headers,
            transport=transport,
            connection_id=connection_id,
        )
        try:
            result = fn(request)
            if inspect.isawaitable(result):
                result = await result
        except Exception:  # a hook must never break the proxy
            log.exception("turn hook %r on_responses_create failed", getattr(hook, "name", hook))
            continue
        if isinstance(result, dict):
            current = result
    if current is body:
        return False
    body.clear()
    body.update(current)
    return True
