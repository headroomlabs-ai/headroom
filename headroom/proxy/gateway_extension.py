"""The gateway turn contract as a compress-turn extension.

Everything a gateway (Kong, Envoy, LiteLLM, Cloudflare …) needs from
``POST /v1/compress`` — the ``gateway`` capability block, the full provider
``body``, ``turn_id`` / ``route`` / ``obligations`` / ``headers``, the
``POST /v1/compress/response`` second half, the pending-turn registry and the
parked re-drive hooks — is installed here through the same seams a third-party
contract would use (:mod:`headroom.proxy.compress_turn`). The contract LOGIC
stays in :mod:`headroom.proxy.gateway_turn`; this module is the glue that used
to be inlined in the compress handler, plus the route and registry setup.

Installed by ``create_app`` by default; ``HEADROOM_GATEWAY_CONTRACT=0`` leaves
it out, in which case a body's ``gateway`` block is ignored and the endpoint
answers in legacy shape (a gateway then fails open on its side).
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import Any

from starlette.requests import Request

from headroom.proxy.compress_turn import (
    CompressTurnError,
    FinishedTurn,
    register_compress_turn_extension,
    registered_compress_turn_extensions,
)
from headroom.proxy.gateway_native import view_shape
from headroom.proxy.gateway_replicas import REPLICA_HEADER, open_replica_directory
from headroom.proxy.gateway_responses import carries_view
from headroom.proxy.gateway_shared_turns import open_shared_turns
from headroom.proxy.gateway_turn import (
    OBLIGATION_RELAY_USAGE,
    GatewayCapabilities,
    GatewayRequestError,
    PendingTurnRegistry,
    RequestTransformer,
    arm_ccr_redrive,
    compute_obligations,
    gateway_response_fields,
    gateway_upstream_accepts_tool_search,
    handle_compress_response,
    new_turn_id,
    on_turn_expired,
    parse_gateway_block,
    place_unmarked_breakpoint,
    provider_for_body,
    provider_for_model,
    register_pending_turn,
    shape_gateway_body,
)
from headroom.proxy.outcome import RequestOutcome
from headroom.proxy.turn_hooks import count_system_tokens

log = logging.getLogger(__name__)

ENV_GATEWAY_CONTRACT = "HEADROOM_GATEWAY_CONTRACT"
EXTENSION_NAME = "gateway_turn_contract"


def gateway_contract_enabled() -> bool:
    return os.environ.get(ENV_GATEWAY_CONTRACT, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class GatewayTurn:
    """One gateway-mode request, from ``begin`` to ``commit``."""

    def __init__(
        self,
        *,
        proxy: Any,
        request: Any,
        body: dict[str, Any],
        caps: GatewayCapabilities,
        client: str | None,
    ) -> None:
        self.proxy = proxy
        self.request = request
        self.body = body
        self.caps = caps
        self.client = client
        self.provider = provider_for_body(body, str(body.get("model") or ""))
        # The wire shape is a property of the body, not of the model name, and
        # it is fixed for the life of the turn: the response half has to write
        # a re-drive in the same shape the request half read.
        self.responses_shape = carries_view(body)
        # Gemini and Converse bodies: messages are compressed through a view;
        # their tools, steering and re-drive stay out (none speak these shapes).
        self.native_shape = view_shape(body)
        self.model_name = str(body.get("model") or "")
        self.tags: dict[str, Any] = {}
        self._transformer: RequestTransformer | None = None
        self._fields: dict[str, Any] | None = None
        self._obligations: list[str] = []
        self._turn_id: str | None = None
        self._ccr_armed = False
        self._steering_block: str | None = None
        self._breakpoint_placed = False
        # Set by the compress handler from the session id (see CompressTurn);
        # hooks see it as ``TurnContext.conversation``.
        self.conversation: str | None = None

    def _new_turn_id(self) -> str:
        directory = getattr(self.proxy, "gateway_replica", None)
        return directory.new_turn_id() if directory is not None else new_turn_id()

    # -- fail-open ---------------------------------------------------------
    def fail_open_fields(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        # Originals, no obligations: the gateway forwards the body as sent.
        fields = gateway_response_fields(
            request=self.request,
            body=self.body,
            caps=self.caps,
            messages=messages,
            tools=self.body.get("tools"),
            obligations=[],
            turn_id=self._new_turn_id(),
        )
        if self.native_shape and "messages" in fields["body"]:
            # I-BODY, as in `finish`: a Converse answer's `messages` is its own list.
            fields["messages"] = fields["body"]["messages"]
        return fields

    # -- before the executor ----------------------------------------------
    def prepare(self, *, model_name: str, tags: dict[str, Any], config: Any) -> None:
        from headroom.proxy.savings_attribution import bind_scope

        # bind_scope first so a hook's savings attribute to this outcome,
        # exactly as the chat path does.
        bind_scope(tags, self.request.scope)
        self.model_name = model_name
        self.tags = tags
        self.provider = provider_for_body(self.body, model_name)
        self._transformer = RequestTransformer(
            provider=self.provider,
            model_name=model_name,
            tools=None if self.native_shape else self.body.get("tools"),
            config=config,
            tags=tags,
            # No re-drive for native shapes, so only stream-safe hooks run.
            caps=replace(self.caps, can_redrive=False) if self.native_shape else self.caps,
            # Turn hooks see Anthropic's top-level system prompt, as on the
            # /v1/messages path; a native body (Gemini, Converse) keeps its own.
            system=(
                self.body.get("system")
                if self.provider == "anthropic" and not self.native_shape
                else None
            ),
            conversation=self.conversation,
            tool_search_upstream_ok=None
            if self.native_shape
            else gateway_upstream_accepts_tool_search(self.caps.upstream),
        )

    # -- executor side -----------------------------------------------------
    def transform(
        self, messages: list[dict[str, Any]], *, sent: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        if self._transformer is None:
            return messages
        return self._transformer.run(messages, sent=sent)

    @property
    def folded_messages(self) -> bool:
        return self._transformer is not None and self._transformer.folded_messages

    def count_messages(self, messages: list[dict[str, Any]], fallback: int) -> int:
        if self._transformer is None:
            return fallback
        return self._transformer.count_messages(messages, fallback)

    @property
    def tool_growth_tokens(self) -> int:
        return self._transformer.tool_growth_tokens if self._transformer is not None else 0

    @property
    def message_growth_tokens(self) -> int:
        return self._transformer.message_growth_tokens if self._transformer is not None else 0

    @property
    def hook_tool_saved_tokens(self) -> int:
        return self._transformer.hook_tool_saved_tokens if self._transformer is not None else 0

    @property
    def compaction_tokens_before(self) -> int:
        return self._transformer.compaction_tokens_before if self._transformer is not None else 0

    @property
    def compaction_tokens_after(self) -> int:
        return self._transformer.compaction_tokens_after if self._transformer is not None else 0

    @property
    def system_tokens_before(self) -> int:
        return self._transformer.system_tokens_before if self._transformer is not None else 0

    @property
    def system_tokens_after(self) -> int:
        return self._transformer.system_tokens_after if self._transformer is not None else 0

    # -- event-loop side ---------------------------------------------------
    def finish(
        self,
        *,
        messages: list[dict[str, Any]],
        tokens_before: int,
        transforms_applied: list[str],
        mode: str | None,
        ccr_hashes: list[str],
    ) -> FinishedTurn:
        result = self._transformer.result if self._transformer is not None else None
        if result is None:
            return FinishedTurn(fields={}, transforms=list(transforms_applied), messages=None)
        # mode="ccr" markers are only useful if the model can resolve them:
        # inject headroom_retrieve and let the response half answer it (a
        # re-drive), or leave it to the caller otherwise. `handle_compress`
        # rejects mode="ccr" for native shapes, which have no retrieval tool.
        self._ccr_armed = not self.native_shape and arm_ccr_redrive(
            result,
            provider=self.provider,
            caps=self.caps,
            mode=mode,
            ccr_hashes=ccr_hashes,
            responses_shape=self.responses_shape,
        )
        from headroom.ccr.context_mode import note_markers

        note_markers(ccr_hashes)
        transforms = list(transforms_applied or ()) + list(result.transforms)
        # Gateway fields are built BEFORE the outcome: output shaping runs on
        # the provider body and its (arm, stratum) label must be on the
        # outcome's transforms for the response half's relayed output_tokens
        # to become output savings.
        self._obligations = compute_obligations(
            self.caps,
            redrive_armed=not self.native_shape and (result.redrive_armed or self._ccr_armed),
        )
        self._turn_id = self._new_turn_id()
        self._fields = gateway_response_fields(
            request=self.request,
            body=self.body,
            caps=self.caps,
            messages=messages,
            tools=result.tools,
            obligations=self._obligations,
            turn_id=self._turn_id,
            headers=result.headers,
        )
        if (
            not self.native_shape
            and self.provider == "anthropic"
            and result.system is not self.body.get("system")
        ):
            # A hook replaced the system prompt (in-place edits are already in).
            if result.system is None:
                self._fields["body"].pop("system", None)
            else:
                self._fields["body"]["system"] = result.system
        steering_tokens = 0
        if not self.native_shape:
            system_before_shaping = self._fields["body"].get("system")
            instructions_before_shaping = self._fields["body"].get("instructions")
            self._steering_block = shape_gateway_body(
                self._fields["body"],
                provider=self.provider,
                model_name=self.model_name,
                config=self.proxy.config,
                input_tokens=tokens_before,
                transforms=transforms,
            )
            steering_tokens = (
                self._responses_steering_tokens(instructions_before_shaping)
                if self.responses_shape
                else self._steering_tokens(system_before_shaping)
            )
        if (
            self.caps.place_breakpoint
            and not (self.responses_shape or self.native_shape)
            and self.provider == "anthropic"
        ):
            self._breakpoint_placed = place_unmarked_breakpoint(
                self._fields["body"], self.body.get("messages")
            )
        if not (self.responses_shape or self.native_shape) and "anthropic" in (
            self.provider,
            provider_for_model(self.model_name),
        ):
            # Last stop before the body leaves: a request over Anthropic's
            # cache_control budget is a guaranteed 400 on the provider. The
            # budget belongs to the upstream, so a chat body to Claude counts.
            from headroom.proxy.helpers import enforce_cache_breakpoint_budget

            provider_body = self._fields["body"]
            client_messages = self.body.get("messages") if isinstance(self.body, dict) else None
            system, guarded, tools, budget = enforce_cache_breakpoint_budget(
                provider_body.get("system"),
                provider_body.get("messages"),
                provider_body.get("tools"),
                client_messages=client_messages,
                request_id=self._turn_id or "",
            )
            if budget["repaired"]:
                if provider_body.get("system") is not None:
                    provider_body["system"] = system
                provider_body["messages"] = guarded
                if provider_body.get("tools") is not None:
                    provider_body["tools"] = tools
                transforms.append("cache_breakpoint_budget")
        # I-BODY: top-level `messages` and `body.messages` are one list --
        # `body.messages` is authoritative because the cache-breakpoint guard
        # above may have replaced it. A Responses body has no `body.messages`
        # at all (its transcript went back into `input`), so the top-level
        # field falls back to the list this turn actually transformed: the two
        # still describe the same content, which is what the invariant is for.
        directory = getattr(self.proxy, "gateway_replica", None)
        return FinishedTurn(
            fields=self._fields,
            transforms=transforms,
            messages=self._fields["body"].get("messages", messages),
            proxy_cost_tokens=steering_tokens,
            # A balancer that hashes on this header sends the response half home.
            headers={REPLICA_HEADER: directory.replica_id} if directory is not None else {},
        )

    def _steering_tokens(self, system_before: Any) -> int:
        """Tokens output steering added to the system prompt of a hook turn.

        A hook that changed the system prompt, the messages or the tools has
        its savings settled before the steering block is appended, so the
        handler charges the block's tokens whatever the hook changed. A turn
        no hook changed keeps its prompt out of the counts, and the block
        appended to it as well."""
        system_after = self._fields["body"].get("system") if self._fields else None
        transformer = self._transformer
        result = transformer.result if transformer is not None else None
        if (
            self.provider != "anthropic"
            or transformer is None
            or result is None
            or not transformer.hook_changed_request
            or system_after is system_before
        ):
            return 0
        count = result.ctx.count_messages if result.ctx else None
        before = count_system_tokens(count, system_before)
        after = count_system_tokens(count, system_after)
        if before is None or after is None:
            return 0
        return max(0, after - before)

    def _responses_steering_tokens(self, instructions_before: Any) -> int:
        """Tokens output steering added to a Responses body's ``instructions``.

        ``instructions`` is the system message of the counted Responses view,
        so the block is forwarded on top of ``tokens_after`` whether or not a
        hook changed the turn."""
        transformer = self._transformer
        instructions_after = self._fields["body"].get("instructions") if self._fields else None
        if transformer is None or instructions_after == instructions_before:
            return 0

        def count(messages: list[dict[str, Any]]) -> int:
            return transformer.count_messages(messages, 0)

        before = count_system_tokens(count, instructions_before) or 0
        after = count_system_tokens(count, instructions_after) or 0
        return max(0, after - before)

    def commit(
        self,
        outcome: RequestOutcome,
        *,
        session_key: str | None,
        session_id: str | None,
    ) -> bool:
        if self._fields is None or self._transformer is None or self._transformer.result is None:
            return False
        # With relay_usage owed, the outcome waits for the response half
        # (billed input/output, cache counts, provider status); the registry
        # records the draft as-is if that never comes.
        defer = OBLIGATION_RELAY_USAGE in self._obligations
        register_pending_turn(
            self.proxy,
            turn_id=self._turn_id or self._new_turn_id(),
            session_key=session_key,
            session_id=session_id,
            provider=self.provider,
            model=str(self._fields["body"].get("model")),
            body=self._fields["body"],
            ctx=self._transformer.result.ctx,
            obligations=self._obligations,
            outcome_draft=outcome if defer else None,
            tags=self.tags,
            client=self.client,
            ccr_armed=self._ccr_armed,
            wire_shape="openai_responses" if self.responses_shape else None,
            ttl_seconds=self.caps.turn_ttl_seconds,
            history=self.body,
            steering_block=self._steering_block,
            breakpoint_placed=self._breakpoint_placed,
        )
        return defer


class GatewayTurnExtension:
    """Claims every ``/v1/compress`` body that carries a ``gateway`` block."""

    name = EXTENSION_NAME

    def begin(
        self, *, proxy: Any, request: Any, body: dict[str, Any], client: str | None
    ) -> GatewayTurn | None:
        try:
            caps = parse_gateway_block(body)
        except GatewayRequestError as e:
            raise CompressTurnError(e.message) from e
        if caps is None:
            return None
        return GatewayTurn(proxy=proxy, request=request, body=body, caps=caps, client=client)


def install(app: Any, config: Any, *, route_dependencies: list[Any] | None = None) -> None:
    """Install the contract: registry on the proxy, the extension, the route.

    ``route_dependencies`` is the same FastAPI dependency list ``/v1/compress``
    uses (loopback-only unless ``HEADROOM_COMPRESS_ALLOW_REMOTE``), so the two
    halves keep one exposure policy. Idempotent per app.
    """
    proxy = getattr(app.state, "proxy", None)
    if proxy is None:
        raise RuntimeError("gateway contract: app.state.proxy is not set yet")
    if getattr(proxy, "gateway_turns", None) is None:
        # Turns whose response half is still owed by an external gateway. Same
        # replica affinity as the session caches. Expiry records the deferred
        # outcome draft and drops any parked re-drive coroutine.
        proxy.gateway_turns = PendingTurnRegistry(
            on_expire=lambda turn: on_turn_expired(proxy, turn)
        )
        # Usage-only turns also go to the shared session store, so any replica
        # can book their relay (None without HEADROOM_COMPRESS_SESSION_STORE).
        proxy.gateway_shared_turns = open_shared_turns(proxy)
        # Re-drive turns cannot move: their turn_id names this replica, and a
        # response half that lands elsewhere is forwarded here when possible.
        proxy.gateway_replica = open_replica_directory(proxy)
    if not any(
        getattr(ext, "name", None) == EXTENSION_NAME
        for ext in registered_compress_turn_extensions(proxy)
    ):
        register_compress_turn_extension(proxy, GatewayTurnExtension())

    # Response half: the gateway posts the provider's answer (or just its
    # usage) under the turn_id the request half returned. Same exposure
    # policy as /v1/compress — the two halves are one contract.
    async def compress_response(request: Request) -> Any:
        return await handle_compress_response(proxy, request)

    app.add_api_route(
        "/v1/compress/response",
        compress_response,
        methods=["POST"],
        dependencies=list(route_dependencies or []),
        name="compress_response",
    )
    log.info(
        "gateway turn contract installed (request half via compress-turn seam, response half at /v1/compress/response)"
    )


def install_builtin(app: Any, config: Any, *, route_dependencies: list[Any] | None = None) -> bool:
    """``create_app``'s default install, honouring ``HEADROOM_GATEWAY_CONTRACT``."""
    if not gateway_contract_enabled():
        log.info(
            "gateway turn contract disabled (%s=0); `gateway` blocks are ignored",
            ENV_GATEWAY_CONTRACT,
        )
        return False
    install(app, config, route_dependencies=route_dependencies)
    return True
