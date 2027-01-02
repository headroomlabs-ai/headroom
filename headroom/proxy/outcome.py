"""``RequestOutcome``: the canonical value type for "what happened during
one completed proxy request."

Per the P0 audit (``docs/superpowers/specs/P0-proxy-pipeline-audit.md``),
18 ``metrics.record_request`` call sites across four handler files
disagreed on argument shape — 9 of 18 omitted ``cached=``, 7 of 18
omitted ``attempted_input_tokens=``, only 4 sites emitted a structured
PERF log at all. This module is the structural fix: every handler
converges on building a :class:`RequestOutcome` at end-of-request and
hands it to :func:`emit_request_outcome` (also exposed as
:meth:`HeadroomProxy._record_request_outcome`), which owns the four
downstream effects (Prometheus, cost tracker, request logger, PERF
log).

Note: this is **output unification, not input unification**. Provider
APIs (Anthropic ``/v1/messages``, OpenAI Responses WS, Gemini
``generateContent``, Bedrock, Vertex) stay wildly different — the proxy
talks each upstream in its native dialect. This dataclass standardises
only the *observation* about a completed request. Provider-specific
concepts (Anthropic's 5m/1h cache TTL splits, OpenAI's
inferred-write flag, Gemini's read-only cache count) live as optional
fields with neutral defaults; handlers populate what their provider
actually reports.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from headroom.log_safety import describe_exception, log_token
from headroom.proxy.condense_outcomes import get_condense_outcomes
from headroom.proxy.conversation_savings import get_conversation_savings
from headroom.proxy.row_write import commit_row, stop_if_withdrawn
from headroom.proxy.savings import ItemMeasure, get_item_ledger
from headroom.proxy.tool_schema_savings_policy import (
    TOOL_SCHEMA_SAVINGS_TAGS,
    headline_tokens_saved,
    tool_schema_saved_from_tags,
)

logger = logging.getLogger("headroom.proxy")


@dataclass(frozen=True)
class RequestOutcome:
    """Immutable, value-equal snapshot of a completed request.

    Construction policy: every field that downstream consumers read MUST
    be either required (no default) or have a neutral default that makes
    the consumer's behaviour identical to "field not present". This keeps
    the contract honest — a handler that forgets a field doesn't silently
    produce wrong metrics; it produces zeros, which the dashboard can
    surface as a missing-data condition (P3 follow-up).
    """

    # ── Identity ──────────────────────────────────────────────────────
    request_id: str
    provider: str
    model: str

    # ── Tokens (required — every site has these) ──────────────────────
    # original_tokens: pre-compression request size, for `tok_before`
    # optimized_tokens: post-compression size actually forwarded, for
    #     ``tok_after``. MUST be counted with the SAME tokenizer as
    #     ``original_tokens`` — every derived quantity is a delta between the
    #     two (``tokens_saved``, ``tokens_inflated``, ``attempted_input_tokens``,
    #     and the beacon's ``eligible_pct`` / ``yield_pct``), so mixing scales
    #     silently corrupts all of them. Handlers used to pass the provider's
    #     ``usage.prompt_tokens`` here because it also fed billing; that made
    #     ``tok_after`` a provider count against a locally-estimated
    #     ``tok_before``. On a gpt-4o-mini turn where our estimator undercounted
    #     by 2 tokens that shipped as ``eligible_pct: 120`` — a structurally
    #     impossible ratio — plus a phantom ``tok_inflated``. Provider-reported
    #     input now lives in ``provider_input_tokens``.
    # provider_input_tokens: the provider's own prompt-token count for this
    #     request, when it reported one (0 otherwise). This is the billed
    #     quantity, so cost and volume totals use it in preference to
    #     ``optimized_tokens``. Kept separate precisely because it is on the
    #     provider's tokenizer scale and must never be differenced against
    #     ``original_tokens``.
    # output_tokens: response tokens from upstream
    # tokens_saved: original - optimized (or 0 if compression bypassed)
    # attempted_input_tokens: denominator for active-savings-percent.
    #     The compressible portion only — excludes user messages, system
    #     prompts, prior assistant turns, frozen prefix bytes. This is the
    #     field 7 of 18 audit sites forgot to pass, collapsing
    #     ``active_savings_percent`` to 0 (#454 / #455).
    original_tokens: int
    optimized_tokens: int
    output_tokens: int
    tokens_saved: int
    attempted_input_tokens: int
    # Optional correlation id for the human-readable PERF line. Most requests
    # use ``request_id`` for both storage identity and log correlation. A
    # long-lived WebSocket session is different: each emitted feed row needs a
    # unique request id, while operators still need every line from the socket
    # under one greppable session prefix.
    perf_request_id: str | None = None
    # Optional so the 18 existing emit sites need no change: a handler that has
    # no provider count (or whose optimized_tokens is already provider-scaled)
    # leaves it 0 and billing falls back to optimized_tokens, exactly as before.
    provider_input_tokens: int = 0
    # True when the provider reported an input count, even 0. An explicit 0 is
    # then billed as 0 instead of falling back to ``optimized_tokens``; the
    # fallback is for a count the provider omitted.
    provider_input_reported: bool = False

    # ── Cache (provider-agnostic; unused fields stay 0) ───────────────
    # Anthropic populates all five (read + write + 5m + 1h + uncached).
    # OpenAI populates read + inferred-write + uncached, and sets
    # ``cache_inferred=True`` so the dashboard can warn that the write
    # column is an estimate rather than an upstream-reported counter.
    # Gemini populates read only.
    # Bedrock mirrors Anthropic (it forwards Anthropic-shape usage).
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    uncached_input_tokens: int = 0
    cache_inferred: bool = False
    # Response-cache hit (Headroom's own semantic cache served the
    # response from a prior call — completely distinct from
    # upstream-prompt-cache `cache_read_tokens`). True means the proxy
    # never reached the provider at all. Used to drive the
    # Prometheus ``cached`` counter and dashboard "response cache" row.
    from_response_cache: bool = False

    # ── Output composition ────────────────────────────────────────────
    # ``output_tokens`` pools two quantities that different levers move in
    # opposite directions: thinking-budget levers cut thinking, verbosity
    # steering cuts visible text. Summed, neither can be attributed — a turn
    # whose thinking dropped 4,000 tokens while its prose grew 200 is
    # indistinguishable from one where nothing happened.
    #
    # ``None`` means "we could not tell", which is NOT zero: Anthropic reports
    # no thinking count at all, so claiming 0 there would assert that no
    # thinking occurred and corrupt any average over mixed-provider traffic.
    # ``thinking_inferred`` marks a count Headroom derived by tokenizing the
    # response's thinking blocks rather than one the provider reported — the
    # same distinction ``cache_inferred`` draws on the input side.
    thinking_tokens: int | None = None
    thinking_inferred: bool = False
    # Why the model stopped. ``"max_tokens"`` (Anthropic) / ``"length"``
    # (OpenAI) mean a token ceiling cut the response off — the one unambiguous,
    # provider-supplied feedback signal an adaptive ceiling can run a control
    # loop on. The verbosity signals (user interrupted, user replied too fast to
    # have read it) need transcript inference, which is why the verbosity
    # controller was written and never wired to anything.
    stop_reason: str | None = None
    # 0-based position of this turn in its conversation. An output token is
    # billed once at the output rate and again as input on every later turn,
    # so what a wasted token actually costs depends on how much conversation
    # is left — which cannot be computed without knowing where we are in it.
    turn_index: int = 0

    # Upstream HTTP status for this request (200 on success or response-cache
    # hit). When >= 500 (e.g. a 529 Overloaded returned after retry
    # exhaustion) the funnel records a failed request instead of feeding the
    # savings/cost stats, so an upstream failure can't inflate save-rate.
    status_code: int = 200

    # ── Timing ────────────────────────────────────────────────────────
    # total_latency_ms: wall-clock end-to-end for this request
    # overhead_ms: time spent in compression dispatch only (subset of total)
    # ttfb_ms: time to first upstream byte for streaming paths; 0 for
    #     non-streaming or when unmeasured (no None — convention is 0)
    # pipeline_timing: optional per-stage breakdown surfaced on dashboards
    total_latency_ms: float = 0.0
    overhead_ms: float = 0.0
    ttfb_ms: float = 0.0
    pipeline_timing: dict[str, float] | None = None

    # ── Transforms + diagnostics ──────────────────────────────────────
    # transforms_applied: tuple (immutable) of every transform that ran.
    #     RequestLog still wants list[str]; the funnel converts at the
    #     boundary.
    # waste_signals: per-router signals captured during routing (counts
    #     of skipped vs applied units etc.); dashboards summarise.
    # num_messages: messages in the original request (for ``msgs=N`` in
    #     PERF), counted from body.input/body.messages.
    # turn_id: stable hash of the conversation prefix; used by
    #     dashboards to group multi-turn sessions.
    # request_messages: only populated when ``config.log_full_messages``
    #     is enabled (off by default — message bodies are sensitive).
    # tags: client-provided routing/identification tags.
    # client: identified harness driving the request (codex /
    #     claude-code / aider / cursor / opencode / zed / ...).
    #     ``None`` when neither the ``X-Client`` header nor the
    #     User-Agent matched a known harness. Populated by handlers
    #     via :func:`headroom.proxy.auth_mode.classify_client`. The
    #     funnel surfaces this in the PERF log (``client=X``) and
    #     copies it into ``RequestLog.tags["client"]`` so dashboards
    #     can slice by harness without a separate column. This is the
    #     one-field-add that proves the refactor pays out: per-
    #     harness visibility appears across EVERY handler with zero
    #     new bookkeeping at the call sites.
    # conversation_key: stable across every turn of one conversation, from
    #     ``conversation_key_from_body``. Paired with
    #     ``conversation_tokens_saved`` it lets the funnel tell a first-time
    #     removal from a re-run of one already counted. Both stay ``None`` on
    #     paths whose ``tokens_saved`` is already novel-only. Set by every
    #     handler that receives the whole transcript each turn. See
    #     ``conversation_savings``.
    # conversation_tokens_saved: the conversation's RUNNING removed-token
    #     total as of this request, which is what those two paths measure
    #     every turn because the client re-sends the whole raw
    #     transcript. Not the same quantity as ``tokens_saved`` on the WS
    #     path, where the outcome carries a per-turn delta.
    conversation_key: str | None = None
    conversation_tokens_saved: int | None = None
    # conversation_baseline_tokens_saved: the total the conversation's baseline
    #     is left at, when it is not ``conversation_tokens_saved`` (a response
    #     that ends after a newer transcript's: it books against its own total
    #     and leaves the newer baseline). ``None``: the running total.
    conversation_baseline_tokens_saved: int | None = None
    # conversation_floor_tokens_saved: the credit the request was sent against,
    #     which it is compared with if a newer, shorter request of the
    #     conversation lowered the baseline while it was in flight.
    conversation_floor_tokens_saved: int = 0
    # conversation_parts: a record with no conversation of its own that books
    #     several conversations' deferred removals (an unchanged incremental
    #     frame): (key, cap, baseline, floor, saved) of each, priced against
    #     that conversation's own credit. The rest of ``tokens_saved`` is new.
    conversation_parts: tuple[tuple[str, int, int, int, int], ...] = ()
    # savings_measure: the request's per-item original/sent counts against the
    #     conversation's previous request (``headroom.proxy.savings``), from
    #     which the per-request savings record is priced. None on paths that
    #     do not measure items yet.
    savings_measure: ItemMeasure | None = None
    transforms_applied: tuple[str, ...] = ()
    # shaped_output_tokens: the output the output-savings ledger observes for
    #     this outcome, when it differs from the billed ``output_tokens``. A
    #     WebSocket memory continuation is one logical turn billed as several
    #     upstream requests; its final outcome carries the whole turn's output
    #     here so the ledger sees one observation. None = use output_tokens.
    shaped_output_tokens: int | None = None
    waste_signals: dict[str, int] | None = None
    num_messages: int = 0
    turn_id: str | None = None
    request_messages: list[dict[str, Any]] | None = None
    # Post-compression messages actually sent upstream, paired with
    # ``request_messages`` (pre-compression) so consumers can diff the two.
    # Only populated when a caller threads in the pre-compression snapshot
    # (``original_messages``); otherwise ``request_messages`` carries the sent
    # body for backward compatibility and this stays ``None``.
    compressed_messages: list[dict[str, Any]] | None = None
    tags: dict[str, Any] = field(default_factory=dict)
    client: str | None = None
    project: str | None = None
    # Usage for a request already booked (a gateway relay that arrived after
    # its turn expired): adds tokens and cost, never a request, failure or
    # saving. See ``_book_usage_correction``.
    usage_correction: bool = False
    # For a usage correction: the prompt tokens its turn's expiry already
    # booked as an estimate, so the correction counts only the rest.
    expiry_booked_input_tokens: int = 0
    # For a usage correction on the replica whose budget booked the expiry's
    # estimate: that request id, so the estimate is replaced by the bill.
    expiry_estimate_ref: str | None = None
    # Attribution labels (``{dimension: label}``) a handler knows beyond what
    # the request middleware bound (see :mod:`headroom.proxy.attribution`).
    # Merged over the context's labels, for dimensions the operator enabled.
    # ``client`` / ``project`` above win their own dimensions while those are
    # enabled and resolved by their built-ins (see ``emit_request_outcome``).
    attribution: Mapping[str, str] | None = None

    # ── Derived (computed once, no caching needed — properties are cheap) ─

    @property
    def cache_hit(self) -> bool:
        """True iff EITHER upstream reported a cache read OR the response
        was served from Headroom's own response cache.

        Two distinct concepts collapsed into one observable boolean for
        downstream consumers (Prometheus ``cached`` counter, RequestLog
        ``cache_hit`` flag). The dataclass tracks them separately so
        dashboards can split them; the derived property unifies them.

        Pre-refactor 9 of 18 sites hardcoded this to False — this property
        makes "I forgot to compute it" structurally impossible.
        """
        return self.cache_read_tokens > 0 or self.from_response_cache

    @property
    def visible_output_tokens(self) -> int | None:
        """Output tokens excluding thinking, or ``None`` when the split is
        unknown.

        The quantity verbosity steering actually targets. Callers must handle
        ``None`` rather than defaulting it to ``output_tokens``: on a provider
        that reports no thinking count, treating the whole output as visible
        would credit steering with reductions that a lower thinking budget
        produced.

        Clamped at zero because an inferred count comes from Headroom's
        tokenizer while ``output_tokens`` is on the provider's scale; the two
        can disagree by a token or two on a short response.
        """
        if self.thinking_tokens is None:
            return None
        return max(0, self.output_tokens - self.thinking_tokens)

    @property
    def cache_hit_pct(self) -> int:
        """Cache read share of (read + write), rounded to int percent.

        Returns 0 when neither read nor write fired (a request that did no
        cache work; distinguishing this from "0% hit rate on real cache
        work" requires looking at the absolute values, not the ratio).
        """
        denom = self.cache_read_tokens + self.cache_write_tokens
        if denom <= 0:
            return 0
        return round(self.cache_read_tokens / denom * 100)

    @property
    def savings_pct(self) -> float:
        """Compression savings as a fraction of the original request size.

        This is the proxy-side ratio: ``tokens_saved / original_tokens``.
        The dashboard headline "active savings percent" uses a different
        ratio (``tokens_saved / attempted_input_tokens``) — see the
        Prometheus metric for the active calculation.
        """
        if self.original_tokens <= 0:
            return 0.0
        return self.tokens_saved / self.original_tokens * 100.0

    @property
    def tokens_inflated(self) -> int:
        """Tokens the forwarded request grew by, if it ended up larger.

        ``tokens_saved`` is clamped at zero, so a request that leaves the
        proxy *bigger* than it arrived is indistinguishable from one the
        proxy simply could not compress: both report ``tok_saved=0``. That
        ambiguity hides real regressions — anything that adds to the body
        after compression (proactive context expansion, memory injection)
        can outweigh the compression it sits on top of and still look like
        a neutral turn.

        Report the swallowed amount alongside it so the two cases are
        distinguishable. This is diagnostic only: it deliberately does not
        feed ``tokens_saved`` or ``attempted_input_tokens``, because
        ``attempted_input_tokens = optimized_tokens + tokens_saved`` is a
        size, not a signed delta, and because injection paths already book
        their own cost through the retrieval-drawback channel — letting a
        negative land here too would count it twice.
        """
        return max(0, self.optimized_tokens - self.original_tokens)

    @classmethod
    def from_stream(
        cls,
        *,
        body: dict[str, Any],
        provider: str,
        model: str,
        request_id: str,
        original_tokens: int,
        optimized_tokens: int,
        output_tokens: int,
        tokens_saved: int,
        transforms_applied: list[str] | tuple[str, ...],
        total_latency_ms: float,
        overhead_ms: float,
        tags: dict[str, str] | None,
        client: str | None,
        status_code: int = 200,
        log_full_messages: bool = False,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        uncached_input_tokens: int = 0,
        cache_inferred: bool = False,
        thinking_tokens: int | None = None,
        thinking_inferred: bool = False,
        stop_reason: str | None = None,
        turn_index: int = 0,
        ttfb_ms: float = 0.0,
        pipeline_timing: dict[str, float] | None = None,
        waste_signals: dict[str, int] | None = None,
        original_messages: list[dict] | None = None,
        conversation_key: str | None = None,
        conversation_tokens_saved: int | None = None,
        conversation_baseline_tokens_saved: int | None = None,
        provider_input_tokens: int = 0,
        savings_measure: ItemMeasure | None = None,
    ) -> RequestOutcome:
        """Construct an outcome from the locals available at streaming
        finalize. Three streaming finalizers
        (``_finalize_stream_response``, ``_stream_response_bedrock``,
        ``_stream_openai_via_backend``) each duplicated the same body- and
        config-derived fields inline. This classmethod is the single
        construction point so derivation logic can't drift apart again.

        Centralises six derivations:

          * ``attempted_input_tokens = optimized_tokens + tokens_saved``
          * ``num_messages = len(body["messages"])``
          * ``request_messages`` conditional on ``log_full_messages``
          * ``turn_id`` via ``compute_turn_id`` — pre-refactor only the
            Bedrock site computed this; sites 1 and 3 silently dropped it,
            breaking multi-turn-session grouping on Anthropic-SSE and
            OpenAI-via-backend traffic
          * ``transforms_applied`` list → tuple (frozen-dataclass contract)
          * ``tags or {}`` normalization
        """
        from headroom.proxy.helpers import compute_turn_id

        request_items = body.get("messages")
        turn_messages = request_items
        if request_items is None:
            request_items = body.get("contents", [])
            if isinstance(request_items, list):
                turn_messages = []
                for item in request_items:
                    if not isinstance(item, dict):
                        continue
                    parts = item.get("parts")
                    text = ""
                    if isinstance(parts, list):
                        text = "\n".join(
                            str(part.get("text"))
                            for part in parts
                            if isinstance(part, dict) and part.get("text")
                        )
                    role = "assistant" if item.get("role") == "model" else "user"
                    turn_messages.append({"role": role, "content": text})
        system = body.get("system")
        if system is None:
            system = body.get("systemInstruction")

        # ``request_items`` is ``body["messages"]`` (or ``body["contents"]``
        # for Gemini, falling back to ``[]``) — the post-compression list the
        # caller already mutated in place before finalize. When a
        # caller threads in ``original_messages`` (the pre-compression
        # snapshot), log it as ``request_messages`` and the sent body as
        # ``compressed_messages`` so the two sides stay diffable. Callers that
        # don't thread it in (gemini ``contents``, OpenAI-via-backend) keep the
        # prior behaviour: sent body under ``request_messages``, no compressed
        # side. Both sides share the ``log_full_messages`` gate.
        if not log_full_messages:
            log_request_messages = None
            log_compressed_messages = None
        elif original_messages is not None:
            log_request_messages = original_messages
            log_compressed_messages = request_items
        else:
            log_request_messages = request_items
            log_compressed_messages = None

        return cls(
            request_id=request_id,
            provider=provider,
            model=model,
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            provider_input_tokens=max(int(provider_input_tokens or 0), 0),
            output_tokens=output_tokens,
            tokens_saved=tokens_saved,
            conversation_key=conversation_key,
            conversation_tokens_saved=conversation_tokens_saved,
            conversation_baseline_tokens_saved=conversation_baseline_tokens_saved,
            savings_measure=savings_measure,
            attempted_input_tokens=optimized_tokens + tokens_saved,
            status_code=status_code,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            uncached_input_tokens=uncached_input_tokens,
            cache_inferred=cache_inferred,
            thinking_tokens=thinking_tokens,
            thinking_inferred=thinking_inferred,
            stop_reason=stop_reason,
            turn_index=turn_index,
            total_latency_ms=total_latency_ms,
            overhead_ms=overhead_ms,
            ttfb_ms=ttfb_ms,
            pipeline_timing=pipeline_timing,
            transforms_applied=tuple(transforms_applied),
            waste_signals=waste_signals,
            num_messages=len(request_items) if isinstance(request_items, list) else 0,
            turn_id=compute_turn_id(model, system, turn_messages),
            tags=tags or {},
            client=client,
            request_messages=log_request_messages,
            compressed_messages=log_compressed_messages,
        )


# ── The funnel ───────────────────────────────────────────────────────


_estimated_input_warned: set[tuple[str, str]] = set()


def _warn_estimated_input(provider: str, model: str) -> None:
    """Log once per (provider, model) when a request's input volume is an estimate.

    Every successful response from Anthropic, OpenAI and Gemini carries usage,
    so landing here on those providers means a code path dropped it. The
    request still records (fail open), but the volume it contributes is
    Headroom's tokenizer estimate, not the bill, and the coverage counters say so.
    """
    key = (str(provider), str(model))
    if key in _estimated_input_warned or len(_estimated_input_warned) >= 256:
        return
    _estimated_input_warned.add(key)
    logger.warning(
        "event=input_tokens_estimated provider=%s model=%s: no provider usage on this "
        "request; input volume recorded from Headroom's local tokenizer estimate",
        provider,
        model,
    )


def net_of_booked_input(outcome: RequestOutcome, booked: int) -> RequestOutcome:
    """``outcome``'s prompt tokens less ``booked``, the estimate its expiry
    already counted, so the turn's prompt is counted once. The estimate was
    priced as uncached input, so it is taken from the uncached share first,
    then from cache writes, then from cache reads; the priced spend can still
    run slightly high when the real prompt was cached. Output tokens are untouched
    (the expiry booked none). Never negative: an estimate above the provider's
    count stays as booked."""
    left = max(0, booked)

    def take(have: int) -> int:
        nonlocal left
        taken = min(have, left)
        left -= taken
        return have - taken

    uncached = take(outcome.uncached_input_tokens)
    writes = take(outcome.cache_write_tokens)
    reads = take(outcome.cache_read_tokens)
    # The 5m/1h split is a breakdown of cache_write_tokens: shrink it to match.
    writes_taken = outcome.cache_write_tokens - writes
    writes_5m = max(0, outcome.cache_write_5m_tokens - writes_taken)
    writes_taken -= outcome.cache_write_5m_tokens - writes_5m
    return dataclasses.replace(
        outcome,
        uncached_input_tokens=uncached,
        cache_write_tokens=writes,
        cache_read_tokens=reads,
        cache_write_5m_tokens=writes_5m,
        cache_write_1h_tokens=max(0, outcome.cache_write_1h_tokens - writes_taken),
        provider_input_tokens=max(0, outcome.provider_input_tokens - max(0, booked)),
    )


async def _book_usage_correction(handler: Any, relayed: RequestOutcome) -> None:
    """Add a late usage relay's tokens to the totals and the cost tracker. The
    request itself was booked when its turn expired, so no request, failure,
    beacon, request-log or savings counter moves; a failed late call adds
    nothing (the provider billed nothing) and only clears the estimate. The prompt the expiry estimated is
    counted once, and in the budget the estimate is replaced by the bill."""
    from headroom.proxy.project_context import get_current_project

    cost_tracker = getattr(handler, "cost_tracker", None)
    if relayed.status_code >= 400:
        if cost_tracker is not None and relayed.expiry_estimate_ref is not None:
            # A failed call is billed nothing: the estimate goes, not to zero
            # spend for the request (calls already billed keep their entries).
            commit_row()
            cost_tracker.settle_estimate(relayed.expiry_estimate_ref, relayed.model, 0)
        return
    outcome = net_of_booked_input(relayed, relayed.expiry_booked_input_tokens)
    billed = outcome.provider_input_tokens
    project = outcome.project or get_current_project()
    record = getattr(handler.metrics, "record_usage_correction", None)
    if record is not None:
        await record(
            outcome.provider,
            model=outcome.model,
            project=project,
            client=outcome.client,
            attribution=_outcome_attribution(outcome, project),
            input_tokens=billed,
            output_tokens=outcome.output_tokens,
            cache_read_tokens=outcome.cache_read_tokens,
            cache_write_tokens=outcome.cache_write_tokens,
            cache_write_5m_tokens=outcome.cache_write_5m_tokens,
            cache_write_1h_tokens=outcome.cache_write_1h_tokens,
            uncached_input_tokens=outcome.uncached_input_tokens,
            cache_inferred=outcome.cache_inferred,
            input_provider_reported=billed > 0,
        )
    if cost_tracker is not None:
        cost_tracker.record_tokens(
            outcome.model,
            0,
            billed,
            cache_read_tokens=outcome.cache_read_tokens,
            cache_write_tokens=outcome.cache_write_tokens,
            cache_write_5m_tokens=outcome.cache_write_5m_tokens,
            cache_write_1h_tokens=outcome.cache_write_1h_tokens,
            uncached_tokens=outcome.uncached_input_tokens,
            cache_inferred=outcome.cache_inferred,
            output_tokens=outcome.output_tokens,
            provider_reported=billed > 0,
            count_request=False,
            book_cost=False,  # the budget is booked below, from the full usage
            tier_prompt_tokens=relayed.provider_input_tokens,
        )
    if cost_tracker is not None and relayed.expiry_estimate_ref is None:
        # The estimate is in another replica's budget (or was kept): add only
        # the spend beyond it.
        cost_tracker.book_beyond_estimate(
            relayed.model,
            relayed.expiry_booked_input_tokens,
            relayed.provider_input_tokens,
            cache_read_tokens=relayed.cache_read_tokens,
            cache_write_tokens=relayed.cache_write_tokens,
            uncached_tokens=relayed.uncached_input_tokens,
            output_tokens=relayed.output_tokens,
            cache_inferred=relayed.cache_inferred,
        )
    if cost_tracker is not None and relayed.expiry_estimate_ref is not None:
        cost_tracker.settle_estimate(
            relayed.expiry_estimate_ref,
            relayed.model,
            relayed.provider_input_tokens,
            cache_read_tokens=relayed.cache_read_tokens,
            cache_write_tokens=relayed.cache_write_tokens,
            uncached_tokens=relayed.uncached_input_tokens,
            output_tokens=relayed.output_tokens,
            cache_inferred=relayed.cache_inferred,
        )
    logger.info(
        "event=usage_correction request_id=%s provider=%s model=%s in=%d out=%d",
        log_token(outcome.request_id),
        log_token(outcome.provider),
        log_token(outcome.model),
        billed,
        outcome.output_tokens,
    )


#: Request-log tags that name the harness in ``/stats``' ``agent_usage``
#: (``server._classify_agent_from_log``). That section is shown to every
#: caller, network ones included, so a label never writes these tags: a
#: replaced ``client`` resolver or a ``stack`` label could name a machine or a
#: person there. Labels reach ``by_dimension``, which the stats gate hides.
_AGENT_USAGE_TAGS: frozenset[str] = frozenset({"client", "stack", "headroom-stack"})


def _discovered_project(project: str, resolved: str | None) -> bool:
    """Whether the legacy ``project`` names a project the resolved label does not.

    Both are decoded exactly once, so they compare as they are. Only a handler
    that found a different project (Codex project context) replaces the label.
    """
    return resolved is None or project != resolved


def _outcome_attribution(outcome: RequestOutcome, project: str | None) -> dict[str, str]:
    """The labels ``outcome`` books; ``project`` is its legacy project."""
    from headroom.proxy.attribution import (
        _builtin_label_applies,
        dimension_enabled,
        get_current_attribution,
        merge_attribution,
        normalize_attribution,
    )

    # Every attribution label for this request: what the middleware resolved,
    # then what the handler knew, then the two legacy fields, so a project the
    # handler identified late (Codex project context) wins over the header.
    # The legacy fields win because ``projects`` and the ledger's ``client``
    # key book them too, and the two spellings must not disagree. A dimension
    # the operator turned off (``-client``) is still left out, and one whose
    # resolver an extension replaced keeps the label that resolver gave. The
    # legacy ``projects`` map and ledger ``client`` key still book what the
    # proxy detected.
    # What a handler supplies obeys the same switches as what it binds: a
    # dimension that is off, or removed with ``-name``, is not booked from it.
    handler_labels = {
        name: label
        for name, label in normalize_attribution(outcome.attribution).items()
        if dimension_enabled(name)
    }
    bound_labels = get_current_attribution()
    return merge_attribution(
        bound_labels,
        handler_labels,
        {"project": project}
        if project
        and _discovered_project(project, bound_labels.get("project"))
        and _builtin_label_applies("project")
        else None,
        {"client": outcome.client} if outcome.client and _builtin_label_applies("client") else None,
    )


async def emit_request_outcome(handler: Any, outcome: RequestOutcome) -> None:
    """Single funnel for per-request bookkeeping. The contract.

    Owns the downstream effects in canonical order:

      0. ``telemetry.session.record_outcome(...)`` — anonymous session beacon
         (opt-in, no-op unless ``HEADROOM_TELEMETRY`` is on). Runs ahead of the
         5xx guard below so session error rates see upstream failures.
      1. ``handler.metrics.record_request(...)`` — Prometheus / SavingsTracker
      2. ``handler.cost_tracker.record_tokens(...)`` — cost dashboard
         (skipped when cost_tracker is None, i.e. ``--no-cost``)
      3. ``handler.logger.log(RequestLog(...))`` — per-request log feed
         (skipped when logger is None, i.e. ``--no-request-logging``)
      4. structured PERF log line — consumed by ``headroom perf``

    A rejected outcome (``status_code >= 400``, e.g. a 429 rate limit or a 529
    surfaced after retry exhaustion) short-circuits before effects 1-4: it
    records the request under the counter that names what happened and returns,
    so a turn the provider never billed cannot feed the success stats.

    Takes the handler as a free argument rather than ``self`` so this
    function is callable from:
    * ``HeadroomProxy._record_request_outcome`` (production)
    * any test dummy that has the three required attributes
      (``metrics``, ``cost_tracker``, optionally ``logger``)
    * any provider handler mixin

    The handler argument is structurally typed (duck-typed); no formal
    Protocol — the requirement is simply that ``handler.metrics`` exists
    and is awaitable-compatible. We could lift this to a typing.Protocol
    if/when another contract surface emerges, but YAGNI.
    """
    from headroom.copilot_auth import consume_request_routed_to_copilot
    from headroom.proxy.attribution import (
        _builtin_label_applies,
        booking_attribution,
        enabled_dimensions,
        get_current_conversation,
    )
    from headroom.proxy.cost import _summarize_transforms
    from headroom.proxy.models import RequestLog
    from headroom.proxy.project_context import get_current_project
    from headroom.proxy.savings_attribution import (
        encode,
        from_tags,
        public_tags,
        timings_from_tags,
    )
    from headroom.telemetry.session import record_outcome

    stop_if_withdrawn()

    # GitHub Copilot: requests routed to the Copilot API travel on the OpenAI or
    # Anthropic wire, so the handlers stamp the wire provider. Relabel to
    # "copilot" here — the single outcome funnel — so the dashboard shows the
    # real upstream instead of "openai"/"anthropic". Keyed on the per-request
    # flag set in build_copilot_upstream_url; never touches non-Copilot traffic.
    # Done before the 5xx guard so a failed Copilot request is attributed too.
    # consume_* reads AND clears the flag (called unconditionally via short-circuit
    # order) so it cannot leak onto a later outcome in the same execution context.
    if consume_request_routed_to_copilot() and outcome.provider in ("openai", "anthropic"):
        import dataclasses

        outcome = dataclasses.replace(outcome, provider="copilot")

    if outcome.usage_correction:
        await _book_usage_correction(handler, outcome)
        return

    # 0. Anonymous session beacon. Opt-in and a no-op unless HEADROOM_TELEMETRY
    #    is explicitly on, in which case it folds this outcome into an in-memory
    #    per-session aggregate and POSTs one content-free event when the session
    #    goes idle (off-thread — see telemetry.session.post_session_event).
    #
    #    Placed before the 5xx short-circuit, for the same reason the Copilot
    #    relabel above is: a session's failure count has to see upstream
    #    failures, and per-session error rate is exactly the signal that shows a
    #    provider going flaky for real users. Everything below this point is
    #    success-only bookkeeping.
    #
    #    Synchronous but allocation-light, and swallows its own exceptions — the
    #    beacon must never add latency to, or take down, the request path.
    record_outcome(outcome)

    if outcome.savings_measure is not None:
        # Only a request the provider served becomes the next one's baseline.
        get_item_ledger().settle(outcome.savings_measure, succeeded=outcome.status_code < 400)

    # A rejected turn must not feed the savings/cost/log success stats; that
    # would let a request the provider never billed inflate the save-rate.
    # Record it under the counter that names what happened, and stop.
    #
    # This covers 4xx as well as 5xx. A 4xx is an error the PROXY served but the
    # PROVIDER did not: nothing was generated, so nothing was billed, so
    # compression on that turn saved exactly nothing. Counting it anyway is not a
    # rounding error — measured on a real session where 143 of 300 turns came
    # back 429 ("Usage credits are required for fast mode"), 46.5% of the
    # headline `total_saved` was compression on turns Anthropic rejected, and
    # `requests.rate_limited` still read 0 because only Headroom's own limiter
    # ever incremented it. The 60M `tokens.input` and the $8.90 compression
    # savings shown against a $2.26 measured spend came from the same place.
    #
    # 429 goes to record_rate_limited rather than record_failed: an upstream rate
    # limit is the one 4xx a user is expected to act on (back off, raise a cap),
    # and folding it into a generic failure count hides exactly that. Both
    # counters are already exported and neither feeds savings.
    #
    # source="upstream": this funnel only ever sees a 429 the PROVIDER returned.
    # Headroom's own limiter rejects before a request is ever sent and records
    # source="headroom" from the handler. The two are acted on differently —
    # raise our cap vs. back off / shard keys — so they must stay separable
    # (issue #3696). ``outcome.provider`` is the already-Copilot-relabelled
    # value, matching every other provider-labelled metric on this path.
    if outcome.status_code >= 400:
        if outcome.status_code == 429:
            await handler.metrics.record_rate_limited(provider=outcome.provider, source="upstream")
        else:
            await handler.metrics.record_failed(provider=outcome.provider)
        return

    # How plugin condensing went (skill listing, tool descriptions): counted
    # per request and per conversation for /stats and /stats/savings.
    get_condense_outcomes().record(outcome.conversation_key, outcome.tags)

    # Output-shaping savings ledger (counterfactual estimator). The shaper
    # tags each request's (arm, stratum) onto ``transforms_applied``; feed the
    # observed output tokens to the recorder so it can produce an honest
    # reduction estimate. Best-effort: never let bookkeeping break a response.
    output_tokens_saved_est = 0
    # High end of the range when the saving is modelled from benchmark factors;
    # equal to the point estimate otherwise. Only the lifetime totals carry it.
    output_tokens_saved_high_est = 0
    if any(str(t).startswith("output_shaper:") for t in outcome.transforms_applied):
        try:
            from headroom.proxy.output_savings import get_recorder

            _rec = get_recorder()

            shaped_output = (
                outcome.output_tokens
                if outcome.shaped_output_tokens is None
                else outcome.shaped_output_tokens
            )

            def _record_and_estimate() -> tuple[int, int]:
                _rec.record_from_labels(outcome.transforms_applied, shaped_output)
                return _rec.request_savings_range(outcome.transforms_applied, shaped_output)

            # Both calls take the recorder lock, and the every-Nth record also
            # does a full read-modify-write of the ledger file — run them
            # together off the event loop (#18) so a slow flush can't stall it.
            output_tokens_saved_est, output_tokens_saved_high_est = await asyncio.to_thread(
                _record_and_estimate
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(
                "Output savings record/estimate failed for request %s; booking 0: %s",
                outcome.request_id,
                describe_exception(exc),
            )

    stop_if_withdrawn()  # the row went to another replica during that await

    # Project attribution: explicit outcome field wins, else the value the
    # HTTP middleware / WS accept captured from ``X-Headroom-Project``.
    project = outcome.project or get_current_project()

    attribution = _outcome_attribution(outcome, project)

    # Savings that are new to this conversation: the part of this request's
    # removal priced as fresh input. Falls back to ``tokens_saved`` on paths
    # that do not distinguish. See ``conversation_savings``.
    novel_tokens_saved = get_conversation_savings().novel(
        outcome.conversation_key,
        outcome.conversation_tokens_saved,
        outcome.conversation_baseline_tokens_saved,
        floor=outcome.conversation_floor_tokens_saved,
    )
    parts_replayed = 0
    if novel_tokens_saved is None:
        novel_tokens_saved = outcome.tokens_saved
        if outcome.conversation_parts:
            novel_tokens_saved -= min(
                novel_tokens_saved, sum(p[4] for p in outcome.conversation_parts)
            )
            for key, cap, baseline, floor, saved in outcome.conversation_parts:
                novel = get_conversation_savings().novel(key, cap, baseline, floor=floor) or 0
                novel_tokens_saved += novel
                parts_replayed += max(0, min(saved, cap) - novel)
    # The part of this request's removal that an earlier turn already made.
    # The request really is that much smaller, so it stays in the token
    # totals; but it would have sat in the cached prefix, so it is PRICED
    # there (a cache read while the cache is warm) instead of as fresh input.
    # Measured from ``tokens_saved``, the wire figure for this request, so a
    # session-end residual that removed nothing books nothing; capped at the
    # running total, so a turn that carries a deferred frame's savings (the
    # Responses WebSocket) cannot book the standing removal twice.
    replayed_tokens_saved = 0
    if outcome.conversation_key and outcome.conversation_tokens_saved is not None:
        standing = min(outcome.tokens_saved, int(outcome.conversation_tokens_saved))
        replayed_tokens_saved = max(0, standing - novel_tokens_saved)
    replayed_tokens_saved += parts_replayed
    booked_tokens_saved = novel_tokens_saved + replayed_tokens_saved

    # Outcome stage: hand the meter's reading to any pipeline extension that
    # adapts to it — a ceiling that was hit, an effort setting that did or did
    # not pay off. The snapshot is frozen, so an extension can learn from the
    # measurement without being able to rewrite it: extensions declare what
    # they did, the core records what happened, and attribution is the core's
    # arithmetic over both.
    #
    # Emitted after the novel share is known, so an extension reads the same
    # per-request savings the running totals book instead of parsing PERF lines.
    #
    # Best-effort: a handler without a pipeline manager, or an extension that
    # raises, must not affect the response or the stats below.
    _pipeline = getattr(handler, "pipeline_extensions", None)
    if _pipeline is not None and getattr(_pipeline, "enabled", False):
        try:
            from headroom.pipeline import OutcomeSnapshot, PipelineStage

            _pipeline.emit(
                PipelineStage.OUTCOME_OBSERVED,
                operation="proxy.outcome",
                request_id=outcome.request_id,
                provider=outcome.provider,
                model=outcome.model,
                outcome=OutcomeSnapshot(
                    request_id=outcome.request_id,
                    provider=outcome.provider,
                    model=outcome.model,
                    output_tokens=outcome.output_tokens,
                    thinking_tokens=outcome.thinking_tokens,
                    thinking_inferred=outcome.thinking_inferred,
                    stop_reason=outcome.stop_reason,
                    input_tokens=outcome.provider_input_tokens or outcome.optimized_tokens,
                    cache_read_tokens=outcome.cache_read_tokens,
                    cache_write_tokens=outcome.cache_write_tokens,
                    turn_index=outcome.turn_index,
                    transforms_applied=tuple(str(t) for t in (outcome.transforms_applied or ())),
                    tokens_saved=outcome.tokens_saved,
                    novel_tokens_saved=novel_tokens_saved,
                    attribution=attribution,
                    # The handler's key when it derived one; else the conversation
                    # the client named (Claude Code's session id), for reporting.
                    conversation_key=outcome.conversation_key or get_current_conversation(),
                    original_tokens=outcome.original_tokens,
                    output_tokens_saved=output_tokens_saved_est,
                ),
            )
        except Exception:  # noqa: BLE001 - telemetry must never break a response
            logger.debug("OUTCOME_OBSERVED emit failed", exc_info=True)

    # Tool-schema savings (deferral + turn-hook tool shrink) live in per-request
    # tags and never move tok_before/after; aggregate them into Metrics so the
    # session summary / cost summary / all-layers total can surface the layer.
    tool_search_saved = tool_schema_saved_from_tags(outcome.tags or {})
    savings_breakdown = from_tags(outcome.tags)

    # Stage timings contributed from OUTSIDE the handler, folded in here rather
    # than in each handler so every provider picks them up from one place.
    #
    # The handler's own timings win a name collision, which cannot happen while
    # extension stages carry the ``ext:`` prefix but is the safe way round if
    # that ever changes: a plugin must not be able to overwrite a measurement
    # the pipeline made of itself.
    extension_timing = timings_from_tags(outcome.tags)
    pipeline_timing = (
        {**extension_timing, **(outcome.pipeline_timing or {})}
        if extension_timing
        else outcome.pipeline_timing
    )

    # Billed input volume. Prefer the provider's own count where it reported one
    # — that is what the invoice charges for, and it is the number cache math is
    # already expressed in. Falls back to our local ``optimized_tokens`` when the
    # provider stayed silent (streaming without usage, or a non-reporting
    # backend), which is the pre-split behaviour for every handler.
    #
    # Deliberately NOT used for any delta: differencing this against
    # ``original_tokens`` mixes tokenizer scales. See the field docs.
    input_provider_reported = outcome.provider_input_tokens > 0 or outcome.provider_input_reported
    billed_input_tokens = (
        outcome.provider_input_tokens if input_provider_reported else outcome.optimized_tokens
    )
    if not input_provider_reported and billed_input_tokens > 0:
        _warn_estimated_input(outcome.provider, outcome.model)

    # 1. Prometheus / SavingsTracker. OpenTelemetry attributes read the labels
    #    booked here, late discoveries included (see booking_attribution).
    with booking_attribution(attribution):
        await handler.metrics.record_request(
            provider=outcome.provider,
            model=outcome.model,
            input_tokens=billed_input_tokens,
            output_tokens=outcome.output_tokens,
            tokens_saved=booked_tokens_saved,
            replayed_tokens_saved=replayed_tokens_saved,
            latency_ms=outcome.total_latency_ms,
            cached=outcome.cache_hit,
            overhead_ms=outcome.overhead_ms,
            ttfb_ms=outcome.ttfb_ms,
            pipeline_timing=pipeline_timing,
            waste_signals=outcome.waste_signals,
            cache_read_tokens=outcome.cache_read_tokens,
            cache_write_tokens=outcome.cache_write_tokens,
            cache_write_5m_tokens=outcome.cache_write_5m_tokens,
            cache_write_1h_tokens=outcome.cache_write_1h_tokens,
            uncached_input_tokens=outcome.uncached_input_tokens,
            attempted_input_tokens=outcome.attempted_input_tokens,
            output_tokens_saved=output_tokens_saved_est,
            output_tokens_saved_high=output_tokens_saved_high_est,
            project=project,
            client=outcome.client,
            attribution=attribution,
            tool_search_saved=tool_search_saved,
            local_input_tokens=outcome.optimized_tokens,
            savings_attribution=savings_breakdown,
            # Already handed to the cost tracker below; the metrics path needs it
            # too now that it prices savings cache-aware. An inferred write is the
            # same tokens as `uncached_input_tokens` and carries no write premium,
            # so counting it as a write would both double it and apply a premium
            # OpenAI never charges.
            cache_inferred=outcome.cache_inferred,
            input_provider_reported=input_provider_reported,
        )

    # 2. Cost tracker (optional).
    cost_tracker = getattr(handler, "cost_tracker", None)
    if cost_tracker is not None:
        cost_tracker.record_tokens(
            outcome.model,
            booked_tokens_saved,
            billed_input_tokens,
            cache_read_tokens=outcome.cache_read_tokens,
            cache_write_tokens=outcome.cache_write_tokens,
            cache_write_5m_tokens=outcome.cache_write_5m_tokens,
            cache_write_1h_tokens=outcome.cache_write_1h_tokens,
            uncached_tokens=outcome.uncached_input_tokens,
            cache_inferred=outcome.cache_inferred,
            output_tokens=outcome.output_tokens,
            # Same figure already handed to metrics.record_request above. The
            # cost tracker feeds the dashboard's per-model table, which read
            # compression only while its own headline counted both layers.
            tool_schema_saved=tool_search_saved,
            replayed_saved=replayed_tokens_saved,
            provider_reported=input_provider_reported,
            # Prices the tool savings as metrics.record_request does above.
            provider=outcome.provider,
            # The savings tier follows the local count too, as it does for
            # metrics.record_request; spend stays on the billed count above.
            local_tokens=outcome.optimized_tokens,
            budget_ref=outcome.request_id,
        )

    # 3. Per-request log (optional). The ``client`` outcome field is
    #    copied into ``tags["client"]`` so the dashboard's existing
    #    tag-based filtering surfaces per-harness slicing for free —
    #    no new RequestLog column needed. The original ``outcome.tags``
    #    dict is not mutated (frozen dataclass + defensive copy).
    request_logger = getattr(handler, "logger", None)
    if request_logger is not None:
        log_tags = public_tags(outcome.tags)
        # The ``project`` tag is what the proxy detected, as it always was,
        # except for a dimension the operator listed: there the tag is its
        # resolver's label, so a replaced resolver shows here too. A label a
        # client merely named through ``labels`` does not. The ``client`` tag
        # is always the harness the proxy detected (see _AGENT_USAGE_TAGS).
        listed = enabled_dimensions()
        detected_client = (
            attribution.get("client")
            if "client" in listed and _builtin_label_applies("client")
            else None
        )
        client_tag = outcome.client or detected_client
        if client_tag:
            log_tags["client"] = client_tag
        project_tag = (attribution.get("project") if "project" in listed else None) or project
        if project_tag:
            log_tags["project"] = project_tag
        for dimension, label in attribution.items():
            # The stats reader sums these tags as savings, so only the proxy
            # writes them: a label of the same name never reaches them.
            if dimension in TOOL_SCHEMA_SAVINGS_TAGS or dimension in _AGENT_USAGE_TAGS:
                continue
            # A listed dimension's label is its resolver's, which outranks the
            # ``X-Headroom-<name>`` tag a client sent under the same key,
            # whatever the dimension's spelling (``user_id`` included).
            if dimension in listed:
                log_tags[dimension] = label
            else:
                log_tags.setdefault(dimension, label)
        request_logger.log(
            RequestLog(
                request_id=outcome.request_id,
                # Request logs are consumed by browsers in arbitrary time zones.
                # Include the UTC offset so relative-age calculations represent
                # the same instant regardless of where the proxy runs.
                timestamp=datetime.now(timezone.utc).isoformat(),
                provider=outcome.provider,
                model=outcome.model,
                input_tokens_original=outcome.original_tokens,
                input_tokens_optimized=outcome.optimized_tokens,
                output_tokens=outcome.output_tokens,
                tokens_saved=outcome.tokens_saved,
                savings_percent=outcome.savings_pct,
                optimization_latency_ms=outcome.overhead_ms,
                total_latency_ms=outcome.total_latency_ms,
                tags=log_tags,
                cache_hit=outcome.cache_hit,
                cache_read_tokens=outcome.cache_read_tokens,
                cache_write_tokens=outcome.cache_write_tokens,
                uncached_input_tokens=outcome.uncached_input_tokens,
                provider_input_tokens=outcome.provider_input_tokens,
                transforms_applied=list(outcome.transforms_applied),
                savings_breakdown=savings_breakdown,
                waste_signals=outcome.waste_signals,
                request_messages=outcome.request_messages,
                compressed_messages=outcome.compressed_messages,
                turn_id=outcome.turn_id,
            )
        )

    # 4. Structured PERF log line. ``client=X`` is appended only when
    #    a harness was identified — keeps the unidentified-traffic
    #    line unchanged, and gives ``headroom perf --client X``
    #    parsers a clean key to filter on.
    client_part = f" client={log_token(outcome.client)}" if outcome.client else ""
    # Only when it differs: on every path that reports novel-only savings the
    # two are equal and a second identical number is noise.
    novel_part = (
        f"tok_novel={novel_tokens_saved} " if novel_tokens_saved != outcome.tokens_saved else ""
    )
    # ``cached=1`` marks a turn answered from Headroom's own response cache.
    # Such a turn never contacts the upstream, so it has no outbound_request
    # line, no upstream stage timings, and all-zero token counters — which
    # made it indistinguishable in the logs from a turn that died silently
    # (#3019). Appended only on a hit, so every other PERF line is unchanged
    # and existing parsers keep working (``_parse_kv`` reads trailing
    # key=value pairs after ``transforms=`` the same way it reads
    # ``client=``).
    cached_part = " cached=1" if outcome.from_response_cache else ""
    # Tool-schema DEFERRAL savings can't move tok_before/after (those count messages
    # only), so a tool-heavy turn shows tok_saved=0 while genuinely saving thousands of
    # tool-definition tokens. `tool_saved` carries that component and `total_saved` is
    # the sum every user-facing surface reports — see tool_schema_savings_policy for why
    # compaction is already inside tok_saved and must not be added twice.
    tool_saved = tool_schema_saved_from_tags(outcome.tags or {})
    total_saved = headline_tokens_saved(outcome.tokens_saved, outcome.tags or {})
    encoded_savings = encode(savings_breakdown)
    logger.info(
        f"[{outcome.perf_request_id or outcome.request_id}] PERF "
        f"model={log_token(outcome.model)} msgs={outcome.num_messages} "
        f"tok_before={outcome.original_tokens} tok_after={outcome.optimized_tokens} "
        f"tok_saved={outcome.tokens_saved} "
        f"{novel_part}"
        f"tok_inflated={outcome.tokens_inflated} "
        f"tool_saved={tool_saved} "
        f"total_saved={total_saved} "
        f"cache_read={outcome.cache_read_tokens} cache_write={outcome.cache_write_tokens} "
        f"cache_hit_pct={outcome.cache_hit_pct} "
        f"opt_ms={outcome.overhead_ms:.0f} "
        f"total_ms={outcome.total_latency_ms:.0f} "
        f"tok_out={outcome.output_tokens} "
        f"ttfb_ms={outcome.ttfb_ms:.0f} "
        f"savings={encoded_savings} "
        f"transforms={_summarize_transforms(list(outcome.transforms_applied))}"
        f"{client_part}"
        f"{cached_part}"
    )
