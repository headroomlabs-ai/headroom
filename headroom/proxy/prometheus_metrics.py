"""Prometheus-compatible metrics for the Headroom proxy.

Tracks request counts, token usage, latency, overhead, TTFB,
per-transform timing, waste signals, prefix cache stats, and
cumulative savings history.

Extracted from server.py for maintainability.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Hashable, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from headroom.observability import HeadroomOtelMetrics
    from headroom.proxy.cost import CostTracker

from headroom import savings_ledger
from headroom.observability import get_otel_metrics
from headroom.proxy.row_write import commit_row
from headroom.proxy.savings_attribution import UNFOLDED_SOURCES, event_count
from headroom.proxy.savings_tracker import SavingsTracker, estimate_request_savings_usd

logger = logging.getLogger("headroom.proxy")

# Sentinel label value that models past MAX_DISTINCT_MODELS collapse into, so
# client-supplied model cardinality stays bounded (see record_request).
_OTHER_MODEL = "other"
_MAX_MODEL_LENGTH = 128

# Same idea for inbound request paths (see record_inbound_request). ``path`` is
# client-controlled and effectively unbounded — ID-bearing passthrough routes
# such as ``/v1/files/{id}`` or ``/v1/responses/{id}`` mint a distinct key per
# request. Past this many distinct paths, further paths collapse into
# ``_OTHER_PATH`` so the counter (and its exported Prometheus series) can't grow
# without bound. The cap sits well above a proxy's real route count.
MAX_DISTINCT_PATHS = 256
_OTHER_PATH = "other"

# Same idea for savings attribution rows (see record_request). Source names come
# from extensions and turn hooks, so one that mints a name per request would grow
# savings_by_source, and its three exported series, without bound. Past this many
# rows, new sources are summed into ``_OTHER_SOURCE``: only the name is lost,
# never a token or a dollar. As in the per-request ledger, ``UNFOLDED_SOURCES``
# never fold: the documented headline query selects ``source="tool_search"``.
MAX_DISTINCT_SAVINGS_ROWS = 256
_OTHER_SOURCE = "other"

# Recent prompt-cache misses kept for /stats (one row per attributed miss, no
# content). Enough to read a session's last few misses, small enough to embed.
CACHE_MISS_RECENT_LIMIT = 50

# Closed label set for headroom_requests_rate_limited_total{source}. Two 429s
# mean opposite things to an operator: "headroom" is OUR limiter refusing the
# request (raise the cap), "upstream" is the provider refusing it (back off or
# shard keys). Before #3615 only the first could ever increment this counter;
# the outcome funnel now routes provider 429s here too, so the split has to be
# queryable instead of silently merged. Closed set => bounded cardinality, and
# both series are exported from startup so a rate() never goes from absent to
# present mid-incident.
RATE_LIMIT_SOURCE_HEADROOM = "headroom"
RATE_LIMIT_SOURCE_UPSTREAM = "upstream"
RATE_LIMIT_SOURCES = (RATE_LIMIT_SOURCE_HEADROOM, RATE_LIMIT_SOURCE_UPSTREAM)

# Bucket for a failure with no attributed provider. Also seeded at zero so
# headroom_requests_failed_total always exports at least one sample.
_PROVIDER_UNKNOWN = "unknown"


def _valid_model_key(model: str) -> bool:
    return len(model) <= _MAX_MODEL_LENGTH and not any(
        ord(char) < 32 or 127 <= ord(char) < 160 for char in model
    )


def _rate_limit_source(source: str | None) -> str:
    """Clamp ``source`` to the closed label set, defaulting to Headroom's limiter.

    Defaults to ``headroom`` because that is what this counter meant for its
    whole life before the outcome funnel started feeding it upstream 429s: an
    un-updated caller keeps the historical reading rather than inventing a new
    label value.
    """
    return source if source in RATE_LIMIT_SOURCES else RATE_LIMIT_SOURCE_HEADROOM


def _escape_label_value(value: str) -> str:
    # The /metrics body is emitted whole with .encode("utf-8") (server.py). A
    # client-supplied value can be a valid str that is not UTF-8-encodable — a
    # lone surrogate decoded from a JSON model id — which raises in the response
    # encoder and 500s every scrape, not just its own line. Drop un-encodable
    # code points before escaping so one malformed request can't down the
    # endpoint. Byte-identical for encodable values, including non-ASCII.
    value = value.encode("utf-8", "replace").decode("utf-8")
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: dict[str, str] | None = None) -> str:
    if not labels:
        return ""

    rendered = ",".join(
        f'{key}="{_escape_label_value(str(value))}"' for key, value in sorted(labels.items())
    )
    return f"{{{rendered}}}"


def _append_metric(
    lines: list[str],
    *,
    name: str,
    metric_type: str,
    help_text: str,
    value: int | float,
    labels: dict[str, str] | None = None,
) -> None:
    lines.extend(
        [
            f"# HELP {name} {help_text}",
            f"# TYPE {name} {metric_type}",
            f"{name}{_format_labels(labels)} {value}",
            "",
        ]
    )


# The proxy persists savings state on every request. Batch that write so a busy
# event loop isn't blocked re-serializing + fsyncing the whole history each time;
# the tracker still flushes on graceful shutdown (see HeadroomProxy.shutdown).
PROXY_SAVINGS_FLUSH_EVERY = 25


class PrometheusMetrics:
    """Prometheus-compatible metrics."""

    def __init__(
        self,
        savings_tracker: SavingsTracker | None = None,
        cost_tracker: CostTracker | None = None,
        otel_metrics: HeadroomOtelMetrics | None = None,
        stateless: bool = False,
    ):
        # Stateless mode: keep live in-memory metrics but never write the
        # durable savings files (proxy_savings.json, savings_events.jsonl).
        self._stateless = stateless
        self.requests_total = 0
        self.requests_by_provider: dict[str, int] = defaultdict(int)
        self.requests_by_model: dict[str, int] = defaultdict(int)
        # Set once when requests_by_model first reaches MAX_DISTINCT_MODELS, so the
        # cardinality-cap warning fires exactly once instead of per request.
        self._model_cardinality_warned = False
        # Populated via X-Headroom-Stack header (TS SDK adapters, etc.)
        self.requests_by_stack: dict[str, int] = defaultdict(int)
        self.requests_cached = 0
        self.requests_rate_limited = 0
        # Seeded with both sources at zero so /metrics exports the full series
        # set from the first scrape; ``requests_rate_limited`` stays the
        # unlabelled total that /stats and the session summary read.
        self.requests_rate_limited_by_source: dict[str, int] = dict.fromkeys(RATE_LIMIT_SOURCES, 0)
        self.requests_failed = 0
        # Per-provider failure attribution. #3615 moved 4xx out of the success
        # funnel, which also took them out of ``requests_by_provider`` (only
        # record_request touches that), leaving Prometheus with no way to tell
        # which upstream was failing. Kept alongside the unlabelled total.
        #
        # Seeded with the "unknown" bucket at zero so the metric always exports
        # at least one sample. Before this counter carried a label it was always
        # present as a bare ``headroom_requests_failed_total 0``; a labelled map
        # that starts empty would emit NO sample on a healthy proxy, which turns
        # the documented failure-rate query into an empty vector (an empty
        # numerator makes the whole expression empty, so the panel reads
        # "No data" instead of 0%) and would make ``absent()`` alerts fire on
        # healthy proxies. "unknown" is a real bucket -- record_failed uses it
        # when no provider is attributed -- so seeding it invents no provider.
        self.requests_failed_by_provider: dict[str, int] = defaultdict(int, {_PROVIDER_UNKNOWN: 0})
        self.inbound_requests_total = 0
        self.inbound_requests_completed = 0
        self.inbound_requests_active = 0
        self.inbound_requests_by_method: dict[str, int] = defaultdict(int)
        self.inbound_requests_by_path: dict[str, int] = defaultdict(int)
        self._path_cardinality_warned = False
        self.inbound_responses_by_status: dict[str, int] = defaultdict(int)

        self.tokens_input_total = 0
        # Of tokens_input_total: how much is the provider's own billed count
        # versus Headroom's local tokenizer estimate (provider reported no
        # usage, or the path never parsed it). Reported beside every input
        # total so nobody reads an estimate as the bill.
        self.tokens_input_provider_reported_total = 0
        self.tokens_input_estimated_total = 0
        self.requests_input_provider_reported = 0
        self.requests_input_estimated = 0
        self.tokens_output_total = 0
        self.tokens_saved_total = 0
        # Tool-schema savings (deferral + turn-hook tool shrink), aggregated from
        # per-request tags. Tracked apart from tokens_saved_total (which is message
        # compression only — tool bytes never move tok_before/after) so every sink
        # can surface the tool-schema layer instead of silently dropping it.
        self.tool_search_saved_total = 0
        # Sum of tokens we actually attempted to compress across the
        # session: extracted units that passed all gates + tool-schema
        # tokens we ran compaction against. Excludes prefix-frozen
        # content (instructions, user/system messages, prior turns).
        # This is the right denominator for an "active compression
        # ratio" — what fraction of the compressible-eligible tokens
        # did we actually save?
        self.attempted_input_tokens_total = 0

        # Per-strategy compression counters. Populated lazily as we see
        # each strategy tag — no hardcoded list of strategies; the keys
        # come from ContentRouter's `CompressionStrategy.value` and
        # SmartCrusher's literal `"smart_crusher"`. The forcing
        # function for catching strategy-level silent regressions:
        # if SmartCrusher events drop to zero in production, the
        # `headroom_compressions_total{strategy="smart_crusher"}`
        # counter shows it on day 1, not week 3.
        self.compressions_by_strategy: dict[str, int] = defaultdict(int)
        self.tokens_saved_by_strategy: dict[str, int] = defaultdict(int)

        # Per-extension token savings, keyed by the extension-supplied
        # ``key``. Populated lazily by ``record_extension_savings`` — no
        # hardcoded list of extensions. Proxy extensions report the tokens
        # they saved so per-extension contribution is observable via /stats,
        # mirroring the per-strategy compression breakdown above.
        self.extension_savings: dict[str, int] = defaultdict(int)
        # Named savings attribution; realized and projected rows stay separate.
        self.savings_by_source: dict[str, dict[str, str | int | float | bool]] = {}
        self._savings_source_cardinality_warned = False

        # Fail-open compression failures, keyed by reason ("timeout",
        # "error"). The proxy fails open on any optimization error so the
        # request still succeeds; without this counter the failure is only
        # visible as a log line. Splitting timeout from other errors tells us
        # whether the compression budget is too tight vs. a real bug.
        self.compression_failed_by_reason: dict[str, int] = defaultdict(int)

        # Upstream transport failures on the streaming path, keyed by provider.
        # Raised when every connect retry is exhausted and the proxy synthesizes
        # its own error response instead of forwarding an upstream status. That
        # path emits no upstream status code to attribute the failure to, so
        # without this counter it is invisible in metrics and survives only as a
        # log line.
        self.upstream_connection_errors_by_provider: dict[str, int] = defaultdict(int)

        # Kompress size-gate outcomes, keyed by outcome ("within",
        # "exceeded"). The gate routes oversized blocks away from ML
        # compression (ContentRouter._kompress_max_tokens, #1171). This
        # counter proves whether the gate ever fires on live traffic.
        self.kompress_size_gate_by_outcome: dict[str, int] = defaultdict(int)

        # Timeout-debt quarantine events. ``activated`` means a request timed
        # out while its worker kept running; ``skipped`` means later work was
        # rejected before executor admission behind that worker.
        self.compression_quarantine_by_event: dict[str, int] = defaultdict(int)

        # These counters are mutated from compression worker threads and the
        # event-loop thread, while export()/reset_runtime() read and clear them.
        # asyncio.Lock can't be taken off-loop, so guard them with a plain
        # threading.Lock, mirroring _stage_timing_lock below. Without it a
        # first-time key insert can race an export iteration ("dictionary
        # changed size during iteration") and concurrent increments can be
        # lost.
        self._obs_counter_lock = threading.Lock()

        # Codex WebSocket compression observability. These are intentionally
        # aggregate counters/sums, not per-unit storage, so /stats can answer
        # routing questions without growing with traffic volume.
        self.codex_ws_units_total = 0
        self.codex_ws_units_modified_total = 0
        self.codex_ws_units_to_kompress_total = 0
        self.codex_ws_units_kompress_attempted_total = 0
        self.codex_ws_units_by_strategy: dict[str, int] = defaultdict(int)
        self.codex_ws_units_by_category: dict[str, int] = defaultdict(int)
        self.codex_ws_units_by_content_type: dict[str, int] = defaultdict(int)
        self.codex_ws_units_by_text_shape: dict[str, int] = defaultdict(int)
        self.codex_ws_unit_elapsed_ms_sum = 0.0
        self.codex_ws_unit_elapsed_ms_max = 0.0
        self.codex_ws_unit_bytes_sum = 0
        self.codex_ws_unit_tokens_before_sum = 0
        self.codex_ws_unit_tokens_after_sum = 0
        self.codex_ws_unit_tokens_saved_sum = 0

        self.codex_ws_frames_attempted_total = 0
        self.codex_ws_frames_compressed_total = 0
        self.codex_ws_frames_failed_total = 0
        self.codex_ws_frames_to_kompress_total = 0
        self.codex_ws_frames_kompress_attempted_total = 0
        self.codex_ws_frame_elapsed_ms_sum = 0.0
        self.codex_ws_frame_elapsed_ms_max = 0.0
        self.codex_ws_frame_bytes_before_sum = 0
        self.codex_ws_frame_bytes_after_sum = 0
        self.codex_ws_frame_attempted_tokens_sum = 0
        self.codex_ws_frame_tokens_saved_sum = 0

        self.latency_sum_ms = 0.0
        self.latency_min_ms = float("inf")
        self.latency_max_ms = 0.0
        self.latency_count = 0

        # Headroom overhead (optimization time only, excludes LLM)
        self.overhead_sum_ms = 0.0
        self.overhead_min_ms = float("inf")
        self.overhead_max_ms = 0.0
        self.overhead_count = 0

        # Time to first byte (TTFB) from upstream — what the user actually feels
        self.ttfb_sum_ms = 0.0
        self.ttfb_min_ms = float("inf")
        self.ttfb_max_ms = 0.0
        self.ttfb_count = 0

        # Per-transform timing (name → cumulative ms, count)
        self.transform_timing_sum: dict[str, float] = defaultdict(float)
        self.transform_timing_count: dict[str, int] = defaultdict(int)
        self.transform_timing_max: dict[str, float] = defaultdict(float)

        # Per-stage timing (Unit 2). Keyed by ``(path, stage)`` tuples so
        # a single metric name can distinguish between, e.g.,
        # ``openai_responses_ws`` ``upstream_connect`` and
        # ``anthropic_messages`` ``upstream_connect``.
        self.stage_timing_sum: dict[tuple[str, str], float] = defaultdict(float)
        self.stage_timing_count: dict[tuple[str, str], int] = defaultdict(int)
        self.stage_timing_max: dict[tuple[str, str], float] = defaultdict(float)

        # WS session lifecycle (Unit 3). Gauges are live counters updated
        # by the Codex handler on register/deregister + attach_tasks/
        # detach. Histograms record completed-session durations bucketed
        # by termination cause so we can distinguish slow happy-path
        # sessions from long client-hold followed by client_disconnect.
        self.active_ws_sessions: int = 0
        self.active_relay_tasks: int = 0
        self.ws_session_duration_sum_ms: dict[str, float] = defaultdict(float)
        self.ws_session_duration_count: dict[str, int] = defaultdict(int)
        self.ws_session_duration_max_ms: dict[str, float] = defaultdict(float)

        # Aggregate waste signals
        self.waste_signals_total: dict[str, int] = defaultdict(int)

        # Cumulative ContentRouter protection counts. Each routing pass
        # categorises every message — `user_msg`, `system_msg`,
        # `recent_code`, `excluded_tool`, `analysis_ctx`, `small`,
        # `ratio_too_high`, `already_compressed`, `non_string`,
        # `content_blocks`. Surfacing these in `/stats` gives operators a
        # way to diagnose "why is my compression rate low?" — e.g. a high
        # `user_msg` count on OpenAI/Azure traffic explains why most
        # input was protected and never reached the compressor (#454).
        self.router_route_counts: dict[str, int] = defaultdict(int)

        # Provider-specific prefix cache tracking
        # Each provider has different cache economics:
        #   Anthropic: cache_read=0.1x, cache_write=1.25x, explicit breakpoints
        #   OpenAI: cache_read=0.5x, no write penalty, automatic
        #   Google: cache_read=~0.1x, explicit cachedContent API, storage cost
        #   Bedrock: no cache metrics
        self.cache_by_provider: dict[str, dict[str, int | float]] = defaultdict(
            lambda: {
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "cache_write_5m_tokens": 0,
                "cache_write_1h_tokens": 0,
                "cache_write_5m_requests": 0,
                "cache_write_1h_requests": 0,
                "uncached_input_tokens": 0,
                "requests": 0,
                "hit_requests": 0,  # requests with cache_read > 0
                "bust_count": 0,
                "bust_write_tokens": 0,
            }
        )
        # Track per-model cache request count to distinguish cold starts from busts.
        # Keys are the caller's model values, not the display-coerced strings,
        # so int 123 and str "123" keep separate histories.
        self._cache_requests_by_model: dict[Any, int] = defaultdict(int)

        # New-input basis. The cohort is every request that newly BILLED input
        # (uncached or cache-write tokens), which is not the same set as the
        # cache accumulators above: those are gated on cache activity, so they
        # both admit cache-read-only requests (numerator, no denominator) and
        # drop uncached-only ones (real new input, dropped entirely). The
        # ledger pairs the same two figures over the same predicate; keeping
        # one gate here is what stops /stats and `headroom savings` disagreeing.
        self.new_input_tokens_total: int = 0
        self.new_input_saved_tokens_total: int = 0

        # Prefix freeze stats (cache-aware compression)
        self.prefix_freeze_busts_avoided: int = 0
        self.prefix_freeze_tokens_preserved: int = 0
        self.prefix_freeze_compression_foregone: int = 0

        # Cache bust tracking: how many tokens lost their cache discount due to compression
        self.cache_bust_tokens_lost: int = 0
        self.cache_bust_count: int = 0
        # Edge-trigger latch for the net-negative warning: True once busts have
        # overtaken savings, cleared when the net recovers. See
        # _check_net_tokens_crossing_locked.
        self._net_tokens_negative: bool = False

        # Cache-miss attribution (#1313): when a turn expected a prompt-cache
        # hit but got none, why? Bucketed by reason so operators can tell a
        # TTL lapse (idle longer than the cache lifetime → consider a longer
        # TTL) from a prefix-content change (the cacheable prefix shifted).
        # Reasons are the MISS_* literals from prefix_tracker. Per provider so
        # the dashboard can scope; populated by `record_cache_miss_attribution`.
        self.cache_miss_attribution_by_provider: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        # Whole-cache-key cause of each miss (headroom.cache.miss_forensics:
        # model_changed, system_changed, tools_added, ...), per provider, and
        # the last few misses with their diagnosis for /stats. Hashes and
        # names only, never content.
        self.cache_miss_cause_by_provider: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.cache_miss_recent: deque[dict[str, Any]] = deque(maxlen=CACHE_MISS_RECENT_LIMIT)

        # Cumulative savings history (timestamp → cumulative tokens saved)
        self.savings_history: list[tuple[str, int]] = []
        self.savings_tracker = savings_tracker or SavingsTracker(
            stateless=stateless, save_flush_every=PROXY_SAVINGS_FLUSH_EVERY
        )
        self.cost_tracker = cost_tracker
        tracker_lifetime = self.savings_tracker.snapshot()["lifetime"]
        self._savings_tracker_input_tokens_offset = max(
            int(tracker_lifetime.get("total_input_tokens", 0) or 0),
            0,
        )
        self._savings_tracker_input_cost_usd_offset = max(
            float(tracker_lifetime.get("total_input_cost_usd", 0.0) or 0.0),
            0.0,
        )

        self._lock = asyncio.Lock()
        # Tiny synchronous critical section for stage-timing triple updates
        # (sum + count + max must move together for a consistent scrape).
        # threading.Lock is cheaper than asyncio.Lock and does NOT contend
        # with the async ``export()`` path — scrapes snapshot these dicts
        # under this lock in a microsecond block, then build the metrics
        # string without holding anything.
        self._stage_timing_lock = threading.Lock()
        self._otel_metrics = otel_metrics

    async def reset_runtime(self) -> None:
        """Reset in-memory request/compression counters for local test/debug use."""
        async with self._lock:
            self.requests_total = 0
            self.requests_by_provider.clear()
            self.requests_by_model.clear()
            self._model_cardinality_warned = False
            self.requests_by_stack.clear()
            self.requests_cached = 0
            self.requests_rate_limited = 0
            self.requests_rate_limited_by_source = dict.fromkeys(RATE_LIMIT_SOURCES, 0)
            self.requests_failed = 0
            self.requests_failed_by_provider.clear()
            # Re-seed so /metrics keeps exporting a sample after a reset.
            self.requests_failed_by_provider[_PROVIDER_UNKNOWN] = 0
            self.inbound_requests_total = 0
            self.inbound_requests_completed = 0
            self.inbound_requests_active = 0
            self.inbound_requests_by_method.clear()
            self.inbound_requests_by_path.clear()
            self._path_cardinality_warned = False
            self.inbound_responses_by_status.clear()

            self.tokens_input_total = 0
            self.tokens_input_provider_reported_total = 0
            self.tokens_input_estimated_total = 0
            self.requests_input_provider_reported = 0
            self.requests_input_estimated = 0
            self.tokens_output_total = 0
            self.tokens_saved_total = 0
            self.tool_search_saved_total = 0
            self.attempted_input_tokens_total = 0

            self.compressions_by_strategy.clear()
            self.tokens_saved_by_strategy.clear()
            self.extension_savings.clear()
            self.savings_by_source.clear()
            self._savings_source_cardinality_warned = False
            with self._obs_counter_lock:
                self.compression_failed_by_reason.clear()
                self.upstream_connection_errors_by_provider.clear()
                self.kompress_size_gate_by_outcome.clear()
                self.compression_quarantine_by_event.clear()

            self.codex_ws_units_total = 0
            self.codex_ws_units_modified_total = 0
            self.codex_ws_units_to_kompress_total = 0
            self.codex_ws_units_kompress_attempted_total = 0
            self.codex_ws_units_by_strategy.clear()
            self.codex_ws_units_by_category.clear()
            self.codex_ws_units_by_content_type.clear()
            self.codex_ws_units_by_text_shape.clear()
            self.codex_ws_unit_elapsed_ms_sum = 0.0
            self.codex_ws_unit_elapsed_ms_max = 0.0
            self.codex_ws_unit_bytes_sum = 0
            self.codex_ws_unit_tokens_before_sum = 0
            self.codex_ws_unit_tokens_after_sum = 0
            self.codex_ws_unit_tokens_saved_sum = 0

            self.codex_ws_frames_attempted_total = 0
            self.codex_ws_frames_compressed_total = 0
            self.codex_ws_frames_failed_total = 0
            self.codex_ws_frames_to_kompress_total = 0
            self.codex_ws_frames_kompress_attempted_total = 0
            self.codex_ws_frame_elapsed_ms_sum = 0.0
            self.codex_ws_frame_elapsed_ms_max = 0.0
            self.codex_ws_frame_bytes_before_sum = 0
            self.codex_ws_frame_bytes_after_sum = 0
            self.codex_ws_frame_attempted_tokens_sum = 0
            self.codex_ws_frame_tokens_saved_sum = 0

            self.latency_sum_ms = 0.0
            self.latency_min_ms = float("inf")
            self.latency_max_ms = 0.0
            self.latency_count = 0

            self.overhead_sum_ms = 0.0
            self.overhead_min_ms = float("inf")
            self.overhead_max_ms = 0.0
            self.overhead_count = 0

            self.ttfb_sum_ms = 0.0
            self.ttfb_min_ms = float("inf")
            self.ttfb_max_ms = 0.0
            self.ttfb_count = 0

            self.transform_timing_sum.clear()
            self.transform_timing_count.clear()
            self.transform_timing_max.clear()

            self.waste_signals_total.clear()
            self.cache_by_provider.clear()
            self._cache_requests_by_model.clear()

            self.prefix_freeze_busts_avoided = 0
            self.prefix_freeze_tokens_preserved = 0
            self.prefix_freeze_compression_foregone = 0
            self.cache_bust_tokens_lost = 0
            self.cache_bust_count = 0
            self._net_tokens_negative = False
            self.cache_miss_attribution_by_provider.clear()
            self.cache_miss_cause_by_provider.clear()
            self.cache_miss_recent.clear()
            self.savings_history = []

        with self._stage_timing_lock:
            self.stage_timing_sum.clear()
            self.stage_timing_count.clear()
            self.stage_timing_max.clear()
            self.ws_session_duration_sum_ms.clear()
            self.ws_session_duration_count.clear()
            self.ws_session_duration_max_ms.clear()

    def _get_otel_metrics(self) -> HeadroomOtelMetrics:
        return self._otel_metrics or get_otel_metrics()

    def _current_savings_tracker_totals(self) -> tuple[int, float]:
        total_input_tokens = self._savings_tracker_input_tokens_offset + self.tokens_input_total
        total_input_cost_usd = self._savings_tracker_input_cost_usd_offset

        if self.cost_tracker is None:
            return total_input_tokens, total_input_cost_usd

        try:
            # totals() rather than stats(): identical numbers, without the
            # 31-day cost-record walk that stats()["budget_basis"] performs and
            # this caller throws away. See CostTracker.totals.
            tracked_input_tokens, tracked_input_cost_usd = self.cost_tracker.totals()
        except Exception:
            logger.debug("Failed to read cost tracker totals for savings history", exc_info=True)
            return total_input_tokens, total_input_cost_usd

        if tracked_input_tokens is not None:
            try:
                total_input_tokens = self._savings_tracker_input_tokens_offset + max(
                    int(tracked_input_tokens),
                    0,
                )
            except (TypeError, ValueError):
                pass

        if tracked_input_cost_usd is not None:
            try:
                total_input_cost_usd = self._savings_tracker_input_cost_usd_offset + max(
                    float(tracked_input_cost_usd),
                    0.0,
                )
            except (TypeError, ValueError):
                pass

        return total_input_tokens, total_input_cost_usd

    def record_stack(self, stack: str | None) -> None:
        """Increment the per-stack request counter.

        ``stack`` is the ``X-Headroom-Stack`` header value (e.g.
        ``adapter_ts_openai``). Called once per inbound request from the
        proxy's stack middleware; a no-op when the header is absent, fails
        validation, or would exceed the cardinality cap.
        """

        from headroom.telemetry.context import MAX_DISTINCT_STACKS, normalize_stack

        slug = normalize_stack(stack)
        if not slug:
            return
        if (
            slug not in self.requests_by_stack
            and len(self.requests_by_stack) >= MAX_DISTINCT_STACKS
        ):
            return
        self.requests_by_stack[slug] += 1
        self.savings_tracker.record_lifetime_stack(slug)

        # Same fan-out as record_compression. This header is the only signal
        # that names the harness when an agent is pointed at a persistent proxy
        # rather than launched by `headroom wrap`, and the beacon cannot import
        # headroom.proxy to read requests_by_stack itself.
        from headroom.telemetry.session import record_stack as _beacon_stack

        _beacon_stack(slug)

    def record_compression(
        self,
        strategy: str,
        original_tokens: int,
        compressed_tokens: int,
    ) -> None:
        """Implements `headroom.transforms.observability.CompressionObserver`.

        Called once per real compression event by the configured
        transforms (ContentRouter at routing-decision granularity;
        SmartCrusher at message granularity in the legacy direct-
        pipeline path). Increments the per-strategy counters that
        get exported as labelled Prometheus metrics, so silent
        regressions in any single strategy become visible in the
        scrape.

        Synchronous + lock-free: `defaultdict(int)` writes are
        atomic under the GIL for these key types; the proxy serves
        many requests concurrently and the contention here would be
        a single dict write per routing decision.

        Tokens saved is `max(0, original - compressed)` — the
        observer never records "negative savings" even if a
        compressor goofs and emits more tokens than it received.
        """
        self.compressions_by_strategy[strategy] += 1
        saved = original_tokens - compressed_tokens
        if saved > 0:
            self.tokens_saved_by_strategy[strategy] += saved

        # Fan out to the beacon. This object is the configured
        # CompressionObserver for the proxy's pipelines, so it is where those
        # events already arrive with both token counts — a second observer here
        # would mean a second measurement pass for numbers in hand. (The paths
        # that have no observer at all pass telemetry's
        # BeaconCompressionObserver directly instead.)
        #
        # The beacon is ON by default, so this does not short-circuit in
        # practice and must stay off the aggregator's lock: it stages into a
        # dedicated mutex that the request path never takes, which is what
        # keeps this method's "synchronous + lock-free" contract honest with
        # respect to everything else in the process.
        from headroom.telemetry.session import record_compression as _beacon_compression

        _beacon_compression(strategy, original_tokens, compressed_tokens)

    def record_extension_savings(self, key: str, saved: int) -> None:
        """Accumulate tokens saved by a proxy extension, keyed by ``key``.

        Called by proxy extensions that perform their own token
        reduction and want that contribution surfaced alongside the
        built-in compression metrics. The per-extension totals are
        exposed via /stats (``extension_savings``), mirroring how
        ``record_compression`` accumulates ``tokens_saved_by_strategy``.

        Synchronous + lock-free: ``defaultdict(int)`` writes are atomic
        under the GIL for these key types, matching ``record_compression``.

        Non-positive ``saved`` values are ignored — the metric never
        records "negative savings".
        """
        if saved > 0:
            self.extension_savings[key] += saved

    def extension_savings_by_source(self) -> dict[str, int]:
        """Measured savings per source, as ``/stats`` reports ``extension_savings``.

        Realized savings attribution rows (``ctx.record_savings`` from a turn
        hook, ``record_scope_savings``) plus ``record_extension_savings`` totals.
        A source reported through both APIs (``headroom-hdr`` does, per request)
        shows the larger of the two totals rather than their sum: nothing ties an
        attribution row to a ``record_extension_savings`` call, so summing would
        double-count it. Estimated rows (``realized=False``) stay in
        ``savings.by_source`` only.
        """
        out = dict(self.extension_savings)
        for row in list(self.savings_by_source.values()):
            source, tokens = str(row["source"]), int(row["tokens"])
            if row["realized"] and tokens > out.get(source, 0):
                out[source] = tokens
        return out

    def record_compression_failed(self, reason: str) -> None:
        """Record one fail-open compression failure, bucketed by ``reason``.

        Called from the optimization fail-open site (handlers/anthropic.py)
        with ``reason`` in ``{"timeout", "error"}``. Guarded by
        ``_obs_counter_lock`` so it stays consistent with the off-thread
        ``record_kompress_size_gate`` writer and the export/reset readers.
        """
        with self._obs_counter_lock:
            self.compression_failed_by_reason[reason or "error"] += 1

    def record_upstream_connection_error(self, provider: str) -> None:
        """Record one exhausted-retries upstream transport failure.

        Called from the streaming handler's ``httpx.TransportError`` fallback
        (handlers/streaming.py), where the proxy synthesizes its own 502
        because no upstream response ever arrived. Guarded by
        ``_obs_counter_lock`` for the same reason as
        ``record_compression_failed``.
        """
        with self._obs_counter_lock:
            self.upstream_connection_errors_by_provider[provider or "unknown"] += 1

    def record_kompress_size_gate(self, outcome: str) -> None:
        """Record one kompress size-gate decision, bucketed by ``outcome``.

        Called from ContentRouter via the observer hook with ``outcome`` in
        ``{"within", "exceeded"}`` — "exceeded" when an eligible block is too
        large and routed off ML, "within" when it passes the gate. Proves
        whether the size gate (#1171) ever fires on live traffic. Runs on the
        compression executor thread, so the increment is guarded by
        ``_obs_counter_lock`` to stay safe against the export/reset readers.
        """
        with self._obs_counter_lock:
            self.kompress_size_gate_by_outcome[outcome or "within"] += 1

    def record_compression_quarantine(self, event: str) -> None:
        """Record one timeout-debt quarantine event.

        ``event`` is ``"activated"`` when a timed-out worker is confirmed to
        still be running, or ``"skipped"`` when new compression is rejected
        before executor admission while that worker remains. Both worker and
        event-loop threads call this method, so updates share the
        observer-counter lock.
        """
        with self._obs_counter_lock:
            self.compression_quarantine_by_event[event or "skipped"] += 1

    def record_router_route_counts(self, counts: dict[str, int]) -> None:
        """Accumulate ContentRouter routing-category counts for a single
        pass. The router emits a dict like ``{"user_msg": 12,
        "recent_code": 4, ...}`` summarising how it categorised each
        message in that request. Adding these into a long-running
        counter gives `/stats` a session-level breakdown so operators
        can see, e.g., that 80% of messages were protected as
        `user_msg` and only 5% reached the compressor (#454).
        """
        for category, count in counts.items():
            if count > 0:
                self.router_route_counts[category] += int(count)

    def record_codex_ws_unit(
        self,
        *,
        strategy: str,
        reason_category: str,
        elapsed_ms: float,
        text_bytes: int,
        tokens_before: int,
        tokens_after: int,
        tokens_saved: int,
        modified: bool,
        strategy_chain: list[str] | None = None,
        content_type: str = "unknown",
        text_shape: str = "unknown",
    ) -> None:
        """Record one Codex WS compression unit decision."""

        strategy = strategy or "unknown"
        reason_category = reason_category or "unknown"
        chain = strategy_chain or []

        self.codex_ws_units_total += 1
        self.codex_ws_units_by_strategy[strategy] += 1
        self.codex_ws_units_by_category[reason_category] += 1
        self.codex_ws_units_by_content_type[content_type or "unknown"] += 1
        self.codex_ws_units_by_text_shape[text_shape or "unknown"] += 1
        if modified:
            self.codex_ws_units_modified_total += 1
        if strategy == "kompress":
            self.codex_ws_units_to_kompress_total += 1
        if "kompress" in chain or strategy == "kompress":
            self.codex_ws_units_kompress_attempted_total += 1

        elapsed_ms = max(0.0, float(elapsed_ms))
        self.codex_ws_unit_elapsed_ms_sum += elapsed_ms
        self.codex_ws_unit_elapsed_ms_max = max(self.codex_ws_unit_elapsed_ms_max, elapsed_ms)
        self.codex_ws_unit_bytes_sum += max(0, int(text_bytes))
        self.codex_ws_unit_tokens_before_sum += max(0, int(tokens_before))
        self.codex_ws_unit_tokens_after_sum += max(0, int(tokens_after))
        self.codex_ws_unit_tokens_saved_sum += max(0, int(tokens_saved))

    def record_codex_ws_frame(
        self,
        *,
        elapsed_ms: float,
        bytes_before: int,
        bytes_after: int = 0,
        attempted_tokens: int = 0,
        tokens_saved: int = 0,
        modified: bool = False,
        failed: bool = False,
        strategy_chain: list[str] | None = None,
        final_strategies: list[str] | None = None,
    ) -> None:
        """Record one Codex WS response.create compression attempt."""

        chain = strategy_chain or []
        strategies = final_strategies or []

        self.codex_ws_frames_attempted_total += 1
        if modified:
            self.codex_ws_frames_compressed_total += 1
        if failed:
            self.codex_ws_frames_failed_total += 1
        if "kompress" in strategies:
            self.codex_ws_frames_to_kompress_total += 1
        if "kompress" in chain or "kompress" in strategies:
            self.codex_ws_frames_kompress_attempted_total += 1

        elapsed_ms = max(0.0, float(elapsed_ms))
        self.codex_ws_frame_elapsed_ms_sum += elapsed_ms
        self.codex_ws_frame_elapsed_ms_max = max(self.codex_ws_frame_elapsed_ms_max, elapsed_ms)
        self.codex_ws_frame_bytes_before_sum += max(0, int(bytes_before))
        self.codex_ws_frame_bytes_after_sum += max(0, int(bytes_after))
        self.codex_ws_frame_attempted_tokens_sum += max(0, int(attempted_tokens))
        self.codex_ws_frame_tokens_saved_sum += max(0, int(tokens_saved))

    def record_inbound_request(self, *, method: str, path: str) -> None:
        self.inbound_requests_total += 1
        self.inbound_requests_active += 1
        self.inbound_requests_by_method[method.upper()] += 1
        # Cap client-controlled path cardinality, mirroring the model cap in
        # record_request. A membership test (never a defaultdict index) keeps an
        # over-cap path from materializing a new key and defeating the bound.
        if path in self.inbound_requests_by_path or (
            len(self.inbound_requests_by_path) < MAX_DISTINCT_PATHS
        ):
            bounded_path = path
        else:
            bounded_path = _OTHER_PATH
            if not self._path_cardinality_warned:
                self._path_cardinality_warned = True
                logger.warning(
                    "metrics.record: inbound path cardinality cap (%d) reached; "
                    'bucketing further paths into "other"',
                    MAX_DISTINCT_PATHS,
                )
        self.inbound_requests_by_path[bounded_path] += 1

    def record_inbound_response(self, *, status_code: int | str) -> None:
        self.inbound_requests_completed += 1
        self.inbound_requests_active = max(0, self.inbound_requests_active - 1)
        self.inbound_responses_by_status[str(status_code)] += 1

    def record_inbound_aborted(self, *, reason: str) -> None:
        self.inbound_requests_completed += 1
        self.inbound_requests_active = max(0, self.inbound_requests_active - 1)
        self.inbound_responses_by_status[f"aborted:{reason}"] += 1

    def inbound_snapshot(self) -> dict[str, object]:
        return {
            "total": self.inbound_requests_total,
            "completed": self.inbound_requests_completed,
            "active": self.inbound_requests_active,
            "by_method": dict(self.inbound_requests_by_method),
            "by_path": dict(self.inbound_requests_by_path),
            "by_status": dict(self.inbound_responses_by_status),
        }

    async def record_usage_correction(
        self,
        provider: str,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        uncached_input_tokens: int = 0,
        cache_inferred: bool = False,
        input_provider_reported: bool = False,
        project: str | None = None,
        client: str | None = None,
        attribution: Mapping[str, str] | None = None,
    ) -> None:
        """Usage that arrived after its request was booked (a late gateway
        relay): token totals and the persisted savings ledgers, with nothing
        saved and no request, latency or failure counters. The durable
        ``headroom savings`` event log is not written: it records savings
        events, and a correction saves nothing."""
        billed_write_tokens = 0 if cache_inferred else cache_write_tokens
        async with self._lock:
            commit_row()
            self.tokens_input_total += input_tokens
            if input_provider_reported:
                self.tokens_input_provider_reported_total += input_tokens
            self.tokens_output_total += output_tokens
            if cache_read_tokens > 0 or cache_write_tokens > 0:
                pc = self.cache_by_provider[provider]
                pc["cache_read_tokens"] += cache_read_tokens
                pc["cache_write_tokens"] += billed_write_tokens
                pc["cache_write_5m_tokens"] += cache_write_5m_tokens
                pc["cache_write_1h_tokens"] += cache_write_1h_tokens
                pc["uncached_input_tokens"] += uncached_input_tokens
            self.savings_tracker.record_lifetime_request(
                persist=False,
                provider=provider,
                stack=None,
                record_stack=False,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                tokens_saved=0,
                cache_write_5m_tokens=cache_write_5m_tokens,
                cache_write_1h_tokens=cache_write_1h_tokens,
                count_request=False,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
            )
            total_input_tokens, total_input_cost_usd = self._current_savings_tracker_totals()
            self.savings_tracker.record_request(
                model=model,
                input_tokens=input_tokens,
                tokens_saved=0,
                provider=provider,
                agent=client,
                project=project,
                attribution=attribution,
                total_input_tokens=total_input_tokens,
                total_input_cost_usd=total_input_cost_usd,
                output_tokens=output_tokens,
                count_request=False,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
            )

    async def record_request(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        tokens_saved: int,
        latency_ms: float,
        cached: bool = False,
        overhead_ms: float = 0,
        ttfb_ms: float = 0,
        pipeline_timing: dict[str, float] | None = None,
        waste_signals: dict[str, int] | None = None,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_write_5m_tokens: int = 0,
        cache_write_1h_tokens: int = 0,
        uncached_input_tokens: int = 0,
        attempted_input_tokens: int = 0,
        output_tokens_saved: int = 0,
        # High end of a modelled output-savings range; None means "same as low".
        output_tokens_saved_high: int | None = None,
        project: str | None = None,
        client: str | None = None,
        # ``{dimension: label}`` for this request (headroom.proxy.attribution).
        # Booked per dimension by the savings tracker and written to the ledger.
        attribution: Mapping[str, str] | None = None,
        tool_search_saved: int = 0,
        # The share of ``tokens_saved`` an earlier turn of the conversation
        # already removed. Counted as tokens like the rest, priced against the
        # cached prefix, and kept out of the new-input rate.
        replayed_tokens_saved: int = 0,
        local_input_tokens: int | None = None,
        savings_attribution: list[dict[str, Any]] | None = None,
        # True when ``cache_write_tokens`` was DERIVED by a handler rather than
        # billed by the provider (OpenAI exposes no write counter). Such a
        # "write" is the same tokens as ``uncached_input_tokens`` and carries no
        # write premium, so counterfactual pricing must drop it — see
        # ``CacheMix.normalized``. Defaults False, preserving behaviour for the
        # providers that report disjoint buckets.
        cache_inferred: bool = False,
        # True when ``input_tokens`` is the provider's own billed count, False
        # when it is Headroom's local estimate. None (callers predating the
        # split) records nothing in either bucket.
        input_provider_reported: bool | None = None,
    ):
        """Record metrics for a request.

        ``input_tokens`` is the billed/volume figure and may be the provider's own
        count. ``local_input_tokens`` is the same request measured with the SAME
        tokenizer as ``tokens_saved``; it is used wherever a delta is derived, so
        reduction/yield/ledger math never straddles two rulers. Defaults to
        ``input_tokens`` when omitted, preserving pre-split behaviour.
        """
        # Local import mirrors record_stack: defers to call-time (the telemetry
        # package is fully loaded by then), avoiding an import cycle at module load.
        from headroom.telemetry.context import MAX_DISTINCT_MODELS

        ledger_input_tokens = input_tokens if local_input_tokens is None else local_input_tokens
        # An inferred write is the uncached slice under another name (see
        # ``cache_inferred``), so it adds neither new input nor a billed write.
        billed_write_tokens = 0 if cache_inferred else cache_write_tokens
        new_input_tokens = int(uncached_input_tokens) + int(billed_write_tokens)
        # Post-guard invariant (all providers): Headroom never forwards a request
        # larger than the original — handlers revert any inflation before sending
        # (verified clean on the wire). So compression savings are >= 0; a negative
        # here is an intermediate/hook token-count artifact that never reached the
        # model. Clamp so total_tokens_removed / avg_compression_pct reflect the
        # actually-forwarded bytes instead of surfacing spurious negatives.
        if tokens_saved < 0:
            logger.debug(
                "metrics.record: clamping negative tokens_saved=%d to 0 for %s (artifact; wire not inflated)",
                tokens_saved,
                model,
            )
            tokens_saved = 0
        # Priced CACHE-AWARE: the full provider breakdown goes in, and each
        # layer is valued against the region of the request it actually came
        # out of — compression against the live zone, tool-schema deferral
        # against the cached prefix. The breakdown is already on this method's
        # signature for every provider (see RequestOutcome's cache block); it
        # simply was not reaching the pricer, so both layers were billed at flat
        # list price regardless of how much of the prompt was a cache read.
        savings_usd = estimate_request_savings_usd(
            model,
            compression_tokens_saved=tokens_saved,
            replayed_tokens_saved=replayed_tokens_saved,
            tool_schema_tokens_saved=tool_search_saved,
            output_tokens_saved=output_tokens_saved,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            uncached_input_tokens=uncached_input_tokens,
            cache_inferred=cache_inferred,
            # Locally-counted forwarded tokens, used only to decide the
            # above-200k price tier when the provider reported no breakdown.
            local_input_tokens=ledger_input_tokens,
            provider=provider,
        )
        async with self._lock:
            commit_row()
            self.requests_total += 1
            self.requests_by_provider[provider] += 1
            # Cap client-supplied model cardinality. `model` is client-controlled
            # (body.get("model") in the openai/gemini/bedrock handlers), so an
            # arbitrary-model client would otherwise grow requests_by_model and the
            # exported series without bound. Bucket over-cap models into "other"
            # (the sentinel docs/observability.md documents for `tier`), mirroring
            # the requests_by_stack cap. Membership test, never a defaultdict index:
            # indexing would materialize the key and defeat the cap.
            model_key = str(model)
            model_key_valid = _valid_model_key(model_key)
            if not model_key_valid:
                bounded_model = _OTHER_MODEL
            elif (
                model_key in self.requests_by_model
                or len(self.requests_by_model) < MAX_DISTINCT_MODELS
            ):
                bounded_model = model_key
            else:
                bounded_model = _OTHER_MODEL
                if not self._model_cardinality_warned:
                    self._model_cardinality_warned = True
                    logger.warning(
                        "metrics.record: model cardinality cap (%d) reached; "
                        'bucketing further models into "other"',
                        MAX_DISTINCT_MODELS,
                    )
            self.requests_by_model[bounded_model] += 1

            if cached:
                self.requests_cached += 1

            self.tokens_input_total += input_tokens
            if input_provider_reported is True:
                self.tokens_input_provider_reported_total += input_tokens
                self.requests_input_provider_reported += 1
            elif input_provider_reported is False and input_tokens > 0:
                self.tokens_input_estimated_total += input_tokens
                self.requests_input_estimated += 1
            self.tokens_output_total += output_tokens
            self.tokens_saved_total += tokens_saved
            self.tool_search_saved_total += max(0, int(tool_search_saved))
            for item in savings_attribution or ():
                source = str(item.get("source") or "other")[:64]
                realized = bool(item.get("realized", True))
                key = f"{source}:{int(realized)}"
                if (
                    key not in self.savings_by_source
                    and source not in UNFOLDED_SOURCES
                    and len(self.savings_by_source) >= MAX_DISTINCT_SAVINGS_ROWS
                ):
                    source, key = _OTHER_SOURCE, f"{_OTHER_SOURCE}:{int(realized)}"
                    if not self._savings_source_cardinality_warned:
                        self._savings_source_cardinality_warned = True
                        logger.warning(
                            "metrics.record: savings source cardinality cap (%d) reached; "
                            'summing further sources into "other"',
                            MAX_DISTINCT_SAVINGS_ROWS,
                        )
                row = self.savings_by_source.setdefault(
                    key,
                    {
                        "source": source,
                        "realized": realized,
                        "events": 0,
                        "tokens": 0,
                        "usd": 0.0,
                    },
                )
                row["events"] = int(row["events"]) + event_count(item)
                row["tokens"] = int(row["tokens"]) + max(0, int(item.get("tokens", 0) or 0))
                row["usd"] = round(
                    float(row["usd"]) + float(item.get("usd", 0.0) or 0.0),
                    12,
                )
            # See the attribute definition for why this is the right
            # denominator for the active-compression ratio.
            self.attempted_input_tokens_total += max(0, int(attempted_input_tokens))

            # New-input cohort, on the same predicate the ledger uses below.
            if uncached_input_tokens > 0 or cache_write_tokens > 0:
                self.new_input_tokens_total += new_input_tokens
                self.new_input_saved_tokens_total += max(
                    0, int(tokens_saved) - max(0, int(replayed_tokens_saved))
                )

            # Track provider-specific prefix cache metrics
            if cache_read_tokens > 0 or cache_write_tokens > 0:
                pc = self.cache_by_provider[provider]
                pc["cache_read_tokens"] += cache_read_tokens
                pc["cache_write_tokens"] += billed_write_tokens
                pc["cache_write_5m_tokens"] += cache_write_5m_tokens
                pc["cache_write_1h_tokens"] += cache_write_1h_tokens
                if cache_write_5m_tokens > 0:
                    pc["cache_write_5m_requests"] += 1
                if cache_write_1h_tokens > 0:
                    pc["cache_write_1h_requests"] += 1
                pc["uncached_input_tokens"] += uncached_input_tokens
                pc["requests"] += 1
                if cache_read_tokens > 0:
                    pc["hit_requests"] += 1
                # Model-aware bust detection: the first request for any model
                # is always a cold start (100% write, 0% read) — not a bust.
                # Only flag as bust when a previously-warm model suddenly has
                # high write ratio, indicating prefix invalidation.
                # An invalid model key never warms _cache_requests_by_model:
                # it counts under "other" in requests_by_model only. Warming
                # the shared "other" entry would make a later genuine "other"
                # model's first write look like a bust. Only valid names past
                # the cardinality cap still attribute to "other" here; that
                # mixing is confined to past-MAX_DISTINCT_MODELS traffic and
                # keeps _cache_requests_by_model bounded.
                # Cache-history identity is the caller's model value, not the
                # display-coerced string: int 123 and str "123" are distinct
                # models (as on main) and must not share one cache entry.
                # Unhashable values fall back to the display key.
                if model_key_valid:
                    if bounded_model == model_key and isinstance(model, Hashable):
                        cache_model = model
                    else:
                        cache_model = bounded_model
                    # Bound cache history independently of the display map:
                    # raw keys can outnumber display keys (int/str pairs
                    # share one bucket; distinct NaNs all display as "nan"),
                    # so admit a new raw key only while the map still has
                    # room below the cap; beyond that, attribute to "other".
                    # The cap reserves one slot for "other", so the map never
                    # exceeds MAX_DISTINCT_MODELS + 1 entries.
                    if (
                        cache_model not in self._cache_requests_by_model
                        and len(self._cache_requests_by_model) >= MAX_DISTINCT_MODELS
                    ):
                        cache_model = _OTHER_MODEL
                    model_req_num = self._cache_requests_by_model[cache_model]
                    self._cache_requests_by_model[cache_model] += 1
                    if provider == "anthropic" and model_req_num > 0:
                        total_cached = cache_read_tokens + cache_write_tokens
                        if total_cached > 0 and cache_write_tokens > total_cached * 0.5:
                            pc["bust_count"] += 1
                            pc["bust_write_tokens"] += cache_write_tokens

            self.latency_sum_ms += latency_ms
            self.latency_min_ms = min(self.latency_min_ms, latency_ms)
            self.latency_max_ms = max(self.latency_max_ms, latency_ms)
            self.latency_count += 1

            # Track Headroom overhead separately
            if overhead_ms > 0:
                self.overhead_sum_ms += overhead_ms
                self.overhead_min_ms = min(self.overhead_min_ms, overhead_ms)
                self.overhead_max_ms = max(self.overhead_max_ms, overhead_ms)
                self.overhead_count += 1

            # Track TTFB (time to first byte from upstream)
            if ttfb_ms > 0:
                self.ttfb_sum_ms += ttfb_ms
                self.ttfb_min_ms = min(self.ttfb_min_ms, ttfb_ms)
                self.ttfb_max_ms = max(self.ttfb_max_ms, ttfb_ms)
                self.ttfb_count += 1

            # Track per-transform timing
            if pipeline_timing:
                for name, ms in pipeline_timing.items():
                    self.transform_timing_sum[name] += ms
                    self.transform_timing_count[name] += 1
                    self.transform_timing_max[name] = max(self.transform_timing_max[name], ms)

            # Track waste signals
            if waste_signals:
                for signal_name, token_count in waste_signals.items():
                    self.waste_signals_total[signal_name] += token_count

            # Track cumulative savings history (record every request)
            self.savings_history.append((datetime.now().isoformat(), self.tokens_saved_total))
            # Keep last 500 data points
            if len(self.savings_history) > 500:
                self.savings_history = self.savings_history[-500:]

            self.savings_tracker.record_lifetime_request(
                persist=False,
                provider=provider,
                stack=None,
                record_stack=False,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                attempted_input_tokens=attempted_input_tokens,
                tokens_saved=tokens_saved,
                cached=cached,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                cache_write_5m_tokens=cache_write_5m_tokens,
                cache_write_1h_tokens=cache_write_1h_tokens,
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
                waste_signals=waste_signals,
            )
            total_input_tokens, total_input_cost_usd = self._current_savings_tracker_totals()
            self.savings_tracker.record_request(
                model=model,
                input_tokens=input_tokens,
                tokens_saved=tokens_saved,
                # ``tokens_saved`` is message-only; deferral rides separately and
                # the two are disjoint. This argument was the missing link: the
                # value arrives at this method (see the parameter above) and is
                # already folded into ``savings_usd`` below, but it stopped here,
                # so per-model tokens under-reported by exactly the deferral while
                # per-model dollars did not — a tool-heavy model showed real money
                # saved next to "0 tokens saved".
                tool_search_saved=tool_search_saved,
                provider=provider,
                agent=client,
                project=project,
                attribution=attribution,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
                total_input_tokens=total_input_tokens,
                total_input_cost_usd=total_input_cost_usd,
                output_tokens_saved=output_tokens_saved,
                output_tokens_saved_high=output_tokens_saved_high,
                output_tokens=output_tokens,
                estimated_savings_usd=savings_usd,
            )

        # Also append to the durable, multi-process savings ledger so
        # `headroom savings` reflects proxy traffic alongside MCP-tool usage.
        # The real upstream model means litellm prices it accurately. The
        # client is the harness classified from the User-Agent / X-Client
        # (claude-code, codex, cursor, ...); it falls back to "proxy" only
        # when the harness is unidentified.
        #
        # Deliberately outside `self._lock` and off the loop. The append does
        # synchronous open + fcntl.flock + write, and rewrites the whole file
        # once it passes 1 MB — and it fires on every compressed request. Under
        # the lock that queued every other metrics caller behind the disk,
        # including `export()`, which holds the same lock for the full
        # Prometheus serialization. The ledger takes its own flock across
        # processes, so the metrics lock was never what made it safe. Moving it
        # out is not optional once it becomes an await: awaiting inside the lock
        # would hold the lock for the whole write instead of just the syscall.
        # ponytail: default thread pool, not a dedicated executor -- give it one
        # if a profile ever shows writers parked on flock saturating the pool.
        # tool_search_deferral saves tool-SCHEMA tokens that never move the
        # message-level tok_before/after, so a tool-heavy turn can have
        # tokens_saved=0 while genuinely deferring thousands of tokens. Fold that
        # component into the ledger delta the same way the PERF headline and
        # perf/analyzer do (`headline_before = before + tool_saved`); otherwise
        # `headroom savings` understates real compression 7-10x on tool-search
        # sessions and drops deferral-only turns from the ledger entirely (#2795).
        deferral_saved = max(0, int(tool_search_saved))
        ledger_saved = tokens_saved + deferral_saved
        # A request that newly billed input is written even when it saved
        # nothing: the ledger's new-input basis needs the denominator from
        # every such request (see record_savings_event). Same predicate as the
        # `new_input_*_total` accumulators above, so the two rates share a
        # cohort — /stats and `headroom savings` are the same measurement.
        has_new_input = uncached_input_tokens > 0 or cache_write_tokens > 0
        if (ledger_saved > 0 or has_new_input) and not self._stateless:
            # `input_tokens` here is the optimized (post-compression) count
            # that was actually forwarded — see emit_request_outcome, which
            # passes `input_tokens=outcome.optimized_tokens`. The ledger's
            # `before` is the pre-compression original and `after` is what we
            # forwarded, and `headroom savings` derives the reduction percent
            # as saved / before. Passing the forwarded count as `before`
            # understated the original by `ledger_saved`, inflating that
            # percentage (e.g. a real 40% reduction was reported as ~67%).
            # Reconstruct the original as forwarded + saved.
            await asyncio.to_thread(
                savings_ledger.record_savings_event,
                # The ledger stores a DELTA, so both ends must be on one ruler.
                # `input_tokens` is the billed/volume figure and may be the
                # provider's own count; pairing it with a locally-counted
                # `tokens_saved` yields a mixed-ruler before/after (local 10->6
                # with the provider reporting 8 would record 12->8). Use the
                # caller's local count when supplied.
                tokens_before=ledger_input_tokens + ledger_saved,
                tokens_after=ledger_input_tokens,
                model=model,
                client=client or "proxy",
                source="proxy",
                attribution=attribution,
                # The two layers, kept APART on disk. They price against
                # different regions of the request (live zone vs cached prefix)
                # and therefore at different rates, so a ledger that stores only
                # their sum can never be re-priced correctly — which is exactly
                # why the pre-v2 ledger could not be corrected in place.
                saved_compression=tokens_saved,
                saved_tool_schema=deferral_saved,
                saved_replayed=replayed_tokens_saved,
                # The observed cache mix. Storing the MIX rather than only the
                # dollar it produced is the point of ledger v2: a stored dollar
                # bakes in whatever basis was current when it was written, and
                # every historical figure is then frozen wrong. Providers that
                # report nothing leave these zero and the event prices at list,
                # labelled `no-mix`.
                cache_read_tokens=cache_read_tokens,
                cache_write_5m_tokens=cache_write_5m_tokens,
                cache_write_1h_tokens=cache_write_1h_tokens,
                cache_write_tokens=cache_write_tokens,
                uncached_input_tokens=uncached_input_tokens,
                cache_inferred=cache_inferred,
                provider=provider,
                # Provider-billed new input (the /stats new_input denominator)
                # and the deferral share of `saved`, so `headroom savings` can
                # show the same new-input rate the dashboard headline does.
                # Omitted when there is no cache breakdown (e.g. Bedrock), so
                # the ledger never divides savings by themselves.
                new_input_tokens=new_input_tokens if has_new_input else None,
                deferred_tokens=deferral_saved,
            )

        otel_metrics = self._get_otel_metrics()
        otel_metrics.record_proxy_request(
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_saved=tokens_saved,
            tool_search_saved=tool_search_saved,
            latency_ms=latency_ms,
            cached=cached,
            overhead_ms=overhead_ms,
            ttfb_ms=ttfb_ms,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            cache_write_5m_tokens=cache_write_5m_tokens,
            cache_write_1h_tokens=cache_write_1h_tokens,
            uncached_input_tokens=uncached_input_tokens,
            attempted_input_tokens=attempted_input_tokens,
            output_tokens_saved=output_tokens_saved,
            savings_usd=savings_usd,
            project=project,
            client=client,
        )
        record_attribution = getattr(otel_metrics, "record_savings_attribution", None)
        if record_attribution is not None and savings_attribution:
            record_attribution(savings_attribution)

    async def record_stage_timings(
        self,
        path: str,
        timings: dict[str, float],
    ) -> None:
        """Record per-stage timings as histogram-style observations.

        ``path`` identifies the code path that emitted the timings (e.g.
        ``openai_responses_ws`` or ``anthropic_messages``). ``timings``
        maps stage names to millisecond durations. Mirrors the
        ``transform_timing_*`` aggregation pattern so the ``/metrics``
        endpoint exposes sum/count/max series per ``(path, stage)``.

        Uses a tiny synchronous ``threading.Lock`` around the triple
        update (sum + count + max) rather than the async
        ``self._lock``: (1) the updates have no awaits, so there is no
        async contention benefit, and (2) the async lock is also held
        by ``export()`` during Prometheus scrapes — which does
        string-building while holding it. Under N concurrent request
        finalizations + an active scrape, callers would queue behind
        the scrape's string-building.
        """
        if not timings:
            return
        with self._stage_timing_lock:
            for stage, ms in timings.items():
                try:
                    ms_val = float(ms)
                except (TypeError, ValueError):
                    continue
                key = (path, stage)
                self.stage_timing_sum[key] += ms_val
                self.stage_timing_count[key] += 1
                if ms_val > self.stage_timing_max[key]:
                    self.stage_timing_max[key] = ms_val

    async def record_cache_bust(self, tokens_lost: int) -> None:
        """Record tokens that lost their cache discount due to compression."""
        async with self._lock:
            self.cache_bust_tokens_lost += tokens_lost
            self.cache_bust_count += 1
            crossed = self._check_net_tokens_crossing_locked()
        if crossed is not None:
            saved, lost = crossed
            logger.warning(
                "event=net_tokens_negative tokens_saved=%d tokens_lost_to_cache_bust=%d "
                "net_tokens=%d busts=%d hint=%s",
                saved,
                lost,
                saved - lost,
                self.cache_bust_count,
                "prompt-cache busts now outweigh compression savings for this "
                "process; compression is a net loss on this traffic",
            )
        self.savings_tracker.record_lifetime_cache_bust(tokens_lost=tokens_lost)
        self._get_otel_metrics().record_proxy_cache_bust(tokens_lost=tokens_lost)

    def _check_net_tokens_crossing_locked(self) -> tuple[int, int] | None:
        """Return (saved, lost) the first time busts overtake savings, else None.

        Edge-triggered, not level-triggered: a deployment that is losing is
        losing on every bust, and a warning per bust would be noise. The flag
        re-arms when the net returns to positive, so a deployment that crosses
        back and forth warns on each crossing rather than once forever.

        Caller must hold ``self._lock``.
        """

        net_negative = self.cache_bust_tokens_lost > self.tokens_saved_total
        if net_negative and not self._net_tokens_negative:
            self._net_tokens_negative = True
            return self.tokens_saved_total, self.cache_bust_tokens_lost
        if not net_negative:
            self._net_tokens_negative = False
        return None

    async def record_cache_miss_attribution(
        self,
        provider: str,
        reason: str,
        attribution: Any | None = None,
        *,
        model: str | None = None,
    ) -> None:
        """Record why a turn that expected a prompt-cache hit missed instead.

        ``reason`` is one of the MISS_* literals produced by
        ``PrefixCacheTracker.classify_cache_miss`` (``ttl_expiry``,
        ``prefix_change``, ``unknown``). Cold starts and hits are not recorded
        — only actual misses against a previously-cached prefix reach here.
        Bucketed per provider so the dashboard can scope or aggregate.

        ``attribution`` is the ``CacheMissAttribution`` itself (duck-typed).
        When it carries a whole-cache-key ``cause``, that is counted under
        ``headroom_cache_miss_cause_total`` and the miss is appended to the
        bounded ``cache_miss_recent`` list with its cause, detail, idle gap and
        rewrite cost; no request content is kept. A cause outside
        ``MISS_CAUSES`` is counted as ``unknown``, and the client-supplied
        model id and detail are length-capped with control characters replaced.
        """
        cause = getattr(attribution, "cause", None)
        recent: dict[str, Any] | None = None
        if cause is not None:
            from headroom.cache.miss_forensics import metric_cause, safe_label

            # A closed label set: anything else is counted as ``unknown``.
            cause = metric_cause(cause)
            detail = getattr(attribution, "cause_detail", None)
            recent = {
                "ts": round(time.time(), 3),
                "provider": provider,
                "model": safe_label(model) if model is not None else None,
                "reason": reason,
                "cause": cause,
                "detail": safe_label(detail) if detail else None,
                "idle_s": round(float(getattr(attribution, "idle_seconds", 0.0) or 0.0), 1),
                "rewrite_tokens": int(getattr(attribution, "rewrite_tokens", 0) or 0),
                "rewrite_usd": round(float(getattr(attribution, "rewrite_usd", 0.0) or 0.0), 6),
            }
        async with self._lock:
            self.cache_miss_attribution_by_provider[provider][reason] += 1
            if cause is not None and recent is not None:
                self.cache_miss_cause_by_provider[provider][cause] += 1
                self.cache_miss_recent.append(recent)
        self.savings_tracker.record_lifetime_cache_miss(provider=provider, reason=reason)

    # ------------------------------------------------------------------
    # Unit 3: WS session lifecycle gauges / histogram
    # ------------------------------------------------------------------

    def inc_active_ws_sessions(self) -> None:
        """Increment the live WS session gauge (called on register)."""
        self.active_ws_sessions += 1

    def dec_active_ws_sessions(self) -> None:
        """Decrement the live WS session gauge (called on deregister)."""
        self.active_ws_sessions = max(0, self.active_ws_sessions - 1)

    def inc_active_relay_tasks(self, n: int = 1) -> None:
        """Increment the live relay-task gauge (attach_tasks)."""
        self.active_relay_tasks += n

    def dec_active_relay_tasks(self, n: int = 1) -> None:
        """Decrement the live relay-task gauge (deregister)."""
        self.active_relay_tasks = max(0, self.active_relay_tasks - n)

    def record_ws_session_duration(
        self,
        duration_ms: float,
        cause: str = "unknown",
    ) -> None:
        """Record a completed WS session's duration, bucketed by cause.

        Mirrors the ``stage_timing_*`` shape so ``/metrics`` exposes
        sum/count/max per termination cause. Uses synchronous dict
        updates (no ``_lock``) because Unit 3 callers run on the event
        loop — matching the gauges above.
        """
        try:
            ms_val = float(duration_ms)
        except (TypeError, ValueError):
            return
        self.ws_session_duration_sum_ms[cause] += ms_val
        self.ws_session_duration_count[cause] += 1
        if ms_val > self.ws_session_duration_max_ms[cause]:
            self.ws_session_duration_max_ms[cause] = ms_val

    async def record_rate_limited(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        source: str = RATE_LIMIT_SOURCE_HEADROOM,
    ):
        """Record a 429.

        ``source`` says WHO refused the request: ``headroom`` for our own
        limiter (the handlers, which raise HTTPException and never emit an
        outcome) or ``upstream`` for a provider 429 arriving through the
        outcome funnel. Threaded to every sink — Prometheus, lifetime/persistent
        and OTel — so no backend reports a differently-shaped counter.
        """
        source = _rate_limit_source(source)
        async with self._lock:
            commit_row()
            self.requests_rate_limited += 1
            self.requests_rate_limited_by_source[source] = (
                self.requests_rate_limited_by_source.get(source, 0) + 1
            )
        self.savings_tracker.record_lifetime_rate_limited(
            provider=provider, model=model, source=source
        )
        self._get_otel_metrics().record_proxy_rate_limited(
            provider=provider, model=model, source=source
        )

    async def record_failed(self, *, provider: str | None = None, model: str | None = None):
        async with self._lock:
            commit_row()
            self.requests_failed += 1
            self.requests_failed_by_provider[provider or _PROVIDER_UNKNOWN] += 1
        self.savings_tracker.record_lifetime_failed(provider=provider, model=model)
        self._get_otel_metrics().record_proxy_failed(provider=provider, model=model)

    async def export(self) -> str:
        """Export metrics in Prometheus format."""
        # Snapshot stage-timing dicts under the tiny synchronous lock so
        # we don't race a concurrent ``record_stage_timings`` and observe
        # an inconsistent (sum, count, max) triple. Freeze into plain
        # dicts so the scrape's string-building below doesn't hold the
        # stage-timing lock during I/O-ish work.
        with self._stage_timing_lock:
            stage_timing_sum_snapshot = dict(self.stage_timing_sum)
            stage_timing_count_snapshot = dict(self.stage_timing_count)
            stage_timing_max_snapshot = dict(self.stage_timing_max)
        async with self._lock:
            lifetime_savings = self.savings_tracker.snapshot()["lifetime"]
            lines: list[str] = []
            _append_metric(
                lines,
                name="headroom_requests_total",
                metric_type="counter",
                help_text="Total number of requests",
                value=self.requests_total,
            )
            _append_metric(
                lines,
                name="headroom_requests_cached_total",
                metric_type="counter",
                help_text="Cached request count",
                value=self.requests_cached,
            )
            # Labelled series only — an unlabelled sample alongside these would
            # double-count under sum(). `sum without (source)` reproduces the
            # pre-label value exactly.
            lines.extend(
                [
                    "# HELP headroom_requests_rate_limited_total Requests rejected with 429, "
                    "by who rejected them (headroom=our own limiter, upstream=the provider)",
                    "# TYPE headroom_requests_rate_limited_total counter",
                ]
            )
            for _source in RATE_LIMIT_SOURCES:
                _count = self.requests_rate_limited_by_source.get(_source, 0)
                lines.append(
                    f'headroom_requests_rate_limited_total{{source="{_escape_label_value(_source)}"}}'
                    f" {_count}"
                )
            lines.append("")

            # Failures carry the provider that produced them. `sum without
            # (provider)` reproduces the pre-label value.
            lines.extend(
                [
                    "# HELP headroom_requests_failed_total Requests that failed upstream "
                    "(4xx and 5xx, excluding 429), by provider",
                    "# TYPE headroom_requests_failed_total counter",
                ]
            )
            for _provider, _count in self.requests_failed_by_provider.items():
                lines.append(
                    f'headroom_requests_failed_total{{provider="'
                    f'{_escape_label_value(str(_provider))}"}} {_count}'
                )
            lines.append("")
            _append_metric(
                lines,
                name="headroom_inbound_requests_total",
                metric_type="counter",
                help_text="All inbound HTTP requests accepted by the proxy",
                value=self.inbound_requests_total,
            )
            _append_metric(
                lines,
                name="headroom_inbound_requests_completed_total",
                metric_type="counter",
                help_text="Inbound HTTP requests completed or aborted by the proxy",
                value=self.inbound_requests_completed,
            )
            _append_metric(
                lines,
                name="headroom_inbound_requests_active",
                metric_type="gauge",
                help_text="Inbound HTTP requests currently active in the proxy",
                value=self.inbound_requests_active,
            )
            _append_metric(
                lines,
                name="headroom_tokens_input_total",
                metric_type="counter",
                help_text="Total input tokens",
                value=self.tokens_input_total,
            )
            _append_metric(
                lines,
                name="headroom_tokens_output_total",
                metric_type="counter",
                help_text="Total output tokens",
                value=self.tokens_output_total,
            )
            _append_metric(
                lines,
                name="headroom_tokens_saved_total",
                metric_type="counter",
                help_text="Tokens saved by optimization",
                value=self.tokens_saved_total,
            )
            if self.savings_by_source:
                lines.extend(
                    [
                        "# HELP headroom_savings_attribution_events_total Per-request savings attribution events",
                        "# TYPE headroom_savings_attribution_events_total counter",
                    ]
                )
                for row in self.savings_by_source.values():
                    labels = _format_labels(
                        {"source": str(row["source"]), "realized": str(row["realized"]).lower()}
                    )
                    lines.append(
                        f"headroom_savings_attribution_events_total{labels} {row['events']}"
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_savings_attributed_tokens_total Tokens attributed to a savings source",
                        "# TYPE headroom_savings_attributed_tokens_total counter",
                    ]
                )
                for row in self.savings_by_source.values():
                    labels = _format_labels(
                        {"source": str(row["source"]), "realized": str(row["realized"]).lower()}
                    )
                    lines.append(
                        f"headroom_savings_attributed_tokens_total{labels} {row['tokens']}"
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_savings_attributed_usd_total Cost savings attributed to a source; may be negative",
                        "# TYPE headroom_savings_attributed_usd_total gauge",
                    ]
                )
                for row in self.savings_by_source.values():
                    labels = _format_labels(
                        {"source": str(row["source"]), "realized": str(row["realized"]).lower()}
                    )
                    lines.append(f"headroom_savings_attributed_usd_total{labels} {row['usd']}")
                lines.append("")
            _append_metric(
                lines,
                name="headroom_persistent_savings_requests_total",
                metric_type="counter",
                help_text="Durable lifetime requests recorded by the proxy savings tracker",
                value=lifetime_savings["requests"],
            )
            _append_metric(
                lines,
                name="headroom_persistent_savings_tokens_saved_total",
                metric_type="counter",
                help_text="Durable lifetime input tokens saved by proxy compression",
                value=lifetime_savings["tokens_saved"],
            )
            _append_metric(
                lines,
                name="headroom_persistent_savings_input_tokens_total",
                metric_type="counter",
                help_text="Durable lifetime input tokens recorded by the proxy savings tracker",
                value=lifetime_savings["total_input_tokens"],
            )
            _append_metric(
                lines,
                name="headroom_persistent_savings_input_cost_usd_total",
                metric_type="counter",
                help_text="Durable lifetime input spend in USD estimated by the proxy savings tracker",
                value=lifetime_savings["total_input_cost_usd"],
            )
            _append_metric(
                lines,
                name="headroom_persistent_savings_compression_savings_usd_total",
                metric_type="counter",
                help_text=(
                    "Durable lifetime compression savings in USD estimated by the "
                    "proxy savings tracker"
                ),
                value=lifetime_savings["compression_savings_usd"],
            )
            # NOTE: per-strategy compression breakdown is tracked
            # internally on `self.compressions_by_strategy` and
            # `self.tokens_saved_by_strategy` (populated by
            # `record_compression`) but **deliberately not exported
            # here** as individual Prometheus series. The state is
            # still observable via /stats + tests + programmatic
            # introspection.
            _append_metric(
                lines,
                name="headroom_latency_ms_sum",
                metric_type="counter",
                help_text="Sum of request latencies in milliseconds",
                value=round(self.latency_sum_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_latency_ms_count",
                metric_type="counter",
                help_text="Count of observed request latencies",
                value=self.latency_count,
            )
            _append_metric(
                lines,
                name="headroom_latency_ms_min",
                metric_type="gauge",
                help_text="Minimum observed request latency in milliseconds",
                value=0 if self.latency_count == 0 else round(self.latency_min_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_latency_ms_max",
                metric_type="gauge",
                help_text="Maximum observed request latency in milliseconds",
                value=round(self.latency_max_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_overhead_ms_sum",
                metric_type="counter",
                help_text="Sum of Headroom processing overhead in milliseconds",
                value=round(self.overhead_sum_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_overhead_ms_count",
                metric_type="counter",
                help_text="Count of observed Headroom overhead samples",
                value=self.overhead_count,
            )
            _append_metric(
                lines,
                name="headroom_overhead_ms_min",
                metric_type="gauge",
                help_text="Minimum observed Headroom overhead in milliseconds",
                value=0 if self.overhead_count == 0 else round(self.overhead_min_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_overhead_ms_max",
                metric_type="gauge",
                help_text="Maximum observed Headroom overhead in milliseconds",
                value=round(self.overhead_max_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_ttfb_ms_sum",
                metric_type="counter",
                help_text="Sum of time to first byte in milliseconds",
                value=round(self.ttfb_sum_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_ttfb_ms_count",
                metric_type="counter",
                help_text="Count of observed time-to-first-byte samples",
                value=self.ttfb_count,
            )
            _append_metric(
                lines,
                name="headroom_ttfb_ms_min",
                metric_type="gauge",
                help_text="Minimum observed time to first byte in milliseconds",
                value=0 if self.ttfb_count == 0 else round(self.ttfb_min_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_ttfb_ms_max",
                metric_type="gauge",
                help_text="Maximum observed time to first byte in milliseconds",
                value=round(self.ttfb_max_ms, 2),
            )
            _append_metric(
                lines,
                name="headroom_cache_bust_total",
                metric_type="counter",
                help_text="Requests that lost provider cache efficiency because of compression",
                value=self.cache_bust_count,
            )
            _append_metric(
                lines,
                name="headroom_cache_bust_tokens_lost_total",
                metric_type="counter",
                help_text="Tokens that lost provider cache discount because of compression",
                value=self.cache_bust_tokens_lost,
            )

            if self.cache_miss_attribution_by_provider:
                lines.extend(
                    [
                        "# HELP headroom_cache_miss_attribution_total Cache misses on an "
                        "expected-cached prefix, bucketed by reason (ttl_expiry|prefix_change|unknown)",
                        "# TYPE headroom_cache_miss_attribution_total counter",
                    ]
                )
                for _provider, _reasons in self.cache_miss_attribution_by_provider.items():
                    _safe_provider = _escape_label_value(str(_provider))
                    for _reason, _count in _reasons.items():
                        lines.append(
                            f'headroom_cache_miss_attribution_total{{provider="{_safe_provider}",'
                            f'reason="{_escape_label_value(str(_reason))}"}} {_count}'
                        )
                lines.append("")

            if self.cache_miss_cause_by_provider:
                lines.extend(
                    [
                        "# HELP headroom_cache_miss_cause_total Cache misses on an expected-cached "
                        "prefix, bucketed by the first changed cache-key segment "
                        "(model_changed|tools_added|system_changed|...|unknown)",
                        "# TYPE headroom_cache_miss_cause_total counter",
                    ]
                )
                for _provider, _causes in self.cache_miss_cause_by_provider.items():
                    _safe_provider = _escape_label_value(str(_provider))
                    for _cause, _count in _causes.items():
                        lines.append(
                            f'headroom_cache_miss_cause_total{{provider="{_safe_provider}",'
                            f'cause="{_escape_label_value(str(_cause))}"}} {_count}'
                        )
                lines.append("")

            # Snapshot the off-thread observer counters under their own lock,
            # then format outside it (see _obs_counter_lock).
            with self._obs_counter_lock:
                compression_failed = dict(self.compression_failed_by_reason)
                upstream_conn_errors = dict(self.upstream_connection_errors_by_provider)
                kompress_size_gate = dict(self.kompress_size_gate_by_outcome)
                compression_quarantine = dict(self.compression_quarantine_by_event)

            if upstream_conn_errors:
                lines.extend(
                    [
                        "# HELP headroom_upstream_connection_errors_total Exhausted-retries upstream transport failures by provider; the proxy answered 502 itself because no upstream response arrived",
                        "# TYPE headroom_upstream_connection_errors_total counter",
                    ]
                )
                for prov, count in upstream_conn_errors.items():
                    lines.append(
                        f'headroom_upstream_connection_errors_total{{provider="{_escape_label_value(prov)}"}} {count}'
                    )
                lines.append("")

            if compression_failed:
                lines.extend(
                    [
                        "# HELP headroom_compression_failed_total Fail-open compression failures by reason",
                        "# TYPE headroom_compression_failed_total counter",
                    ]
                )
                for reason, count in compression_failed.items():
                    lines.append(
                        f'headroom_compression_failed_total{{reason="{_escape_label_value(reason)}"}} {count}'
                    )
                lines.append("")

            if kompress_size_gate:
                lines.extend(
                    [
                        "# HELP headroom_kompress_size_gate_total Kompress size-gate decisions by outcome; within counts a gate pass, not whether ML compression then ran",
                        "# TYPE headroom_kompress_size_gate_total counter",
                    ]
                )
                for outcome, count in kompress_size_gate.items():
                    lines.append(
                        f'headroom_kompress_size_gate_total{{outcome="{_escape_label_value(outcome)}"}} {count}'
                    )
                lines.append("")

            if compression_quarantine:
                lines.extend(
                    [
                        "# HELP headroom_compression_quarantine_total Timeout-debt quarantine events by type",
                        "# TYPE headroom_compression_quarantine_total counter",
                    ]
                )
                for event, count in compression_quarantine.items():
                    lines.append(
                        f'headroom_compression_quarantine_total{{event="{_escape_label_value(event)}"}} {count}'
                    )
                lines.append("")

            lines.extend(
                [
                    "# HELP headroom_requests_by_provider Requests by provider",
                    "# TYPE headroom_requests_by_provider counter",
                ]
            )
            for provider, count in self.requests_by_provider.items():
                lines.append(
                    f'headroom_requests_by_provider{{provider="{_escape_label_value(str(provider))}"}} {count}'
                )
            lines.append("")

            lines.extend(
                [
                    "# HELP headroom_requests_by_model Requests by model",
                    "# TYPE headroom_requests_by_model counter",
                ]
            )
            for model, count in self.requests_by_model.items():
                lines.append(
                    f'headroom_requests_by_model{{model="{_escape_label_value(str(model))}"}} {count}'
                )
            lines.append("")

            if self.transform_timing_sum:
                lines.extend(
                    [
                        "# HELP headroom_transform_timing_ms_sum Sum of transform timing in milliseconds",
                        "# TYPE headroom_transform_timing_ms_sum counter",
                    ]
                )
                for name, total in self.transform_timing_sum.items():
                    lines.append(
                        f'headroom_transform_timing_ms_sum{{transform="{_escape_label_value(name)}"}} {round(total, 2)}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_transform_timing_ms_count Count of transform timing samples",
                        "# TYPE headroom_transform_timing_ms_count counter",
                    ]
                )
                for name, count in self.transform_timing_count.items():
                    lines.append(
                        f'headroom_transform_timing_ms_count{{transform="{_escape_label_value(name)}"}} {count}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_transform_timing_ms_max Maximum transform timing in milliseconds",
                        "# TYPE headroom_transform_timing_ms_max gauge",
                    ]
                )
                for name, max_value in self.transform_timing_max.items():
                    lines.append(
                        f'headroom_transform_timing_ms_max{{transform="{_escape_label_value(name)}"}} {round(max_value, 2)}'
                    )
                lines.append("")

            if stage_timing_sum_snapshot:
                lines.extend(
                    [
                        "# HELP headroom_stage_timing_ms_sum Sum of per-stage handler timings in milliseconds",
                        "# TYPE headroom_stage_timing_ms_sum counter",
                    ]
                )
                for (path_label, stage), total in stage_timing_sum_snapshot.items():
                    lines.append(
                        f'headroom_stage_timing_ms_sum{{path="{_escape_label_value(path_label)}",stage="{_escape_label_value(stage)}"}} {round(total, 2)}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_stage_timing_ms_count Count of per-stage handler timing samples",
                        "# TYPE headroom_stage_timing_ms_count counter",
                    ]
                )
                for (path_label, stage), count in stage_timing_count_snapshot.items():
                    lines.append(
                        f'headroom_stage_timing_ms_count{{path="{_escape_label_value(path_label)}",stage="{_escape_label_value(stage)}"}} {count}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_stage_timing_ms_max Maximum per-stage handler timing in milliseconds",
                        "# TYPE headroom_stage_timing_ms_max gauge",
                    ]
                )
                for (path_label, stage), max_value in stage_timing_max_snapshot.items():
                    lines.append(
                        f'headroom_stage_timing_ms_max{{path="{_escape_label_value(path_label)}",stage="{_escape_label_value(stage)}"}} {round(max_value, 2)}'
                    )
                lines.append("")

            # Shared Redis store availability (lazy import: module must not
            # require the redis package at import time). ``headroom_redis_checked``
            # is emitted for every configured feature so a store that has not
            # been called yet (or not built yet) stays visible;
            # ``headroom_redis_available`` is emitted only for observed ones (1
            # when available, 0 during an outage or backoff), so an unknown
            # store does not advertise connectivity.
            from headroom.cache.redis_client import states as _redis_states

            _states = _redis_states()
            if _states:
                lines.extend(
                    [
                        "# HELP headroom_redis_checked 1 when the shared Redis store has been called at least once, 0 when unobserved",
                        "# TYPE headroom_redis_checked gauge",
                    ]
                )
                for _label in sorted(_states):
                    lines.append(
                        f'headroom_redis_checked{{feature="{_escape_label_value(_label)}"}}'
                        f" {int(_states[_label] != 'unknown')}"
                    )
                lines.append("")

                _observed = [_label for _label in sorted(_states) if _states[_label] != "unknown"]
                if _observed:
                    lines.extend(
                        [
                            "# HELP headroom_redis_available 1 when the shared Redis store answered its last call, 0 during an outage or backoff",
                            "# TYPE headroom_redis_available gauge",
                        ]
                    )
                    for _label in _observed:
                        lines.append(
                            f'headroom_redis_available{{feature="{_escape_label_value(_label)}"}}'
                            f" {int(_states[_label] == 'available')}"
                        )
                    lines.append("")

            # Unit 3: WS session lifecycle gauges + duration histogram.
            lines.extend(
                [
                    "# HELP headroom_active_ws_sessions Active Codex WebSocket sessions",
                    "# TYPE headroom_active_ws_sessions gauge",
                    f"headroom_active_ws_sessions {self.active_ws_sessions}",
                    "",
                    "# HELP headroom_active_relay_tasks Active Codex WS relay tasks",
                    "# TYPE headroom_active_relay_tasks gauge",
                    f"headroom_active_relay_tasks {self.active_relay_tasks}",
                    "",
                ]
            )
            if self.ws_session_duration_sum_ms:
                lines.extend(
                    [
                        "# HELP headroom_ws_session_duration_ms_sum Sum of Codex WS session durations",
                        "# TYPE headroom_ws_session_duration_ms_sum counter",
                    ]
                )
                for cause, total in self.ws_session_duration_sum_ms.items():
                    lines.append(
                        f'headroom_ws_session_duration_ms_sum{{cause="{_escape_label_value(cause)}"}} {round(total, 2)}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_ws_session_duration_ms_count Count of completed Codex WS sessions",
                        "# TYPE headroom_ws_session_duration_ms_count counter",
                    ]
                )
                for cause, count in self.ws_session_duration_count.items():
                    lines.append(
                        f'headroom_ws_session_duration_ms_count{{cause="{_escape_label_value(cause)}"}} {count}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_ws_session_duration_ms_max Maximum Codex WS session duration",
                        "# TYPE headroom_ws_session_duration_ms_max gauge",
                    ]
                )
                for cause, max_value in self.ws_session_duration_max_ms.items():
                    lines.append(
                        f'headroom_ws_session_duration_ms_max{{cause="{_escape_label_value(cause)}"}} {round(max_value, 2)}'
                    )
                lines.append("")

            if self.waste_signals_total:
                lines.extend(
                    [
                        "# HELP headroom_waste_signal_tokens_total Tokens attributed to detected waste signals",
                        "# TYPE headroom_waste_signal_tokens_total counter",
                    ]
                )
                for signal_name, token_count in self.waste_signals_total.items():
                    lines.append(
                        f'headroom_waste_signal_tokens_total{{signal="{_escape_label_value(signal_name)}"}} {token_count}'
                    )
                lines.append("")

            if self.cache_by_provider:
                # The exposition format wants each family's samples grouped, so the
                # blocks below re-walk this dict once per family. Escape the provider
                # keys once here instead of at all eleven emission sites.
                cache_by_provider = {
                    _escape_label_value(str(name)): stats
                    for name, stats in self.cache_by_provider.items()
                }
                lines.extend(
                    [
                        "# HELP headroom_cache_read_tokens_total Provider cache read tokens",
                        "# TYPE headroom_cache_read_tokens_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_cache_read_tokens_total{{provider="{provider}"}} {stats["cache_read_tokens"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_cache_write_tokens_total Provider cache write tokens",
                        "# TYPE headroom_cache_write_tokens_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_cache_write_tokens_total{{provider="{provider}"}} {stats["cache_write_tokens"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_cache_write_ttl_tokens_total Provider cache write tokens by observed TTL bucket",
                        "# TYPE headroom_cache_write_ttl_tokens_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_cache_write_ttl_tokens_total{{provider="{provider}",ttl="5m"}} {stats["cache_write_5m_tokens"]}'
                    )
                    lines.append(
                        f'headroom_cache_write_ttl_tokens_total{{provider="{provider}",ttl="1h"}} {stats["cache_write_1h_tokens"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_cache_write_ttl_requests_total Provider cache write requests by observed TTL bucket",
                        "# TYPE headroom_cache_write_ttl_requests_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_cache_write_ttl_requests_total{{provider="{provider}",ttl="5m"}} {stats["cache_write_5m_requests"]}'
                    )
                    lines.append(
                        f'headroom_cache_write_ttl_requests_total{{provider="{provider}",ttl="1h"}} {stats["cache_write_1h_requests"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_uncached_input_tokens_total Input tokens not served from provider cache",
                        "# TYPE headroom_uncached_input_tokens_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_uncached_input_tokens_total{{provider="{provider}"}} {stats["uncached_input_tokens"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_provider_cache_requests_total Requests with provider cache observations",
                        "# TYPE headroom_provider_cache_requests_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_provider_cache_requests_total{{provider="{provider}"}} {stats["requests"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_provider_cache_hit_requests_total Requests with provider cache reads",
                        "# TYPE headroom_provider_cache_hit_requests_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_provider_cache_hit_requests_total{{provider="{provider}"}} {stats["hit_requests"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_provider_cache_bust_total Provider-specific cache bust count",
                        "# TYPE headroom_provider_cache_bust_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_provider_cache_bust_total{{provider="{provider}"}} {stats["bust_count"]}'
                    )
                lines.extend(
                    [
                        "",
                        "# HELP headroom_provider_cache_bust_write_tokens_total Provider cache write tokens attributed to busts",
                        "# TYPE headroom_provider_cache_bust_write_tokens_total counter",
                    ]
                )
                for provider, stats in cache_by_provider.items():
                    lines.append(
                        f'headroom_provider_cache_bust_write_tokens_total{{provider="{provider}"}} {stats["bust_write_tokens"]}'
                    )
                lines.append("")

            # Phase G PR-G3 remediation (C3): image-redacted counter
            # lives Python-side because base64 redaction is purely a
            # Python-proxy concern (request_logger.py). The Rust
            # proxy previously held a dead counter for this; that's
            # been removed in favour of this Python export.
            #
            # The counter is read at scrape-time from the module-
            # level redaction tracker rather than mirrored into the
            # PrometheusMetrics instance, so we never lose a count
            # to ordering between RequestLogger setup and metrics
            # init.
            from headroom.proxy.request_logger import redactions_total

            _append_metric(
                lines,
                name="proxy_image_generation_call_log_redacted_total",
                metric_type="counter",
                help_text=(
                    "Count of base64-encoded image payloads redacted from request "
                    "logs by the Python proxy's request logger"
                ),
                value=redactions_total(),
            )

            return "\n".join(lines)
