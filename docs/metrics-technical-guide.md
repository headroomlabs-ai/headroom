# Headroom Metrics — Dashboard Guide

What each metric shows, so you can build panels against it.

**Two endpoints.** Both are on the proxy (default `:8787`).

| Surface | How to get it | Use it for |
|---|---|---|
| **Prometheus** — `GET /metrics` | Always on, no config | Everything below. Start here. |
| **OpenTelemetry** — OTLP/HTTP | `HEADROOM_OTEL_METRICS_ENABLED=1` + `pip install "headroom-ai[proxy,otel]"` | Same data, dotted names, plus per-tenant labels |

Names differ between them: Prometheus uses `headroom_tokens_saved_total` (**milliseconds** for timings), OTel uses `headroom.proxy.tokens.saved` (**seconds**). Both are listed below.

---

## The savings panel — start here

**`headroom.proxy.tokens.saved`** is the headline number. It already combines compression + tool-schema deferral — no need to add anything to it.

| Metric | What it shows |
|---|---|
| **`headroom.proxy.tokens.saved`** *(OTel)* | **Total input tokens Headroom kept out of the request.** Compression + tool savings, combined. This is your hero number. |
| `headroom.proxy.savings.usd{source}` *(OTel)* | **Dollars saved**, split by layer: `compression`, `tool_schema`, `output_shaping`, `provider_cache`. Sum for the total. |
| `headroom_persistent_savings_tokens_saved_total` | Same tokens-saved number, but **survives proxy restarts**. Use for "lifetime saved" tiles. |
| `headroom_persistent_savings_compression_savings_usd_total` | **Lifetime dollars saved**, durable across restarts. |
| `headroom_tokens_input_total` | Input tokens actually sent upstream (post-compression). The denominator for a reduction %. |
| `headroom_tokens_output_total` | Output tokens returned by the provider. |

```promql
# Hero tile: tokens saved per second
rate(headroom_tokens_saved_total[5m])
  + sum(rate(headroom_savings_attributed_tokens_total{source="tool_search",realized="true"}[5m]))

# Context reduction %
100 * rate(headroom_tokens_saved_total[5m])
    / clamp_min(rate(headroom_tokens_input_total[5m]) + rate(headroom_tokens_saved_total[5m]), 1)

# Lifetime tiles (survive restart)
headroom_persistent_savings_tokens_saved_total
headroom_persistent_savings_compression_savings_usd_total
```

> **One catch on the Prometheus side.** `headroom_tokens_saved_total` is compression **only** — it leaves out tool-schema deferral. The OTel `headroom.proxy.tokens.saved` includes both. That's why the query above adds the `tool_search` term back in. On tool-heavy workloads the gap is large.

---

## Latency panel

All Prometheus timings are in **milliseconds**, exposed as `_sum` / `_count` / `_min` / `_max`. Build means with `rate(sum)/rate(count)`.

| Metric | What it shows |
|---|---|
| **`headroom_overhead_ms_*`** | **Latency Headroom itself adds.** Handler entry → end of compression. Excludes the LLM call. This is the "what does this cost us" number. |
| `headroom_latency_ms_*` | Total request duration, including the provider. |
| `headroom_ttfb_ms_*` | Time to first byte from upstream. Streaming requests only. |
| `headroom_stage_timing_ms_*{path,stage}` | Where time went inside the handler — `compression_first_stage`, `upstream_connect`, `memory_context`, etc. |
| `headroom_transform_timing_ms_*{transform}` | Time per compression transform. Use to find a slow transform. |

```promql
# Headroom's added overhead, mean ms
rate(headroom_overhead_ms_sum[5m]) / rate(headroom_overhead_ms_count[5m])

# End-to-end, mean ms
rate(headroom_latency_ms_sum[5m]) / rate(headroom_latency_ms_count[5m])

# Slowest stages
topk(5, rate(headroom_stage_timing_ms_sum[5m]) / rate(headroom_stage_timing_ms_count[5m]))
```

> **No percentiles are available.** There are no histogram buckets on `/metrics`, and the OTel histograms ship with default buckets that put every request into one bucket, so `histogram_quantile()` returns nonsense. **Means work fine.** For real p95/p99 today, use the `headroom perf` CLI.
>
> Also: divide each `_sum` by **its own** `_count`. Overhead and TTFB are only sampled when > 0, so their counts are smaller than the latency count.

---

## Cache panel

| Metric | What it shows |
|---|---|
| `headroom_provider_cache_hit_requests_total{provider}` | Requests that read from the provider's prompt cache. |
| `headroom_provider_cache_requests_total{provider}` | Requests with any cache activity. **The correct denominator for hit rate.** |
| `headroom_cache_read_tokens_total{provider}` | Tokens served from cache (the discounted ones). |
| `headroom_cache_write_tokens_total{provider}` | Tokens written into cache (these carry a premium). |
| `headroom_cache_write_ttl_tokens_total{provider,ttl}` | Cache writes split by TTL — `5m` vs `1h`. |
| `headroom_uncached_input_tokens_total{provider}` | Input tokens that missed cache entirely. |
| `headroom_cache_bust_total` | Requests where compression broke a cached prefix. **Should stay near zero.** |
| `headroom_cache_miss_attribution_total{provider,reason}` | Why a cached prefix missed — `ttl_expiry`, `prefix_change`, `unknown`. |
| `headroom_cache_miss_cause_total{provider,cause}` | The same misses (Anthropic only) by the first cache-key segment that changed. Closed set: `model_changed`, `tools_added`, `tools_removed`, `tools_reordered`, `tool_defer_toggled`, `tool_schema_changed`, `speed_changed` (`speed: "fast"` switched on or off), `system_volatile` (only timestamps, UUIDs or hashes in the system prompt differ), `system_changed`, `tool_choice_changed`, `thinking_changed`, `output_config_changed` (an explicit effort equal to the model's default counts as omitted), `ttl_downgraded` (a `cache_control` checkpoint now asks for a shorter TTL), `history_shortened`, `message_rewritten`, `images_added` / `images_removed` (images appeared in or left the prompt, which re-keys the message cache), `unknown` (nothing the proxy can see changed, e.g. provider-side eviction). |

`/stats` carries the same data under `prefix_cache.miss_attribution`: `totals` and
`by_provider` per reason, `causes` and `causes_by_provider` per cause, and `recent`, the
last 50 misses (timestamp, provider, model, reason, cause, `detail` such as `tool:WebSearch`
or `system[1]`, idle seconds, `rewrite_tokens` and `rewrite_usd`, the cost of this turn's
cache write). `recent` names models and tools, so network callers get it only with the
proxy token or from a dashboard CIDR (see the security model). No prompt content is kept.

A miss counts only when the previous turn left a cached prefix. Since cause attribution,
that includes the first turn of a lineage the proxy split off because the cache key changed
under a continuing conversation (tools, model, `tool_choice`, thinking, `output_config`,
or the system prompt under one `x-headroom-session-id`). Those turns used to be uncounted
cold starts, so miss totals and `prefix_change_pct` read higher than before for the same
traffic. Without `x-headroom-session-id` the session id hashes the model and system prompt,
so a model switch or system prompt change there still starts a new session and is a cold
start, not a `model_changed` or `system_*` miss. A split turn is linked to its predecessor
only when it extends the longest matching history of its session with a new assistant reply,
so a fan-out worker or a side query that shares an opening but has its own system prompt stays
a cold start. A side query that resends the whole conversation including the latest reply
cannot be told apart from a real system change and counts as one.

```promql
# Cache hit rate by provider
sum by (provider) (rate(headroom_provider_cache_hit_requests_total[5m]))
  / sum by (provider) (rate(headroom_provider_cache_requests_total[5m]))

# Compression breaking cache — alert if this rises
rate(headroom_cache_bust_total[5m])
```

> **Don't use `headroom_requests_cached_total` as a hit rate.** It mixes the provider's prompt cache with Headroom's own response cache into one boolean, so it measures neither.

---

## Traffic & health panel

| Metric | What it shows |
|---|---|
| `headroom_requests_total` | **Completed** requests — the denominator for success-side stats, not total traffic. A request that ended in a 4xx, 5xx or 429 never reaches it. Unlabelled. |
| `headroom_inbound_requests_total` | Every inbound HTTP request the proxy accepted, whatever the outcome. This is the all-traffic counter. |
| `headroom_requests_by_provider{provider}` | Traffic split by provider — `anthropic`, `openai`, `gemini`, `bedrock`… **Completed requests only**, same denominator as `headroom_requests_total`. Use `headroom_requests_failed_total{provider}` for the failure side. |
| `headroom_requests_by_model{model}` | Traffic split by model. Capped at 1024 distinct; overflow lands in `model="other"`, as do names with control characters or over 128 chars. Completed requests only. |
| `headroom_requests_failed_total{provider}` | Requests that failed upstream — **4xx and 5xx**, excluding 429. Excluded from `headroom_requests_total`, so add it back when you compute a rate. |
| `headroom_requests_rate_limited_total{source}` | Requests rejected with 429, by **either** Headroom's own rate limiter (`source="headroom"`) or the upstream provider (`source="upstream"`). Excluded from `headroom_requests_total`. |
| `headroom_compression_failed_total{reason}` | Compression failures — `timeout` or `error`. Fails open, so traffic keeps flowing but savings quietly stop. **Worth an alert.** |
| `headroom_compression_quarantine_total{event}` | Compression disabled after repeated timeouts — `activated`, `skipped`, `released`. |
| `headroom_inbound_requests_active` | In-flight requests, gauge. Counts all HTTP including `/metrics`. |
| `headroom_active_ws_sessions` | Live Codex WebSocket sessions, gauge. |

### `headroom_requests_total` is a denominator, not traffic

`headroom_requests_total` counts requests that **completed** — it has always been
incremented only on the success path, and since the outcome funnel started short-circuiting
at `>= 400`, every 4xx, 5xx and 429 drops out of it. So:

- `headroom_requests_total` + `headroom_requests_failed_total` + `headroom_requests_rate_limited_total`
  ≈ the requests the proxy forwarded upstream.
- `headroom_inbound_requests_total` is the honest all-traffic counter (it also counts
  `/metrics`, `/stats` and other non-proxy HTTP).

That is why the failure-rate query below adds `failed` back into its own denominator, and
why you should not "simplify" it to `… / rate(headroom_requests_total[5m])`: failures are
not in `requests_total`, so that form divides failures by successes and over-reports the
rate — badly, during exactly the incident you wrote it for (at 100% failures the denominator
goes to zero).

```promql
# Failure rate. The denominator deliberately re-adds `failed`: a failed request
# is NOT in headroom_requests_total, so requests_total alone is successes-only.
rate(headroom_requests_failed_total[5m])
  / clamp_min(rate(headroom_requests_total[5m]) + rate(headroom_requests_failed_total[5m]), 1)

# Failure rate by provider — which upstream is actually broken.
sum by (provider) (rate(headroom_requests_failed_total[5m]))
  / clamp_min(
      sum by (provider) (rate(headroom_requests_by_provider[5m]))
        + sum by (provider) (rate(headroom_requests_failed_total[5m])),
      1
    )

# Who is throttling you: your own limiter (raise the cap) vs the provider
# (back off, shard keys). Alert on these separately — they are different actions.
sum by (source) (rate(headroom_requests_rate_limited_total[5m]))

# Provider throttling only — the one that means "slow down".
rate(headroom_requests_rate_limited_total{source="upstream"}[5m])

# Savings silently stopped
sum by (reason) (rate(headroom_compression_failed_total[5m]))

# Traffic mix
sum by (provider) (rate(headroom_requests_by_provider[5m]))
```

> **Migration — these two counters gained labels.** `headroom_requests_failed_total` is now
> labelled by `provider` and `headroom_requests_rate_limited_total` by `source`, so an
> unaggregated query that used to return one series now returns several, and a panel or
> alert that graphed the bare counter will fan out into one line per label value.
> `sum without (provider) (rate(headroom_requests_failed_total[5m]))` and
> `sum without (source) (rate(headroom_requests_rate_limited_total[5m]))` reproduce the old
> single-series behaviour exactly. Both `source` series are exported from process start
> (including at zero); `failed` exports one series per provider that has actually failed, so
> it has no series at all until the first failure.
>
> The same split is available outside Prometheus: `/stats` carries
> `requests.rate_limited_by_source` and `requests.failed_by_provider` alongside the
> unlabelled `requests.rate_limited` / `requests.failed` totals (which are unchanged), the
> lifetime aggregate carries the same two maps, and the OTel counters
> `headroom.proxy.requests.rate_limited` / `.failed` carry `source` / `provider` attributes.

---

## Anthropic subscription panel

Only if you're on an Anthropic OAuth/subscription plan. OTel only, gauges, no labels.

| Metric | What it shows |
|---|---|
| `headroom.subscription.5h_utilization_pct` | How much of the 5-hour rate-limit window is used (0–100). |
| `headroom.subscription.7d_utilization_pct` | Same for the 7-day window. |
| `headroom.subscription.5h_seconds_to_reset` | Seconds until the 5-hour window resets. |
| `headroom.subscription.7d_seconds_to_reset` | Seconds until the 7-day window resets. |
| `headroom.subscription.overage_usd` | Extra-usage credits consumed, in dollars. |

---

## Attribution — where savings came from

| Metric | What it shows |
|---|---|
| `headroom_savings_attributed_tokens_total{source,realized}` | Tokens saved, broken out by named source. `source="tool_search"` is tool-schema deferral. |
| `headroom_savings_attributed_usd_total{source,realized}` | Dollars saved by source. **Gauge, can go negative** — don't `rate()` it. |
| `headroom_savings_attribution_events_total{source,realized}` | How often each source contributed. |
| `headroom_waste_signal_tokens_total{signal}` | Wasteful patterns *detected* in the input — `json_bloat`, `base64`, `repetition`, `reread`… This is diagnosis, **not savings**. |

These rows *explain* the headline total — they are never added to it.

---

## Compression internals

| Metric | What it shows |
|---|---|
| `headroom.compression.tokens.input` *(OTel)* | Tokens going into the compression pipeline. |
| `headroom.compression.tokens.output` *(OTel)* | Tokens coming out. |
| `headroom.compression.tokens.saved` *(OTel)* | The difference. Pipeline-level view of compression only. |
| `headroom.compression.runs` *(OTel)* | Pipeline executions. Note: **per pipeline run, not per request.** |
| `headroom.compression.pipeline.duration` *(OTel, seconds)* | How long the pipeline took. |
| `headroom.compression.transforms{transform}` *(OTel)* | Which transforms fired. **High cardinality — drop or aggregate at the collector.** |

---

## Five things that will break a dashboard

1. **Only savings counters survive a restart.** 55 of 60 Prometheus families reset to zero when the proxy restarts. Only `headroom_persistent_savings_*` is durable, and it needs `HEADROOM_WORKSPACE_DIR` on a persistent volume — otherwise it resets on every deploy.

2. **No percentiles anywhere.** Use means. See the latency section.

3. **`headroom_latency_ms` measures differently for streaming.** On streaming requests the timer starts *after* compression, so end-to-end is `latency + overhead`. On non-streaming it's just `latency`. Don't mix both in one panel.

4. **A 5xx erases its own savings.** Requests that fail upstream are dropped from every savings and token counter. During a provider incident, savings rates look artificially clean while throughput falls.

5. **`/metrics` needs auth if you set a proxy token.** With `HEADROOM_PROXY_TOKEN` set, any non-loopback scraper must send `Authorization: Bearer <token>` (or `X-Headroom-Proxy-Token: <token>`). Loopback is always exempt. The proxy removes the token from every request before forwarding it, so it never reaches a model provider.

---

## Metrics the docs mention that don't exist

If panels came back empty, this is probably why. These names appear in the published docs but not in the code:

`headroom_compression_ratio` · `headroom_latency_seconds` (and `_bucket`) · `headroom_cache_hits_total` · `headroom_cache_misses_total` · `headroom_cost_usd_total` · the `mode="optimize"` label on `headroom_requests_total`

The shipped `examples/grafana/headroom-dashboard.json` also filters every panel on `pool` and `hook` labels that no metric emits — the dropdowns will be permanently empty. Its metric names are otherwise correct.

---

## Setup reference

```bash
# Prometheus — nothing to do, GET /metrics is always on

# OpenTelemetry
pip install "headroom-ai[proxy,otel]"
export HEADROOM_OTEL_METRICS_ENABLED=1
export HEADROOM_OTEL_METRICS_ENDPOINT=https://otel.corp.example/v1/metrics
export HEADROOM_OTEL_METRICS_HEADERS="authorization=Bearer XXX"
export HEADROOM_OTEL_RESOURCE_ATTRIBUTES="service.instance.id=$HOSTNAME"
```

| Variable | Default | Notes |
|---|---|---|
| `HEADROOM_OTEL_METRICS_ENABLED` | `0` | Master switch |
| `HEADROOM_OTEL_METRICS_EXPORTER` | `otlp_http` | Or `console`. No gRPC exporter exists. |
| `HEADROOM_OTEL_METRICS_ENDPOINT` | unset | Passed verbatim — `/v1/metrics` is **not** appended |
| `HEADROOM_OTEL_METRICS_HEADERS` | unset | `k=v,k2=v2` |
| `HEADROOM_OTEL_METRICS_EXPORT_INTERVAL_MS` | `10000` | |
| `HEADROOM_OTEL_SERVICE_NAME` | `headroom-proxy` | |
| `HEADROOM_OTEL_RESOURCE_ATTRIBUTES` | unset | **Set `service.instance.id` here** — Headroom doesn't, and replicas will collide |

Verify with `curl -s localhost:8787/stats | jq .otel`.

**Multi-tenant labels:** `register_otel_metric_attribute_provider()` adds request-scoped attributes (tenant, team, cost centre) to every OTel datapoint. Max 16 attributes, 256 chars each.

**Air-gapped deployments:** `HEADROOM_OFFLINE=1` refuses every connection Headroom itself decides to make to a destination Headroom itself chose. That is the whole list, not a sample: the anonymous usage beacon (which is **on by default**), the update check, the license/usage reporter, **OTLP metric and Langfuse trace export**, HuggingFace / Kompress / fastembed model and tokenizer downloads (Python and Rust), the remote Kompress endpoint, the `headroom install` release-binary and codebase-memory-mcp downloads, litellm's import-time pricing-table refresh, CrewAI's import-time install tracking, the BFCL eval-dataset fetch and the provider SDK clients the eval harness drives, GitHub Copilot device-flow auth and token exchange, the Anthropic / Codex / Copilot subscription pollers, the OpenAI embedders, the Headroom Cloud compression modes in the ASGI and LiteLLM integrations, and the TLS diagnostics (`headroom doctor --network` endpoint checks and the certificate-chain re-probe after an upstream TLS failure).

Four things are deliberately still allowed, and they are the complete set of exceptions:

1. **Your traffic through the proxy.** Requests you send *through* Headroom are still forwarded to the upstream you configured. That is your traffic, not Headroom's, and an air-gapped deployment points it at an on-prem endpoint — refusing it would mean refusing to be a proxy.
2. **Operator-configured local endpoints.** Today that is exactly one thing: the Ollama embedder, whose address comes entirely from your configuration and defaults to `http://localhost:11434`. No hard-coded internet host is permitted under this exception.
3. **Loopback.** Health and readiness probes against your own proxy on `127.0.0.1` (`headroom doctor`, the installers, the MCP sidecar).
4. **Paths an `is_offline()` check already makes unreachable**, where no connection is ever built in the first place.

Those four are enumerated with written reasons in `_EGRESS_ALLOWLIST` in `tests/test_offline_egress_chokepoint.py`, which fails the build if a new egress path appears that is neither guarded nor one of them. There is no category for "known violation": a path that can dial the internet with the flag set is a bug. A refusal reaches you as a message — a Click error on the CLI, a named "model unavailable" from a model loader, a logged line from a background poller — never as a traceback and never as a silent degradation. Enforcing the same policy at the network layer as well is still good practice; it is no longer the only thing standing between you and Headroom-initiated egress.

litellm's pricing-table refresh is refused by setting `LITELLM_LOCAL_MODEL_COST_MAP=True` before litellm is imported, so it holds only when Headroom is the first thing in the process to import litellm. A host that imports litellm before Headroom, such as a LiteLLM proxy loading the Headroom callback, has made that fetch already and must set the variable itself. Offline, cost and savings figures use the pricing table bundled with the installed litellm release, so a model released after it prices as unknown. Online, `HEADROOM_PRICE_REFRESH=on` also makes the proxy download the current table in the background once it is serving and daily after that (`headroom/pricing/live_prices.py`); it is off by default.

OTLP export is refused loudly: with `HEADROOM_OFFLINE=1` set, `HEADROOM_OTEL_METRICS_ENABLED=1` plus the default `otlp_http` exporter makes the proxy exit 78 at startup with an explanation, rather than quietly dropping metrics. There is no exemption for a collector that looks local — an in-cluster address is not reliably distinguishable from an internet one. For metrics under an air-gap, either scrape `localhost:8787/metrics` or set `HEADROOM_OTEL_METRICS_EXPORTER=console`, both of which stay on-box. `HEADROOM_KOMPRESS_ENDPOINT` and `HEADROOM_LANGFUSE_ENABLED` are refused the same way, for the same reason.

---

## The anonymous beacon: per-turn fields

Not a dashboard metric: this is what the opt-out usage beacon reports about individual model calls, listed here so every field has one place it is defined. `headroom telemetry --show` prints a real example, and `HEADROOM_BEACON=off`, `DO_NOT_TRACK=1` or `HEADROOM_OFFLINE=1` turns it off along with the rest of the beacon.

A **turn** is one model API call through the proxy. A session event carries a `turns` section when the proxy captured at least one, which it does for Anthropic `/v1/messages`, OpenAI `/v1/chat/completions`, OpenAI `/v1/responses` over HTTP and WebSocket (Codex), and `/v1/compress`. Gemini, batch and MCP traffic counts in `session.turns` and not here, and so does a round the proxy adds to a WebSocket session itself.

Two of these see less than the rest:

- **WebSocket.** A frame that names a `previous_response_id` carries only what is new, so its `context` and message count cover that and not the whole conversation.
- **`/v1/compress`.** The caller talks to the provider, so the proxy does not know when the prompt cache was used or whether it hit. These turns are left out of `gap`, `gap_ratio`, `shared_gap` and `cold`, and their `endpoint` is `other`. Gemini and Converse bodies are not described. A Responses body is described only in gateway mode, where the answer holds the whole request; otherwise its turn is in `skipped`. A gateway turn whose usage is relayed to another replica counts in `session.turns` there and is not described.

The section is read from the request body the client sent and the body the proxy forwarded, after the forwarded bytes are chosen and off the request path. Token figures are estimates (characters per token), good for shares of a context and for before/after ratios, not for billing. Idle time and retrieval lag are measured per conversation, in memory; no conversation identifier is sent.

### Aggregates, over every turn

| Field | Meaning |
|---|---|
| `layout` | Version of the row layout below. |
| `n` | Turns described. |
| `dropped` | Turns the proxy set out to describe and could not: the body was not read before the response finished, could not be parsed, had more than 100,000 elements, or the reader's queue was full. |
| `skipped` | Turns it did not set out to describe, because no body went upstream through the proxy's own forwarder: the response cache answered, a translated backend did, or `/v1/compress` timed out. A response-cache hit also leaves the conversation's idle clock where it was. A request that never reaches the capture is in neither count: one the proxy refuses, and one over 16 MB, which is forwarded untouched by the plain passthrough. `session.turns` minus `n`, `dropped` and `skipped` is those and the paths that capture nothing. |
| `compared` | Turns whose forwarded body was compared with the client's. `folds` covers these. |
| `context.system` · `.tool_defs` · `.text` · `.tool_use` · `.tool_result` · `.thinking` · `.opaque` | Estimated tokens in the forwarded request, by what they are: system prompt, tool definitions, user and assistant prose, tool call names and arguments, tool output, visible thinking, and opaque payloads the client must send back (thinking signatures, encrypted reasoning). |
| `context.media_blocks` | Images, documents and other parts with no text to estimate. A count. |
| `hist.tool_calls` | Histogram (`edges`, `counts`) of tool calls in the assistant turn each request answers. Bucket 0 is a turn that answers none: a new prompt. More than one is the agent calling tools in parallel. |
| `hist.new_results` | Histogram of tool results that arrived with each request. |
| `tools[]` `{tool, n}` | Those tool calls by category: `read`, `bash`, `grep`, `glob`, `edit`, `write`, `web_fetch`, `web_search`, `task`, `todo`, `retrieve` (Headroom's own retrieval tool), `mcp` (any tool whose name starts with `mcp_`) or `other`. A tool's own name is never sent. |
| `folds[]` `{class, n, tokens_in, tokens_out}` | New tool results by what the proxy did to them, with estimated tokens as received and as forwarded. Classes below. Covers the first 256 new results of a turn. |
| `markers_emitted` | Retrieval markers the proxy wrote into new tool results. |
| `retrieval.n` · `.client` · `.server` | Retrievals of folded content: all, those the client ran (seen in the assistant turn it sent back), and those the proxy served inside one request. At most 64 are read from one turn. |
| `retrieval.lag_edges` | Bucket edges for `lag`, in turns. |
| `retrieval.by[]` `{class, n, rode_along, lag_unknown, lag}` | Retrievals by the class of the fold they reversed. `rode_along`: those that shared their assistant turn with other tool calls. `lag_unknown`: those whose marker this process did not see written (an earlier run, another conversation). `lag`: the rest, as a histogram of turns between the request that carried the marker and the response that asked for the retrieval. |
| `gap` `{edges_s, hits, misses}` | Prompt-cache hits and misses by idle time since the conversation's previous turn: from when the provider processed that turn (its arrival plus its time to first byte, not the end of its stream; a buffered reply, which has no first byte timed, counts from its completion) to this request's arrival. Requests that overlap use the newest refresh at or before their own arrival, and a turn with none is in neither list. A turn the provider refused or failed does not restart the clock. The edges run to 7,200 s with one either side of an hour (3,300 and 3,900). |
| `ttl[]` `{ttl, n}` | Turns by the cache lifetime the forwarded request asked for: `none` (no breakpoint), `5m`, `1h`, `other`, or `implicit` where the provider caches without being asked. With several breakpoints it is the longest. |
| `hist.breakpoints` | Histogram of `cache_control` breakpoints in the forwarded request, the proxy's own included. |
| `gap_ratio` `{edges, hits, misses, early}` | The same idle time divided by that lifetime (300 s, 3,600 s, or for `implicit` and `other` the lifetime the proxy's cache tracker assumes). A request with no breakpoint has no lifetime and is not counted. Under 1 the cache should still be warm. `early` is the misses with nothing changed (no cold event, and the turn before one the proxy described) and the request's own lifetime not yet over. Not every one of them is the provider evicting early: Anthropic looks back only 20 content blocks from a breakpoint for a cached prefix, so a turn that added more than that since the last breakpoint misses with the cache still warm, and it is counted here too. It does not depend on `miss`, whose tracker times every request against one configured lifetime. |
| `shared_gap` `{hits, misses}` | Like `gap`, over the same edges, but idle time since any conversation through this proxy last sent the same model, system prompt and tools to the same kind of endpoint under the same tenant key. A request the provider refused or failed is not counted and does not reset the clock. The proxy remembers the last 512 such segments, in memory, by digest. |
| `read_ratio` `{edges, counts}` | For turns the proxy expected a cached prefix on: cached tokens read over tokens expected. `counts` is none read, then under 0.5, under 0.95, and the rest. Tells a partial hit from a full miss. The proxy has that expectation for Anthropic turns and buffered OpenAI Chat turns; streamed OpenAI Chat and Responses turns have none, so they are absent here, from `hist.prefix_size`, and (their lifetime being `implicit`) from `gap_ratio`. |
| `hist.prefix_size` | Histogram of those expected cached tokens. |
| `cold[]` `{event, n}` | Turns that could not have found the conversation's cache warm, by the first thing that changed: `first_turn`, `endpoint_changed`, `model_switch`, `tools_changed`, `system_changed`, `history_rewritten`. `history_rewritten`: the forwarded request no longer starts with the messages the previous one carried (compared by a digest that leaves cache breakpoints out), or carries fewer. A turn that follows one the proxy did not describe reports none: what changed is not known. Conversations that open with the same first message share a record; the last 8 histories are kept and a turn is compared with the one it extends. The system prompt is the system messages that lead the conversation, and tools are compared without their cache breakpoints. |
| `endpoint[]` `{endpoint, n}` | Turns by kind of provider endpoint, from the upstream host: `anthropic`, `bedrock` (a `bedrock-runtime` host), `vertex` (an `aiplatform` host), `openai`, `azure`, `other`. The host itself is not kept. |
| `miss[]` `{reason, n}` | Cache misses by cause: `ttl_expiry`, `prefix_change`, `unknown`. |
| `stop[]` `{reason, n}` | Turns by stop reason: `end_turn`, `tool_use`, `max_tokens`, `stop_sequence`, `pause_turn`, `refusal`, `other`, `unknown`. The OpenAI paths report `unknown`. |

**Fold classes.** `passthrough`: forwarded as it arrived. `lossless`: reformatted, recoverable from the forwarded text. `terminal_cleanup`: control codes removed. `lossy_retrievable`: cut, with a marker to retrieve the original. `ccr_backed`: reformatted, with the remainder held for retrieval. `lossy`: cut, no marker. `rewritten`: changed, and the strategy labels do not say which of these it was. `unknown`: a retrieval whose fold could not be identified. A class is read from the prefix of the strategy's label, so a strategy named for its class is counted correctly without a change here.

### Rows, a capped sample

`rows.data` holds a uniform sample of at most 32 turns and `rows.retrieval_data` at most 16 turns that carried a retrieval, drawn from `rows.seen` and `rows.retrieval_seen` turns. They are what make joint questions answerable (retrieval lag by context size by model family, or tool calls per turn by harness). If an event is too large to send, rows of `rows.data` are dropped first, only as many as it takes and evenly across the sample, down to 8; then content-shape rows down to 16; then the rest of each. `rows.truncated` is set, and `rows.retrieval_data` and the aggregates are kept. Only when no such row is left and the event is still too large is the whole `turns` section left out.

A row is a string of dot-separated integers, in the order named by `rows.fields`. It has no identifier and no timestamp, and the rows are sent sorted, so their order says nothing about when a turn happened. **Bucket** means the bit length of the value: 0 for zero, otherwise *k* for a value in [2^(k-1), 2^k).

| Field | Value |
|---|---|
| `family` | Model family, of the model the proxy forwarded (a router may send another than was asked for): 0 other, 1 opus, 2 sonnet, 3 haiku, 4 fable, 5 mythos, 6 gpt, 7 gemini. |
| `harness` | The harness that sent the turn, from the same fixed list `client_usage` uses: 0 one outside the list, 1 none identified, then 2 aider, 3 anthropic_cli, 4 antigravity, 5 claude, 6 claude_code, 7 claude_vscode, 8 codex, 9 copilot, 10 cursor, 11 droid, 12 grok_build, 13 omp, 14 openclaw, 15 opencode, 16 strands, 17 zed. |
| `stop` | Stop reason: 0 unknown, 1 end_turn, 2 tool_use, 3 max_tokens, 4 stop_sequence, 5 pause_turn, 6 refusal, 7 other. |
| `kind` | 0 served from the response cache (never sampled: those turns are in `skipped`), 1 upstream 5xx, 2 4xx, 3 passed through, 4 compression saved nothing, 5 compression saved tokens, 6 nothing to compress. |
| `gap` | 0 for a conversation's first turn and for a `/v1/compress` turn, else 1 + the `gap.edges_s` bucket of the idle time before it, from the previous response to this request's arrival. |
| `miss` | Cache miss cause: 0 none, 1 ttl_expiry, 2 prefix_change, 3 unknown. |
| `uncached` · `cache_read` · `cache_write` · `output` | Buckets of the provider-reported token counts. |
| `system` · `tool_defs` · `text` · `tool_use` · `tool_result` · `thinking` · `opaque` | Buckets of the estimated context tokens, as in `context`. |
| `msgs` | Bucket of the number of messages in the request. |
| `tool_calls` | Tool calls in the assistant turn this request answers, at most 31. |
| `tool` | Their category when they share one (0 other, 1 mcp, 2 retrieve, 3 read, 4 bash, 5 grep, 6 glob, 7 edit, 8 write, 9 web_fetch, 10 web_search, 11 task, 12 todo), 99 when mixed. |
| `new_results` | Tool results that arrived with this request, at most 31. |
| `results_in` · `results_out` | Buckets of their estimated tokens as received and as forwarded. |
| `lossy_folds` | New results that were cut, at most 31. |
| `markers` | Retrieval markers written on this turn, at most 31. |
| `retrievals` | Retrievals seen on this turn, at most 15. |
| `others` | Tool calls that rode along with the first retrieval, at most 31. |
| `lag` | Turns between the first retrieval and its marker, at most 62. Meaningful when `flags` has 4. |
| `fold` | Class of the fold the first retrieval reversed: 0 unknown, 1 passthrough, 2 lossless, 3 terminal_cleanup, 4 lossy_retrievable, 5 ccr_backed, 6 lossy, 7 rewritten. |
| `overhead` · `ttfb` · `total` | Buckets of compression, time-to-first-upstream-byte and total milliseconds. `ttfb` is 0 when it was not measured. |
| `flags` | Sum of: 1 the forwarded body was compared, 2 a retrieval was served by the proxy, 4 `lag` is known. |
| `ttl` | Cache lifetime asked for: 0 none, 1 5m, 2 1h, 3 other, 4 implicit. |
| `gap_ratio` | 0 when there is no gap or no lifetime, else 1 + the `gap_ratio.edges` bucket. |
| `shared_gap` | 0 when the segment was not seen before, else 1 + the `gap.edges_s` bucket of its idle time. |
| `read_ratio` | 0 when no cached prefix was expected, 1 none read, 2 under half, 3 under 0.95, 4 the rest. |
| `cold_event` | 0 none, 1 first_turn, 2 model_switch, 3 tools_changed, 4 system_changed, 5 history_rewritten, 6 endpoint_changed. |
| `endpoint` | 0 other, 1 anthropic, 2 bedrock, 3 vertex, 4 openai, 5 azure. |
| `prefix_size` | Bucket of the expected cached tokens. |

### What is never in it

Message text, tool inputs and outputs, tool names, file paths, URLs, commands, request and message ids, API keys, `metadata.user_id` and the retrieval-marker hashes used to match a retrieval to its fold, the digests used to tell whether two requests share a system prompt, tools and history, the tenant key, the model id, the upstream host and any timestamp. `tests/test_turn_telemetry.py` sends requests with a canary string in each of those places and fails if one reaches the wire. The receiver (`deploy/beacon/worker.js`) applies its own allowlist: an unknown field is dropped, a row is stored only if it is digits and dots, and a tool only if it is one of the categories above.

---
