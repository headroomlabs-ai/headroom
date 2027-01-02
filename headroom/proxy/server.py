"""Headroom Proxy Server - Production Ready.

A full-featured LLM proxy with optimization, caching, rate limiting,
and observability.

Features:
- Context optimization (SmartCrusher, CacheAligner — live-zone-only after Phase B)
- Semantic caching (save costs on repeated queries)
- Rate limiting (token bucket)
- Retry with exponential backoff
- Cost tracking and budgets
- Request tagging and metadata
- Provider fallback
- Prometheus metrics
- Full request/response logging

Usage:
    python -m headroom.proxy.server --port 8787

    # With Claude Code:
    ANTHROPIC_BASE_URL=http://localhost:8787 claude
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import contextvars
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import signal
import ssl
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from ..backends.base import Backend
    from ..cache.compression_cache import CompressionCache
    from ..memory.tracker import MemoryTracker
    from .outcome import RequestOutcome


import httpx

try:
    import uvicorn
    from fastapi import Depends, FastAPI, HTTPException, Request, Response
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from headroom._version import __version__
from headroom.agent_savings import DEFAULT_PROFILE, proxy_pipeline_kwargs
from headroom.cache.compression_feedback import get_compression_feedback
from headroom.cache.compression_store import format_retrieval_miss_detail, get_compression_store
from headroom.ccr import (
    CCR_TOOL_NAME,
    # Batch processing
    CCRResponseHandler,
    ContextTracker,
    ContextTrackerConfig,
    ResponseHandlerConfig,
    parse_tool_arguments,
    parse_tool_call,
)
from headroom.ccr.response_handler import retrieval_payload
from headroom.ccr_files import saved_files
from headroom.config import (
    DEFAULT_EXCLUDE_TOOLS,
    CacheAlignerConfig,
    ReadLifecycleConfig,
    resolve_omlx_target_api_url,
)
from headroom.dashboard import get_dashboard_html
from headroom.exceptions import ConfigurationError
from headroom.log_safety import (
    LOG_FORMAT,
    SingleLineFormatter,
    describe_exception,
    redact_url,
    safe_id,
)
from headroom.name_selection import normalize_names
from headroom.observability import (
    LangfuseTracingConfig,
    OTelMetricsConfig,
    configure_langfuse_tracing,
    configure_otel_metrics,
    get_langfuse_tracing_status,
    get_otel_metrics_status,
    shutdown_headroom_tracing,
    shutdown_otel_metrics,
)
from headroom.offline import (
    OFFLINE_ENV,
    OfflineEgressBlocked,
    apply_offline_env,
    guard_egress,
    is_offline,
)
from headroom.pipeline import PipelineExtensionManager, PipelineStage
from headroom.providers.proxy_routes import register_provider_routes
from headroom.providers.registry import (
    DEFAULT_ANTHROPIC_API_URL,
    DEFAULT_CLOUDCODE_API_URL,
    DEFAULT_GEMINI_API_URL,
    DEFAULT_OPENAI_API_URL,
    DEFAULT_VERTEX_API_URL,
    build_proxy_provider_runtime,
    create_proxy_backend,
    format_backend_status,
    resolve_api_targets,
)
from headroom.proxy import runtime_env
from headroom.proxy.audit import is_auditable_path, record_admin_action
from headroom.proxy.auth_mode import (
    CLIENT_UA_MAP,
    classify_client,
    classify_credential,
    should_stamp_codex_client,
)
from headroom.proxy.auth_policy import client_version_from_user_agent
from headroom.proxy.background_compression import BackgroundCompressor
from headroom.proxy.budget_basis_policy import resolve_estimated_basis_policy
from headroom.proxy.buffered_ccr_response import DEFAULT_BUFFERED_CCR_GRACE_SECONDS

# =============================================================================
# Extracted modules (re-exported for backward compatibility)
# =============================================================================
from headroom.proxy.cost import (
    CostTracker,
    build_prefix_cache_stats,
    build_session_summary,
    merge_cost_stats,
    request_cost_usd,
)
from headroom.proxy.forwarded_headers import resolve_client_ip
from headroom.proxy.helpers import (
    COMPRESSION_CACHE_MAX_ENTRIES,
    COMPRESSION_CACHE_TTL_SECONDS,
    COMPRESSION_TIMEOUT_SECONDS,
    EAGER_PRELOAD_TIMEOUT_SECONDS,
    MAX_COMPRESSION_CACHE_SESSIONS,
    RETRYABLE_OVERLOAD_STATUSES,
    RequestWriteTrace,
    _setup_file_logging,
    is_anthropic_auth,  # noqa: F401
    jitter_delay_ms,
    memory_storage_root_from_config,
    overload_retry_is_futile,
    resolve_display_provider,
    retry_after_ms,
    tool_search_deferral_enabled,
)
from headroom.proxy.internal_header_policy import FRONT_RELAY_PROOF_HEADER
from headroom.proxy.kompress_health_detail_policy import (
    KOMPRESS_DETAIL_LOADED,
    KOMPRESS_DETAIL_NOT_CACHED,
    KOMPRESS_DETAIL_NOT_INSTALLED,
    KOMPRESS_DETAIL_WARM_FAILED,
    KOMPRESS_DETAIL_WARMING,
    public_detail,
)
from headroom.proxy.loop_callback_failure_policy import is_known_websocket_callback_failure
from headroom.proxy.loopback_guard import (
    _normalized_http_origin,
    effective_request_scheme,
    is_ip_literal_host_header,
    is_loopback_host,
    is_loopback_host_header,
)
from headroom.proxy.malloc_trim import trim_periodically
from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler

# Data models (extracted to headroom/proxy/models.py for maintainability)
from headroom.proxy.model_router import ModelRouter, ModelRouterConfig
from headroom.proxy.models import (
    PROXY_CONFIG_SECRET_FIELDS,
    ProxyConfig,
    default_periodic_malloc_trim,
)
from headroom.proxy.modes import (
    PROXY_MODE_CACHE,
    PROXY_MODE_TOKEN,
    is_token_mode,
    normalize_proxy_mode,
    read_maturation_inert_reason,
)
from headroom.proxy.orphan_watchdog import (
    orphan_grace_seconds,
    orphan_watchdog_enabled,
    orphan_watchdog_loop,
)
from headroom.proxy.probe_recorder import probe_recorder_from_env
from headroom.proxy.project_context import (
    classify_project,
    set_current_project,
    set_registered_cwd,
    strip_project_path_prefix,
)
from headroom.proxy.project_policy import split_project_path
from headroom.proxy.prometheus_metrics import PrometheusMetrics
from headroom.proxy.query_log_policy import (
    install_access_log_query_filter,
    redact_query_string_for_log,
)
from headroom.proxy.rate_limiter import TokenBucketRateLimiter
from headroom.proxy.readiness import ReadinessGate, gateway_mode
from headroom.proxy.request_body_limit import RequestBodyLimitMiddleware
from headroom.proxy.request_logger import RequestLogger
from headroom.proxy.savings_tracker import LITELLM_AVAILABLE
from headroom.proxy.semantic_cache import SemanticCache
from headroom.proxy.ssl_context import (
    build_httpx_verify,
    describe_trust_policy,
    ensure_process_trust_if_owned,
)
from headroom.proxy.tcp_keepalive import install_tcp_keepalive
from headroom.proxy.tool_schema_savings_policy import tool_schema_saved_from_tags
from headroom.proxy.upstream_guard import bind_upstream_client, upstream_client_key
from headroom.proxy.upstream_pinning import install_upstream_pinning
from headroom.proxy.upstream_watchdog import (
    DEFAULT_UPSTREAM_WATCHDOG_SECONDS,
    SHUTDOWN_CLOSE_TIMEOUT_SECONDS,
    UpstreamClientGeneration,
    UpstreamClientRetirer,
    close_upstream_client,
    install_upstream_watchdog,
)
from headroom.proxy.warmup import WarmupRegistry
from headroom.proxy.workspace_registry import resolve_registered_cwd
from headroom.proxy.ws_session_registry import WebSocketSessionRegistry
from headroom.subscription.base import get_quota_registry, reset_quota_registry
from headroom.subscription.codex_rate_limits import get_codex_rate_limit_state
from headroom.subscription.copilot_quota import get_copilot_quota_tracker
from headroom.subscription.tracker import (
    configure_subscription_tracker,
    get_subscription_tracker,
)
from headroom.telemetry import get_telemetry_collector
from headroom.telemetry.beacon import beacon_off_reason, is_beacon_enabled, is_telemetry_enabled
from headroom.telemetry.session import (
    record_client_version,
    record_credential,
    record_request_agent,
)
from headroom.telemetry.toin import get_toin
from headroom.transforms import (
    CacheAligner,
    CompressionStrategy,
    ContentRouter,
    ContentRouterConfig,
    TransformPipeline,
    is_tree_sitter_available,
)

AnyLLMBackend: Any = None
LiteLLMBackend: Any = None

fcntl: Any = None
try:
    import fcntl as _fcntl

    fcntl = _fcntl
    HAS_FCNTL = True
except ImportError:
    HAS_FCNTL = False

_AGENT_LABELS: dict[str, str] = {
    "claude": "Claude",
    "claude-code": "Claude",
    "claude_cli": "Claude",
    "claude-code-cli": "Claude",
    "codex": "Codex",
    "codex-cli": "Codex",
    "cursor": "Cursor",
    "grok_build": "Grok Build",
    "copilot": "GitHub Copilot",
    "github-copilot": "GitHub Copilot",
    "aider": "Aider",
    "zed": "Zed",
    "opencode": "OpenCode",
    "openclaw": "OpenClaw",
    "gemini": "Gemini",
    "google": "Gemini",
    "vertex:google": "Gemini",
    "anthropic": "Claude",
    "openai": "OpenAI",
    "unknown": "Unidentified",
}

_AGENT_SOURCE_PRIORITY: dict[str, int] = {
    "unknown": 0,
    "provider": 1,
    "model": 2,
    "stack": 3,
    "client": 4,
}


def _normalize_agent_key(raw: Any) -> str | None:
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if not value:
        return None
    value = value.replace(" ", "-").replace("_", "-")
    if value.startswith("wrap-"):
        value = value.removeprefix("wrap-")
    if value in {"claude-cli", "claude-code", "claude-code-cli"}:
        return "claude-code"
    if value in {"codex-cli", "codex"}:
        return "codex"
    if value in {"github-copilot", "copilot"}:
        return "copilot"
    if value in {"google", "vertex-google", "vertex:google"}:
        return "gemini"
    return value


def _agent_label(agent_key: str) -> str:
    if agent_key in _AGENT_LABELS:
        return _AGENT_LABELS[agent_key]
    return agent_key.replace("-", " ").replace("_", " ").title()


def _classify_agent_from_log(entry: dict[str, Any]) -> tuple[str, str, str]:
    raw_tags = entry.get("tags")
    tags = raw_tags if isinstance(raw_tags, dict) else {}
    for source, candidate in (
        ("client", tags.get("client")),
        ("stack", tags.get("stack") or tags.get("headroom-stack")),
    ):
        key = _normalize_agent_key(candidate)
        if key:
            return key, _agent_label(key), source

    model = str(entry.get("model") or "").lower()
    if "codex" in model:
        return "codex", _agent_label("codex"), "model"
    if "claude" in model:
        return "claude-code", _agent_label("claude-code"), "model"
    if "gemini" in model:
        return "gemini", _agent_label("gemini"), "model"

    key = _normalize_agent_key(entry.get("provider"))
    if key:
        return key, _agent_label(key), "provider"

    return "unknown", _agent_label("unknown"), "unknown"


def _remap_provider_counts(counts: dict[str, int], config: ProxyConfig) -> dict[str, int]:
    """Relabel ``openai`` upstream counts with the configured display provider.

    Display only — the stored metrics key stays ``openai`` (issue #1533).
    Collisions (none today) are summed defensively.
    """
    out: dict[str, int] = {}
    for provider, count in counts.items():
        display = resolve_display_provider(
            provider,
            openai_api_url=config.openai_api_url,
            provider_name=config.provider_name,
        )
        out[display] = out.get(display, 0) + int(count)
    return out


def _build_agent_usage_summary(
    logs: list[dict[str, Any]],
    *,
    requests_by_provider: dict[str, int],
    requests_by_model: dict[str, int],
    global_before_tokens: int,
    global_after_tokens: int,
    global_tokens_saved: int,
    global_output_tokens: int,
) -> dict[str, Any]:
    agents: dict[str, dict[str, Any]] = {}

    def _agent_row(agent_key: str, label: str, source: str) -> dict[str, Any]:
        row = agents.setdefault(
            agent_key,
            {
                "agent": agent_key,
                "label": label,
                "source": source,
                "requests": 0,
                "before_tokens": 0,
                "after_tokens": 0,
                "output_tokens": 0,
                "tokens_saved": 0,
                "models": {},
                "providers": {},
                "has_exact_tokens": False,
            },
        )
        if _AGENT_SOURCE_PRIORITY.get(source, 0) > _AGENT_SOURCE_PRIORITY.get(
            str(row.get("source") or "unknown"), 0
        ):
            row["source"] = source
        return row

    for entry in logs:
        agent_key, label, source = _classify_agent_from_log(entry)
        row = _agent_row(agent_key, label, source)
        before = max(0, int(entry.get("input_tokens_original") or 0))
        after = max(0, int(entry.get("input_tokens_optimized") or 0))
        saved = max(0, int(entry.get("tokens_saved") or 0))
        output = max(0, int(entry.get("output_tokens") or 0))
        provider = str(entry.get("provider") or "unknown")
        model = str(entry.get("model") or "unknown")

        row["requests"] += 1
        row["before_tokens"] += before
        row["after_tokens"] += after
        row["output_tokens"] += output
        row["tokens_saved"] += saved
        row["providers"][provider] = int(row["providers"].get(provider, 0)) + 1
        row["models"][model] = int(row["models"].get(model, 0)) + 1
        if before > 0 or after > 0 or saved > 0:
            row["has_exact_tokens"] = True

    if not agents:
        inferred_model_counts: dict[str, int] = {}
        for model, count in requests_by_model.items():
            model_lower = str(model).lower()
            if "codex" in model_lower:
                key = "codex"
            elif "claude" in model_lower:
                key = "claude-code"
            elif "gemini" in model_lower:
                key = "gemini"
            else:
                continue
            inferred_model_counts[str(model)] = int(count)

        provider_request_count = sum(max(0, int(count)) for count in requests_by_provider.values())
        inferred_request_count = sum(max(0, count) for count in inferred_model_counts.values())
        use_model_fallback = (
            inferred_request_count > 0 and inferred_request_count == provider_request_count
        )

        if not use_model_fallback:
            for provider, count in requests_by_provider.items():
                key = _normalize_agent_key(provider) or "unknown"
                row = _agent_row(key, _agent_label(key), "provider")
                row["requests"] += int(count)
                row["providers"][provider] = int(row["providers"].get(provider, 0)) + int(count)
        for model, count in requests_by_model.items():
            model_lower = str(model).lower()
            if "codex" in model_lower:
                key = "codex"
            elif "claude" in model_lower:
                key = "claude-code"
            elif "gemini" in model_lower:
                key = "gemini"
            else:
                continue
            if not use_model_fallback:
                continue
            row = _agent_row(key, _agent_label(key), "model")
            row["requests"] += int(count)
            row["models"][str(model)] = int(row["models"].get(str(model), 0)) + int(count)

    rows: list[dict[str, Any]] = []
    for row in agents.values():
        before = int(row["before_tokens"])
        saved = int(row["tokens_saved"])
        after = int(row["after_tokens"])
        if before == 0 and (after > 0 or saved > 0):
            before = after + saved
        savings_percent = round((saved / before) * 100.0, 2) if before else 0.0
        row["before_tokens"] = before
        row["savings_percent"] = savings_percent
        row["after_percent"] = round((after / before) * 100.0, 2) if before else 0.0
        row["share_of_saved_percent"] = (
            round((saved / global_tokens_saved) * 100.0, 2) if global_tokens_saved else 0.0
        )
        row["share_of_requests_percent"] = 0.0
        rows.append(row)

    total_requests = sum(int(row["requests"]) for row in rows)
    for row in rows:
        row["share_of_requests_percent"] = (
            round((int(row["requests"]) / total_requests) * 100.0, 2) if total_requests else 0.0
        )

    rows.sort(
        key=lambda row: (
            int(row.get("tokens_saved", 0)),
            int(row.get("before_tokens", 0)),
            int(row.get("requests", 0)),
        ),
        reverse=True,
    )

    return {
        "agents": rows,
        "totals": {
            "requests": total_requests,
            "before_tokens": global_before_tokens,
            "after_tokens": global_after_tokens,
            "output_tokens": global_output_tokens,
            "tokens_saved": global_tokens_saved,
            "savings_percent": (
                round((global_tokens_saved / global_before_tokens) * 100.0, 2)
                if global_before_tokens
                else 0.0
            ),
        },
        "coverage": {
            "logged_requests": len(logs),
            "exact_token_rows": sum(1 for row in rows if row.get("has_exact_tokens")),
            "mode": "request_logs" if logs else "aggregate_fallback",
        },
    }


# Suppress "[transformers] PyTorch was not found" warning emitted when
# transformers is imported for availability checks (e.g. kompress ONNX probe).
# PyTorch is optional in headroom; the warning is not actionable for operators.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# One record per line on stderr too (container logs): a line break in a
# request-derived value must not start a forged record. basicConfig is a no-op
# when the host process configured the root logger already.
_stderr_handler = logging.StreamHandler()
_stderr_handler.setFormatter(SingleLineFormatter(LOG_FORMAT))
logging.basicConfig(level=logging.INFO, handlers=[_stderr_handler])
logger = logging.getLogger("headroom.proxy")

# Liveness/readiness probe routes: auth-exempt, and logged at DEBUG.
_HEALTH_PROBE_PATHS = frozenset({"/health", "/livez", "/readyz"})
_in_readiness_probe: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "headroom_readiness_probe", default=False
)


def _filter_httpx_probe_log(record: logging.LogRecord) -> bool:
    # Use the probe's sanitized diagnostics in place of HTTPX request logs.
    return record.levelno != logging.INFO or not _in_readiness_probe.get()


logging.getLogger("httpx").addFilter(_filter_httpx_probe_log)

# How long the background warm-up waits out an in-flight first-touch import
# before giving up on its one retry (see _warm).
_WARM_BUSY_WAIT_SECONDS = 300.0
# What the readiness gate compresses to prove a freshly loaded Kompress works.
# Long enough to clear Kompress's minimum input size (64 words), and loose
# enough prose that a working model drops some of it.
_KOMPRESS_SELF_TEST_TEXT = " ".join(
    [
        "This paragraph exists only so that the proxy can check, once at startup,",
        "that the freshly loaded compression model really does run end to end.",
        "It is deliberately wordy and repetitive, and it says very little, so",
        "that a working model has plenty of filler words that it can safely drop.",
    ]
    * 3
)


def _output_reduction_payload(shaper_active: bool, est: Any = None) -> dict[str, Any]:
    """/stats payload for the output-shaping layer.

    A deployment whose shaper is off (rollout-blocked channel, kill switch,
    disabled config) is shaping nothing, so /stats must not publish the
    persisted ledger's estimate as this deployment's live layer: the ledger
    survives restarts and can span periods or key schemas where arms
    accumulated unshaped traffic — which is how a rollout-blocked stable
    install came to advertise a "measured" -147.9% output reduction it never
    performed. The ledger itself stays untouched; only the claim is gated.

    Every branch emits the SAME key set, nulls where a value does not exist,
    so a consumer reading ``ci_low_percent`` or ``band_is_ci`` cannot KeyError
    on the inactive or no-data paths. Numeric totals stay 0 rather than null:
    callers already sum them.
    """
    payload: dict[str, Any] = {
        "available": False,
        "active": bool(shaper_active),
        "method": None,
        "band_is_ci": None,
        "tokens_saved": 0,
        "baseline_tokens": 0,
        "reduction_percent": 0.0,
        "ci_low_percent": None,
        "ci_high_percent": None,
        "requests": 0,
    }
    if not shaper_active:
        payload["available"] = True
        payload["method"] = "inactive"
        return payload
    if getattr(est, "n_requests", 0) <= 0:
        return payload
    payload.update(
        {
            "available": True,
            "method": est.kind,  # "measured" | "estimated" | "modelled"
            # A modelled band is the spread between the two benchmarked
            # models, not a sampling CI. The UI must not call it one.
            "band_is_ci": est.kind != "modelled",
            "tokens_saved": round(est.tokens_saved),
            "baseline_tokens": round(est.baseline_tokens),
            "reduction_percent": round(est.pct, 1),
            "ci_low_percent": round(est.ci_low_pct, 1),
            "ci_high_percent": round(est.ci_high_pct, 1),
            "requests": est.n_requests,
        }
    )
    return payload


def _code_syntax_breaker_status() -> dict[str, Any]:
    """Per-language AST-compression breaker state, or {} if unavailable."""
    try:
        from headroom.transforms.code_compressor import syntax_breaker_status

        return syntax_breaker_status()
    except Exception:  # pragma: no cover - defensive; stats must not fail
        return {}


class _SuppressCancelledErrorFilter(logging.Filter):
    """Hide expected uvicorn CancelledError tracebacks during shutdown."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno == logging.ERROR and record.exc_info:
            exc_type = record.exc_info[0]
            if exc_type is not None and issubclass(exc_type, asyncio.CancelledError):
                return False
        return True


LoopExceptionHandler = Callable[[asyncio.AbstractEventLoop, dict[str, Any]], object]


class LoopFailureDetails(TypedDict):
    message: Any | None
    exception: str | None


class LoopHealthState(TypedDict):
    status: str
    known_failures: int
    last_known_failure: LoopFailureDetails | None


class CompressionQuarantinedError(asyncio.TimeoutError):
    """Compression was skipped while a timed-out worker was still running.

    Inherit from ``asyncio.TimeoutError`` rather than the builtin directly so
    Python 3.10 callers classify quarantine bypasses exactly like executor
    timeouts. The two exception classes only became aliases in Python 3.11.
    """


_MULTI_WORKER_CONFIG_ENV = "HEADROOM_PROXY_CONFIG_JSON"
# The workers' copy of the config's credentials travels in an owner-only file,
# not in the environment every child process inherits; this names the file.
_MULTI_WORKER_SECRETS_ENV = "HEADROOM_PROXY_CONFIG_SECRETS_FILE"


def _save_prefix_state_on_exit_signal(store: Any, path: str) -> Callable[[], None]:
    """Save prefix-tracker state as soon as an exit signal arrives.

    ``HeadroomProxy.shutdown`` saves it too, but uvicorn runs the lifespan
    shutdown only after waiting up to ``timeout_graceful_shutdown`` for
    in-flight requests, so a supervisor that SIGKILLs sooner (a desktop app's
    short stop, systemd's ``TimeoutStopSec``) loses that save whenever a request
    is open. This wraps the handler uvicorn installed (the lifespan runs inside
    its ``capture_signals``), so uvicorn's shutdown is unchanged and the later
    save still writes the newer state. The save runs on the event loop, never
    inside the signal handler, so it cannot read a tracker that a paused
    coroutine was midway through updating.

    Returns the undo, for the lifespan's shutdown: it restores each handler
    that is still this wrapper (one another owner installed since is left
    alone) and turns the wrapper into a pass-through, so a wrapper that could
    not be removed never schedules onto this lifespan's closed loop.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None  # signals are only delivered to the main thread
    loop = asyncio.get_running_loop()
    active = True
    saved = False

    def save() -> None:
        nonlocal saved
        if not saved:
            saved = True
            store.save_state(path)

    def chained(previous: Callable[[int, Any], Any]) -> Callable[[int, Any], None]:
        def handler(signum: int, frame: Any) -> None:
            if active:
                with contextlib.suppress(RuntimeError):  # loop closed without a shutdown
                    loop.call_soon_threadsafe(save)
            previous(signum, frame)

        return handler

    installed: list[tuple[int, Any, Callable[[int, Any], None]]] = []
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
        if sig is None:
            continue
        previous = signal.getsignal(sig)
        if not callable(previous):
            continue  # nobody installed a handler: keep the default exit
        handler = chained(previous)
        signal.signal(sig, handler)
        installed.append((sig, previous, handler))

    def undo() -> None:
        nonlocal active
        active = False
        if threading.current_thread() is not threading.main_thread():
            return
        for sig, previous, handler in installed:
            if signal.getsignal(sig) is handler:
                signal.signal(sig, previous)

    return undo


# Env var that opts out of the Rust core deployment smoke test (Hotfix-A0).
# Default behavior: hard-fail at startup if `headroom._core` is unimportable
# (Finding #2 in HEADROOM_PROXY_LOG_FINDINGS_2026_05_03.md — production
# deployment was silently running without the Rust extension and degrading
# every compressed request to a Python-only path or a no-op).
#
# Set to the literal string "false" to start the proxy in degraded
# Python-only mode. Any other value (including unset) keeps the
# fail-loud behavior.
_RUST_CORE_REQUIRED_ENV = "HEADROOM_REQUIRE_RUST_CORE"

# sysexits.h(3) — EX_CONFIG. Process supervisors (systemd, k8s, docker)
# treat this as a deliberate configuration failure rather than a crash, so
# they won't restart-loop on a broken deployment.
_EXIT_CONFIG = 78

# Hard bound on one /readyz upstream probe, waiting for the probe lock included.
READYZ_UPSTREAM_CHECK_DEADLINE_SECONDS = 10.0


def _check_rust_core() -> tuple[str, str | None]:
    """Verify the Rust extension `headroom._core` is loadable at startup.

    Returns a `(status, error)` tuple:
      - ``("loaded", None)``     — `headroom._core.hello()` returned the
        expected sentinel.
      - ``("disabled", reason)`` — opt-out env var was set; proxy starts
        in Python-only degraded mode. `reason` carries the underlying
        import error (or ``None`` if the import actually succeeded).
      - ``("missing", reason)``  — never returned: this branch calls
        ``sys.exit(78)`` so the proxy refuses to start. The branch exists
        only as a typed sentinel for callers that want to reason about
        all three states (e.g. health endpoints).

    Behavior is gated by the ``HEADROOM_REQUIRE_RUST_CORE`` env var:
    any value other than ``"false"`` (case-insensitive) keeps the
    fail-loud default.
    """
    require = os.environ.get(_RUST_CORE_REQUIRED_ENV, "true").strip().lower() != "false"
    try:
        from headroom._core import hello as _rust_hello

        marker = _rust_hello()
    except Exception as exc:  # ImportError, but also any init-time PyO3 failure
        reason = f"{type(exc).__name__}: {exc}"
        if not require:
            logger.warning(
                "event=rust_core_disabled reason=%r opt_out_env=%s=false mode=python_only_degraded",
                reason,
                _RUST_CORE_REQUIRED_ENV,
            )
            return ("disabled", reason)
        # Fail loud. Print to stderr in addition to logging so operators
        # see it even if the logging handler is mis-configured.
        #
        # On Windows the usual cause is not a missing build but a present
        # binary the OS refuses to load: `_core.pyd` ships unsigned, so
        # Smart App Control / WDAC / antivirus can block it (issue #2918).
        # "rebuild the wheel" is useless advice there, so name the real
        # cause and point at the degraded mode instead.
        windows_hint = ""
        if sys.platform == "win32":
            windows_hint = (
                "    windows: a 'DLL load failed' or 'blocked by application control policy'\n"
                "             error usually means Smart App Control, WDAC, or antivirus\n"
                "             blocked the (unsigned) _core.pyd rather than the wheel being\n"
                "             broken. Check Event Viewer > Applications and Services Logs >\n"
                "             Microsoft > Windows > CodeIntegrity/Operational for event 3033.\n"
            )
        msg = (
            f"FATAL: Rust extension `headroom._core` not loadable.\n"
            f"    error: {reason}\n"
            f"{windows_hint}"
            f"    fix:   `make build-wheel && pip install --force-reinstall "
            f"target/wheels/headroom_*.whl`\n"
            f"    opt-out: set {_RUST_CORE_REQUIRED_ENV}=false to start in "
            f"degraded Python-only mode (proxy stays up and forwards traffic "
            f"unoptimized)\n"
        )
        logger.error("event=rust_core_missing reason=%r action=exit_78", reason)
        print(msg, file=sys.stderr, flush=True)
        sys.exit(_EXIT_CONFIG)

    # Import succeeded; sanity-check the marker so we catch a stale or
    # mis-linked .so where the symbol name resolves but returns garbage.
    if marker != "headroom-core":
        reason = f"unexpected marker {marker!r}"
        if not require:
            logger.warning(
                "event=rust_core_disabled reason=%r opt_out_env=%s=false",
                reason,
                _RUST_CORE_REQUIRED_ENV,
            )
            return ("disabled", reason)
        msg = (
            f"FATAL: Rust extension `headroom._core` is loaded but the "
            f"marker function returned {marker!r}; expected 'headroom-core'.\n"
            f"    fix:   rebuild: `make build-wheel && pip install "
            f"--force-reinstall target/wheels/headroom_*.whl`\n"
        )
        logger.error("event=rust_core_marker_mismatch marker=%r action=exit_78", marker)
        print(msg, file=sys.stderr, flush=True)
        sys.exit(_EXIT_CONFIG)

    logger.info("event=rust_core_loaded marker=%r", marker)
    return ("loaded", None)


def _refuse_offline_egress(blocked: OfflineEgressBlocked, feature: str, fix: str) -> None:
    """Turn a startup-time air-gap refusal into a clean exit, never a traceback.

    ``OfflineEgressBlocked`` derives from ``BaseException``, so nothing in the
    lifespan's own ``except Exception`` will catch it and it would otherwise
    escape uvicorn as an unhandled error — killing a proxy that had been
    serving traffic, with a stack trace instead of an explanation, and before
    ``app.state.startup_error`` exists to record why. ``_check_rust_core``
    above already settled the shape for a startup refusal: say what is wrong,
    say how to fix it, exit 78 (``EX_CONFIG``).
    """
    msg = (
        f"FATAL: {feature} needs outbound network access, but "
        f"{OFFLINE_ENV}=1 forbids it.\n"
        f"    refused: {blocked}\n"
        f"    fix:     {fix}\n"
    )
    logger.error(
        "event=offline_egress_refused feature=%r reason=%r action=exit_78",
        feature,
        str(blocked),
    )
    print(msg, file=sys.stderr, flush=True)
    sys.exit(_EXIT_CONFIG)


def _configure_observability_or_refuse() -> None:
    """Install the metric/trace exporters, refusing cleanly under an air-gap.

    Both exporters call ``guard_egress`` before they build a client, so under
    ``HEADROOM_OFFLINE`` they raise rather than dial. Catching that here is what
    keeps the refusal a refusal: these two calls sit OUTSIDE ``lifespan``'s own
    ``try``/``except Exception``, and ``OfflineEgressBlocked`` is a
    ``BaseException``, so an uncaught one escapes uvicorn as an unhandled error
    — a proxy that had been serving traffic dies on a traceback with
    ``app.state.startup_error`` never set.
    """
    _preflight_offline_egress()
    try:
        configure_otel_metrics(OTelMetricsConfig.from_env(default_service_name="headroom-proxy"))
    except OfflineEgressBlocked as blocked:
        _refuse_offline_egress(
            blocked,
            "OTLP metric export (HEADROOM_OTEL_METRICS_ENABLED)",
            "set HEADROOM_OTEL_METRICS_EXPORTER=console or scrape /metrics "
            "(both stay on-box), or unset HEADROOM_OTEL_METRICS_ENABLED",
        )
    try:
        configure_langfuse_tracing(
            LangfuseTracingConfig.from_env(default_service_name="headroom-proxy")
        )
    except OfflineEgressBlocked as blocked:
        _refuse_offline_egress(
            blocked,
            "Langfuse OTLP trace export (HEADROOM_LANGFUSE_ENABLED)",
            "unset HEADROOM_LANGFUSE_ENABLED; Langfuse ingestion has no on-box mode",
        )


def _preflight_offline_egress() -> None:
    """Refuse, at startup, any configuration that asks for egress while offline.

    Runs before the observability exporters are configured and before the
    compressors are preloaded. Without it the same contradiction surfaces later
    and worse: the OTLP exporter raised out of ``lifespan`` with a raw
    traceback, and the remote Kompress endpoint was not noticed until a request
    reached for the compressor.
    """
    if not is_offline():
        return
    endpoint = os.environ.get("HEADROOM_KOMPRESS_ENDPOINT", "").strip()
    if endpoint:
        try:
            guard_egress("remote Kompress inference", endpoint)
        except OfflineEgressBlocked as blocked:
            _refuse_offline_egress(
                blocked,
                "remote Kompress compression (HEADROOM_KOMPRESS_ENDPOINT)",
                "unset HEADROOM_KOMPRESS_ENDPOINT to use the local Kompress "
                "model, or unset " + OFFLINE_ENV + " if this box is not air-gapped",
            )


# Compression pipeline timeout in seconds


from headroom.proxy.handlers import (  # noqa: E402
    AnthropicHandlerMixin,
    BatchHandlerMixin,
    BedrockHandlerMixin,
    GeminiHandlerMixin,
    OpenAIHandlerMixin,
    StreamingMixin,
)
from headroom.proxy.handlers.openai import (  # noqa: E402
    _is_allowed_websocket_origin,
    _normalize_origin,
    _origin_matches_env_allowlist,
)


def _is_cors_listed_origin(origin: str) -> bool:
    """True when ``origin`` is listed in HEADROOM_CORS_ORIGINS (``*`` lists nothing).

    Explicit CORS entries are a full-origin grant independent of the
    destination scheme.
    """
    normalized = _normalize_origin(origin)
    if normalized is None:
        return False
    listed = (
        _normalize_origin(entry.strip())
        for entry in os.environ.get("HEADROOM_CORS_ORIGINS", "").split(",")
        if entry.strip() and entry.strip() != "*"
    )
    return normalized in listed


def _is_local_peer(request: Request) -> bool:
    """True for a native loopback peer or a vouched-for container host gateway."""
    from headroom.proxy.loopback_guard import (
        _container_gateway_vouched,
        is_container_host_gateway,
    )

    client = getattr(request, "client", None)
    peer = getattr(client, "host", None) if client is not None else None
    if is_loopback_host(peer):
        return True
    return is_container_host_gateway(peer) and _container_gateway_vouched(request)


def _host_origin_is_allowlisted(request: Request, host_header: str) -> bool:
    """True when this request's own Host origin is explicitly env-allowlisted."""
    entries = [
        entry.strip()
        for env_name in ("HEADROOM_WS_ORIGINS", "HEADROOM_CORS_ORIGINS")
        for entry in os.environ.get(env_name, "").split(",")
        if entry.strip() and entry.strip() != "*"
    ]
    if not entries:
        return False
    scheme = effective_request_scheme(request)
    return _origin_matches_env_allowlist(f"{scheme}://{host_header}", entries)


def _has_browser_provenance(headers: Any) -> bool:
    """True when a request carries browser-set Origin/Referer/Sec-Fetch provenance."""
    return any(
        headers.get(name)
        for name in (
            "referer",
            "sec-fetch-site",
            "sec-fetch-mode",
            "sec-fetch-dest",
            "sec-fetch-user",
        )
    )


#: :data:`FRONT_RELAY_PROOF_HEADER` (imported) is what the Rust front adds to a
#: request it relays for a caller that proved it holds ``HEADROOM_PROXY_TOKEN``
#: there. The value is derived from the token (:func:`front_relay_proof`), so
#: only a process that knows the token can produce it.
_FRONT_RELAY_PROOF_CONTEXT = b"headroom-front-relay-v1\0"
#: Header the Rust front sets to ``1`` on every request it relays for a caller
#: that is not local there, whatever ``Host`` it sends (and drops from what
#: clients send). Not a secret: it only takes local trust away.
FRONT_REMOTE_HEADER = "x-headroom-front-remote"
#: ``Host`` the Rust front sends for every caller that is not local there.
_FRONT_RELAY_HOST = "headroom-remote.invalid"

#: Names a container uses to reach a proxy on its host. Docker Desktop and
#: Podman deliver those connections from a loopback peer. A network's DNS can
#: answer them too, so they count only for a request with no browser provenance
#: on the proxy's own port.
_CONTAINER_HOST_ALIASES = frozenset({"host.docker.internal", "host.containers.internal"})
_BROWSER_PROVENANCE_HEADERS = ("origin", "referer", "sec-fetch-site", "sec-fetch-mode")

_ORIGIN_LIST_ENVS = ("HEADROOM_WS_ORIGINS", "HEADROOM_CORS_ORIGINS")


_SCHEME_DEFAULT_PORTS = {"http": 80, "ws": 80, "https": 443, "wss": 443}


def _listed_hosts() -> set[tuple[str, int | None]]:
    """``(host, port)`` of every origin in HEADROOM_WS_ORIGINS / HEADROOM_CORS_ORIGINS.

    The port is the origin's explicit port, else its scheme's default (``None``
    for an unknown scheme). The scheme itself is not compared (see
    :func:`_is_listed_host`).
    """
    hosts: set[tuple[str, int | None]] = set()
    for env in _ORIGIN_LIST_ENVS:
        for entry in os.environ.get(env, "").split(","):
            entry = entry.strip()
            if not entry or entry == "*":
                continue
            try:
                parts = urlsplit(entry)
                port = parts.port
            except ValueError:
                continue
            if parts.hostname:
                if port is None:
                    port = _SCHEME_DEFAULT_PORTS.get(parts.scheme.lower())
                hosts.add((parts.hostname.lower().rstrip("."), port))
    return hosts


def _host_header_key(host_header: str) -> tuple[str, int | None] | None:
    """``(host, port)`` of a ``Host`` header; ``port`` is ``None`` when it names none."""
    try:
        parts = urlsplit(f"//{host_header.strip()}")
        port = parts.port
    except ValueError:
        return None
    if not parts.hostname:
        return None
    return parts.hostname.lower().rstrip("."), port


def _is_listed_host(host_header: str) -> bool:
    """Whether a ``Host`` names an origin listed in HEADROOM_WS_ORIGINS / HEADROOM_CORS_ORIGINS.

    Compared by host and port, not scheme: the proxy runs without
    ``proxy_headers``, so behind a TLS-terminating reverse proxy it sees
    ``http`` for an ``https`` page. A ``Host`` without a port matches a listed
    origin on either scheme's default port.
    """
    key = _host_header_key(host_header)
    if key is None:
        return False
    host, port = key
    return any(
        listed_host == host and (listed_port == port or (port is None and listed_port in (80, 443)))
        for listed_host, listed_port in _listed_hosts()
    )


def front_relay_proof(token: str) -> str:
    """The value the Rust front sends in :data:`FRONT_RELAY_PROOF_HEADER`."""
    return hashlib.sha256(_FRONT_RELAY_PROOF_CONTEXT + token.encode("utf-8")).hexdigest()


def _is_front_relay(headers: Mapping[str, str], proof: bytes) -> bool:
    """A request carrying the Rust front's proof for this proxy's token.

    Accepted from any peer, as the token itself is: a front in a container
    reaches this proxy from the bridge gateway on Linux, not from loopback.
    """
    sent = headers.get(FRONT_RELAY_PROOF_HEADER)
    return (
        bool(proof)
        and sent is not None
        and hmac.compare_digest(sent.encode("utf-8", "replace"), proof)
    )


def _loopback_trusted(
    peer: str | None,
    host_header: str | None,
    headers: Mapping[str, str],
    own_port: int | None,
) -> bool:
    """Whether a caller counts as local: loopback peer *and* a local ``Host``.

    A loopback peer alone is not enough: a page whose hostname was pointed at
    127.0.0.1 connects from loopback with its own name in ``Host``. Local names
    are loopback literals and ``localhost``; the container host aliases count
    too, but only on this proxy's own port and for a request without browser
    provenance. This is the rule for the token exemption on both transports.
    A request the Rust front marks as relayed for a remote caller
    (:data:`FRONT_REMOTE_HEADER`) is never local, whatever its ``Host``: a
    containerised front reaching this proxy as ``host.docker.internal``
    arrives from loopback under Docker Desktop.
    """
    if headers.get(FRONT_REMOTE_HEADER) is not None:
        return False
    if not is_loopback_host(peer):
        return False
    if is_loopback_host_header(host_header):
        return True
    key = _host_header_key(host_header) if host_header else None
    if key is None or key[0] not in _CONTAINER_HOST_ALIASES:
        return False
    return key[1] == own_port and not any(headers.get(h) for h in _BROWSER_PROVENANCE_HEADERS)


def _own_port(scope: Mapping[str, Any]) -> int | None:
    server = scope.get("server")
    return server[1] if server and len(server) > 1 else None


def _host_with_default_port(host_header: str | None, scope: Mapping[str, Any]) -> str | None:
    """``host_header`` with the connection scheme's default port when it names none."""
    key = _host_header_key(host_header) if host_header else None
    if key is None or key[1] is not None:
        return host_header
    default = _SCHEME_DEFAULT_PORTS.get(str(scope.get("scheme", "http")))
    return f"{host_header}:{default}" if default else host_header


def _request_loopback_trusted(request: Request) -> bool:
    client = getattr(request, "client", None)
    peer = getattr(client, "host", None) if client is not None else None
    headers = request.headers
    host = _host_with_default_port(headers.get("host"), request.scope)
    return _loopback_trusted(peer, host, headers, _own_port(request.scope))


def _refused_loopback_host(request: Request) -> str | None:
    """The ``Host`` to refuse for a loopback peer, or ``None`` to go on.

    A loopback peer with a ``Host`` that is not local (see
    :func:`_loopback_trusted`) and not listed in HEADROOM_WS_ORIGINS /
    HEADROOM_CORS_ORIGINS is refused whatever else it sends: that is the shape
    of a page whose hostname was pointed at 127.0.0.1, and browsers differ in
    which provenance headers (``Origin``, ``Sec-Fetch-*``) such a request carries.
    A same-host reverse proxy or a hosts-file alias lists its name there.
    """
    client = getattr(request, "client", None)
    peer = getattr(client, "host", None) if client is not None else None
    if not is_loopback_host(peer) or _request_loopback_trusted(request):
        return None
    host_header = request.headers.get("host") or ""
    return None if _is_listed_host(host_header) else host_header


def _is_refused_browser_request(request: Request) -> bool:
    """Return True for a browser request from a page the proxy does not trust.

    The proxy adds operator credentials (extra headers, the Copilot token,
    provider env keys) to what it forwards, and loopback callers skip the
    proxy token, so a page open in the user's browser must not be able to
    drive it with a "simple" request (``text/plain`` body, no preflight).

    Requests without browser provenance pass. With ``Origin``, an origin
    listed in ``HEADROOM_WS_ORIGINS`` / ``HEADROOM_CORS_ORIGINS`` passes, as
    does a page served from this proxy's own scheme/Host origin unless the
    peer is local with a non-loopback Host or is remote with a non-IP-literal
    Host (DNS rebinding; the Host origin must be allowlisted instead). Without
    ``Origin``, a cross-site subresource load is refused unless it is a
    top-level navigation; any other browser provenance under a Host untrusted
    for that peer is refused on every method except a cross-site/``none``
    top-level navigation. Non-browser clients send no provenance and pass.
    """
    headers = request.headers
    origin = headers.get("origin")
    host_header = headers.get("host")
    local_peer = _is_local_peer(request)

    if origin:
        request_scheme = effective_request_scheme(request)
        if _is_allowed_websocket_origin(
            dict(headers), request_scheme=request_scheme
        ) or _is_cors_listed_origin(origin):
            return False
        if not host_header or (local_peer and not is_loopback_host_header(host_header)):
            return True
        if not _request_has_same_origin_or_no_provenance(request, host_header):
            return True
        if not local_peer and not is_ip_literal_host_header(host_header):
            return not _host_origin_is_allowlisted(request, host_header)
        return False

    fetch_site = (headers.get("sec-fetch-site") or "").lower()
    fetch_mode = (headers.get("sec-fetch-mode") or "").lower()
    if fetch_site == "cross-site" and fetch_mode != "navigate":
        return True
    if _has_browser_provenance(headers):
        # Browser provenance under a Host untrusted for this peer is a
        # DNS-rebinding request. Non-browser clients (the Rust front relaying
        # remote SDK traffic, tunnels) send none of these, so they still pass.
        if host_header and _host_origin_is_allowlisted(request, host_header):
            return False
        host_trusted = (
            is_loopback_host_header(host_header)
            if local_peer
            else is_ip_literal_host_header(host_header)
        )
        if not host_trusted and not (
            fetch_mode == "navigate" and fetch_site in {"cross-site", "none"}
        ):
            return True
    return False


def _is_cors_preflight(request: Request) -> bool:
    """A browser's CORS preflight, which ``CORSMiddleware`` answers without calling a route.

    Same test as that middleware applies, plus a non-empty ``Origin``: any other
    ``OPTIONS`` request is passed on to a route, so it still needs the token.
    """
    return (
        request.method == "OPTIONS"
        and bool(request.headers.get("origin"))
        and "access-control-request-method" in request.headers
    )


def _check_state_level(config: ProxyConfig, level: str) -> None:
    """Refuse settings a ``HEADROOM_STATE`` level forbids (``no_content``, ``none``).

    Both levels forbid content on disk, in shared stores and in logs; ``none``
    also forbids keeping it in memory for a later turn. The one check:
    ``run_server`` calls it before uvicorn forks workers (a worker that raises
    is respawned forever) and ``_apply_state_level`` calls it for embedders
    that build the app directly.
    """
    from headroom.cache.compression_store import PAYLOAD_PREVIEW_ENV, payload_preview_enabled
    from headroom.cache.shared_sessions import STORE_ENV
    from headroom.proxy.helpers import codex_wire_debug_enabled
    from headroom.proxy.probe_recorder import RECORD_DIR_ENV

    ccr_backend = (os.environ.get("HEADROOM_CCR_BACKEND") or "").strip().lower()
    ccr_retrieval = (os.environ.get("HEADROOM_CCR_RETRIEVAL") or "").strip().lower()
    keepers = {
        "--log-messages / HEADROOM_LOG_MESSAGES": config.log_full_messages,
        "--codex-wire-debug / HEADROOM_CODEX_WIRE_DEBUG": codex_wire_debug_enabled(),
        RECORD_DIR_ENV: bool(os.environ.get(RECORD_DIR_ENV, "").strip()),
        f"{PAYLOAD_PREVIEW_ENV} (tool output in logs)": payload_preview_enabled(),
        f"HEADROOM_CCR_BACKEND={ccr_backend}": ccr_backend not in ("", "memory", "sqlite"),
        f"HEADROOM_CCR_RETRIEVAL={ccr_retrieval} (originals on disk)": ccr_retrieval
        in ("file", "auto"),
        f"{STORE_ENV} (session transcripts in Redis)": bool(os.environ.get(STORE_ENV, "").strip()),
        # Kept in process memory for the next turn: allowed in no_content only.
        "HEADROOM_BACKGROUND_COMPRESSION": level == "none"
        and os.environ.get("HEADROOM_BACKGROUND_COMPRESSION", "").strip().lower()
        in ("1", "true", "yes", "on"),
    }
    for setting, enabled in keepers.items():
        if enabled:
            raise ConfigurationError(
                f"{setting} keeps request content where HEADROOM_STATE={level} "
                "forbids it; unset one of them."
            )


def _apply_state_level(config: ProxyConfig, level: str) -> None:
    """Apply a ``HEADROOM_STATE`` stricter than ``full``.

    Both levels write nothing to disk (the JSONL request log included, however
    the config was built) and turn the semantic cache off (it holds whole
    responses and adds nothing to savings). ``none`` also stops every
    in-memory store that keeps content for a later turn; those stores consult
    ``paths.retains_content()`` directly.
    """
    _check_state_level(config, level)
    config.stateless = True
    config.cache_enabled = False
    config.log_file = None
    if level == "none":
        logger.info(
            "HEADROOM_STATE=none: no disk writes, semantic cache off, session prefix "
            "snapshots and compression caches request-scoped, router result and "
            "thinking caches off"
        )
    else:
        logger.info(
            "HEADROOM_STATE=no_content: no disk writes, semantic cache off; session "
            "and compression state kept in process memory only"
        )


def _apply_stateless_persistence(config: ProxyConfig) -> None:
    """When the proxy runs stateless, force global persisters to in-memory so no
    files are written to the workspace.

    Covers TOIN (the always-on serving writer): it keeps learning patterns
    in-memory but never reads or writes ``toin.json``. Also detaches the CCR
    retrieval store so it is rebuilt in-memory (see below). Every other
    workspace writer consults ``paths.persistence_allowed()`` at its write
    site, so it needs no special handling here. An empty ``storage_path``
    makes the backend ``None``, which no-ops load/save/auto-save. The savings
    subsystem is handled separately via ``PrometheusMetrics(stateless=...)``.

    Note: setting ``HEADROOM_TOIN_BACKEND=none`` is NOT sufficient on its own —
    ``ToolIntelligenceNetwork`` falls back to ``config.storage_path`` when no
    backend is passed, so we must clear the path explicitly here.

    Concurrency: ``stateless`` is a per-process flag (set once at ``headroom
    proxy`` launch), never a per-request/per-session value — every session a
    process serves shares it, and two proxies with different settings run as
    separate OS processes with independent TOIN singletons. In the rare case
    where two HeadroomProxy instances with different ``stateless`` settings live
    in ONE process (e.g. tests), this fails closed: the reset forces the
    process-global TOIN in-memory, so a stateless proxy never persists (the safe
    direction). A co-resident stateful proxy would then also stop persisting
    TOIN — acceptable, since not-writing can never leak data.
    """
    from headroom.cache.compression_store import refuse_shared_store_when_stateless
    from headroom.paths import process_is_stateless

    # HEADROOM_STATELESS alone (an embedder's create_app) counts too.
    refuse_shared_store_when_stateless(
        bool(getattr(config, "stateless", False)) or process_is_stateless()
    )
    if not getattr(config, "stateless", False):
        return
    from headroom.cache.compression_store import detach_compression_store
    from headroom.telemetry.toin import TOINConfig, get_toin, reset_toin

    # Reset first so this wins regardless of whether the singleton was already
    # created with a filesystem backend earlier in the process.
    reset_toin()
    get_toin(TOINConfig(storage_path=""))
    # Same for the CCR retrieval store: drop any singleton built before the
    # stateless flag was recorded so the next get_compression_store() goes
    # through _create_default_ccr_backend(), which refuses the SQLite file in
    # stateless mode. The store holds verbatim tool output — the one thing a
    # stateless deployment most needs kept off disk. Detach, not reset: reset
    # clears the old store, which deletes every row from an existing SQLite
    # file — a destructive write on the way into stateless mode.
    detach_compression_store()


# Hop-by-hop fields (RFC 9110 7.6.1) describe the client's connection to the
# proxy, not the proxy's connection to the provider. Handlers copy the inbound
# headers, so a client's `Connection: close` reached the provider and made
# every pooled upstream connection single-use: a fresh DNS lookup, TCP connect
# and TLS handshake per request. Framing (content-length, transfer-encoding)
# is httpx's own by the time the hook runs and is never touched.
_HOP_BY_HOP_REQUEST_HEADERS = frozenset(
    {"connection", "keep-alive", "proxy-connection", "te", "trailer", "upgrade"}
)
_FRAMING_REQUEST_HEADERS = frozenset({"host", "content-length", "transfer-encoding"})


async def _drop_hop_by_hop_request_headers(request: httpx.Request) -> None:
    named = {
        token.strip().lower()
        for token in request.headers.get_list("connection", split_commas=True)
        if token.strip()
    }
    for name in (_HOP_BY_HOP_REQUEST_HEADERS | named) - _FRAMING_REQUEST_HEADERS:
        if name in request.headers:
            del request.headers[name]


def _provider_httpx_client_options(
    config: ProxyConfig,
    verify: Any,
) -> tuple[bool, dict[str, Any]]:
    client_kwargs: dict[str, Any] = {
        "event_hooks": {"request": [_drop_hop_by_hop_request_headers]},
        "timeout": httpx.Timeout(
            connect=config.connect_timeout_seconds,
            read=config.request_timeout_seconds,
            # Not request_timeout_seconds: see ProxyConfig.write_timeout_seconds.
            write=config.write_timeout_seconds,
            pool=config.connect_timeout_seconds,
        ),
        "limits": httpx.Limits(
            max_connections=config.max_connections,
            max_keepalive_connections=config.max_keepalive_connections,
            keepalive_expiry=config.keepalive_expiry,
        ),
        "verify": verify,
    }
    if config.http_proxy:
        client_kwargs["proxy"] = config.http_proxy
    return config.http2 and not config.http_proxy, client_kwargs


#: Opt-in prefix for selecting a third-party ``headroom.compressor`` entry point
#: in ``--compressor`` / ``HEADROOM_COMPRESSORS``. Bare non-built-in names are
#: legacy descriptor-name selections: they are rejected with a migration warning
#: because a descriptor name is only known after loading and could otherwise
#: load a different plugin whose entry-point name collides.
EXTERNAL_COMPRESSOR_PREFIX = "entrypoint:"

# Recognized built-in compressor names → the `ContentRouterConfig` `enable_*`
# flag that gates each one. This is the whole built-in selection surface: a
# `--compressor` token for a name in this map is mapped onto these existing flags
# with ZERO new dispatch logic, so the router's if/elif built-in dispatch stays
# byte-identical. Third-party `headroom.compressor` entry points are opted into
# explicitly as `entrypoint:<entry-point-name>` (see
# `_external_compressor_selection`); they belong to the registry, not this seam.
BUILTIN_COMPRESSOR_FLAGS: dict[str, str] = {
    "smart_crusher": "enable_smart_crusher",
    "kompress": "enable_kompress",
    "code_aware": "enable_code_aware",
    "search": "enable_search_compressor",
    "log": "enable_log_compressor",
    "tabular": "enable_tabular_compressor",
    "config": "enable_config_compressor",
    "html": "enable_html_extractor",
    "image": "enable_image_optimizer",
}


def _apply_compressor_selection(
    router_config: ContentRouterConfig,
    compressors: set[str] | None,
) -> None:
    """Narrow the built-in compressor set on ``router_config`` in place.

    ``compressors is None`` (the default) is a no-op: every ``enable_*`` flag
    keeps its dataclass default, so behavior is byte-identical to today. When a
    selection is given, each recognized built-in in :data:`BUILTIN_COMPRESSOR_FLAGS`
    is enabled iff it (or the wildcard ``"*"``) was selected, and disabled
    otherwise. ``entrypoint:<name>`` tokens select third-party compressors and
    are ignored here (see :func:`_external_compressor_selection`); bare names
    outside the built-in map are legacy/typo'd and surfaced with a warning,
    because they are otherwise indistinguishable from "compress nothing"
    (#2384). This maps a selection onto the existing flags without adding any
    dispatch logic.
    """
    if compressors is None:
        return
    selected = normalize_names(compressors)
    if not selected:
        return
    select_all = "*" in selected
    builtin_names = set(BUILTIN_COMPRESSOR_FLAGS)
    prefixed = {name for name in selected if name.startswith(EXTERNAL_COMPRESSOR_PREFIX)}
    builtin_selected = selected & builtin_names
    unmatched = sorted(selected - builtin_names - {"*"} - prefixed)
    if unmatched:
        if select_all or builtin_selected:
            logger.warning(
                "compressor selection: %s match no built-in compressor; "
                "third-party compressors are selected as %s<entry-point-name>; "
                "built-ins: %s",
                ", ".join(unmatched),
                EXTERNAL_COMPRESSOR_PREFIX,
                ", ".join(sorted(BUILTIN_COMPRESSOR_FLAGS)),
            )
        else:
            logger.warning(
                "compressor selection %s matches no built-in compressor — every "
                "built-in compressor is now disabled. If this is a typo, valid "
                "names are: %s (or '*' for all). Third-party compressors are "
                "selected as %s<entry-point-name>.",
                ", ".join(unmatched),
                ", ".join(sorted(BUILTIN_COMPRESSOR_FLAGS)),
                EXTERNAL_COMPRESSOR_PREFIX,
            )
    for name, flag in BUILTIN_COMPRESSOR_FLAGS.items():
        setattr(router_config, flag, select_all or name in selected)


def _external_compressor_selection(compressors: set[str] | None) -> list[str] | None:
    """Return selected EXTERNAL compressor entry-point names, or ``None``.

    Third-party ``headroom.compressor`` entry points are opted in explicitly as
    ``entrypoint:<entry-point-name>``. Bare names that are not recognized
    built-ins are legacy descriptor-name selections: they are rejected with a
    migration warning listing the available entry points and never passed to
    discovery, because a descriptor name is only known after loading and could
    otherwise load an unrelated plugin whose entry-point name collides.
    ``entrypoint:*`` is rejected too: the bare ``"*"`` token is the wildcard on
    its own, while ``entrypoint:`` requires a concrete entry-point name. The
    returned names are raw entry-point names for
    ``ContentRouterConfig.active_external_compressors``.

    Returns ``None`` — the router's external-dispatch branch stays inert, so the
    request path is byte-identical to today — when no external entry point is
    selected. ``"*"`` is preserved so the router activates every discovered
    external compressor (mirroring the wildcard's "select everything" meaning on
    the built-in side).
    """
    if not compressors:
        return None
    selected = normalize_names(compressors)
    if not selected:
        return None
    external: set[str] = set()
    rejected: set[str] = set()
    prefixed_wildcard = False
    for token in selected:
        if token == "*":
            continue
        if token.startswith(EXTERNAL_COMPRESSOR_PREFIX):
            entry_name = token[len(EXTERNAL_COMPRESSOR_PREFIX) :].strip()
            if entry_name == "*":
                prefixed_wildcard = True
            elif entry_name:
                external.add(entry_name)
            else:
                rejected.add(token)
        elif token not in BUILTIN_COMPRESSOR_FLAGS:
            rejected.add(token)
    if prefixed_wildcard:
        logger.warning(
            "compressor selection %s is ignored: '*' is the wildcard selector on "
            "its own; %s<entry-point-name> requires a concrete entry-point name "
            "(use '*' to enable every compressor, or %s<entry-point-name> for one "
            "plugin).",
            f"{EXTERNAL_COMPRESSOR_PREFIX}*",
            EXTERNAL_COMPRESSOR_PREFIX,
            EXTERNAL_COMPRESSOR_PREFIX,
        )
    if rejected:
        from headroom.transforms.compressor_registry import CompressorRegistry

        available = CompressorRegistry.available_names()
        logger.warning(
            "compressor selection %s is not a built-in compressor name and is "
            "ignored (legacy bare descriptor names are not loaded); third-party "
            "compressors must be selected as %s<entry-point-name> "
            "(available entry points: %s).",
            ", ".join(sorted(rejected)),
            EXTERNAL_COMPRESSOR_PREFIX,
            ", ".join(available) or "<none>",
        )
    if "*" in selected:
        return ["*"]
    return sorted(external) or None


class HeadroomProxy(
    StreamingMixin,
    AnthropicHandlerMixin,
    OpenAIHandlerMixin,
    GeminiHandlerMixin,
    BatchHandlerMixin,
    BedrockHandlerMixin,
):
    """Production-ready Headroom optimization proxy."""

    ANTHROPIC_API_URL = DEFAULT_ANTHROPIC_API_URL
    OPENAI_API_URL = DEFAULT_OPENAI_API_URL
    GEMINI_API_URL = DEFAULT_GEMINI_API_URL
    CLOUDCODE_API_URL = DEFAULT_CLOUDCODE_API_URL
    VERTEX_API_URL = DEFAULT_VERTEX_API_URL

    def __init__(self, config: ProxyConfig):
        self.config = config
        self.config.mode = normalize_proxy_mode(self.config.mode)
        # Record process-wide stateless mode so module-level persisters
        # (output-savings recorder, etc.) can skip workspace writes.
        from headroom import paths as _hr_paths

        _state = _hr_paths.state_level()
        if _state != "full":
            _apply_state_level(config, _state)
        _hr_paths.set_process_stateless(config.stateless)
        # Stateless: keep TOIN learning in-memory; never touch toin.json.
        _apply_stateless_persistence(self.config)
        pipeline_extensions = list(config.pipeline_extensions or [])
        probe_recorder = probe_recorder_from_env()
        if probe_recorder is not None:
            pipeline_extensions.append(probe_recorder)
        self.pipeline_extensions = PipelineExtensionManager(
            hooks=config.hooks,
            extensions=pipeline_extensions,
            discover=config.discover_pipeline_extensions,
        )

        self.provider_runtime = build_proxy_provider_runtime(config)
        api_targets = self.provider_runtime.api_targets

        # Preserve the long-standing proxy compatibility surface while keeping
        # provider_runtime as the source of truth for resolved upstream targets.
        HeadroomProxy.ANTHROPIC_API_URL = api_targets.anthropic
        HeadroomProxy.OPENAI_API_URL = api_targets.openai
        HeadroomProxy.GEMINI_API_URL = api_targets.gemini
        HeadroomProxy.CLOUDCODE_API_URL = api_targets.cloudcode
        HeadroomProxy.VERTEX_API_URL = api_targets.vertex
        self.anthropic_provider = self.provider_runtime.pipeline_provider("anthropic")
        self.openai_provider = self.provider_runtime.pipeline_provider("openai")

        # `metrics` is hoisted ahead of transform construction so the
        # transforms can receive `self.metrics` as their compression
        # observer at __init__ time. The forcing function for catching
        # silent strategy regressions: per-strategy counters increment
        # only when wired up here, so the wiring is mandatory, not
        # something we patch in later. (See `RUST_DEV.md` audit notes.)
        self.cost_tracker = (
            CostTracker(
                budget_limit_usd=config.budget_limit_usd,
                budget_period=config.budget_period,
                estimated_basis_policy=config.budget_estimated_basis,
            )
            if config.cost_tracking_enabled
            else None
        )
        self.metrics = PrometheusMetrics(cost_tracker=self.cost_tracker, stateless=config.stateless)

        # Cost-aware model routing (issue #1706). Disabled unless configured, so
        # the default request path is unchanged.
        self.model_router = ModelRouter(config.model_router)

        # ContentRouter is the single proxy routing surface. Provider handlers
        # normalize their request shapes into messages or CompressionUnits, and
        # the router chooses SmartCrusher, log/search/diff/code, or Kompress.
        profile_kwargs = proxy_pipeline_kwargs(config)
        from headroom.ccr_files import FileRetrieval
        from headroom.ccr_http import GatewayRetrieval

        files = (
            FileRetrieval.from_env() if config.ccr_inject_marker and not config.lossless else None
        )
        self.gateway_retrieval = GatewayRetrieval.from_env()
        if self.gateway_retrieval is not None:
            if not config.ccr_inject_marker or config.lossless:
                raise ValueError("HTTP retrieval requires CCR markers")
            files = self.gateway_retrieval
        self.file_retrieval = files
        self.file_fallback = (
            FileRetrieval.fallback_from_env()
            if config.ccr_inject_marker and not config.lossless
            else None
        )
        if files is not None:
            config.ccr_inject_tool = False
            config.ccr_inject_system_instructions = False
            config.ccr_handle_responses = False
            # Maturation runs after file rendering and produces hash-only
            # references. Keep the original Read available on this path.
            config.read_maturation = False
        router_config = ContentRouterConfig(
            file_retrieval=files,
            enable_code_aware=config.code_aware_enabled,
            prefer_code_aware_for_code=_get_env_bool("HEADROOM_PREFER_CODE_AWARE_FOR_CODE", True),
            tool_profiles=config.tool_profiles,
            read_lifecycle=ReadLifecycleConfig(enabled=config.read_lifecycle),
            smart_crusher_max_items_after_crush=cast(
                int | None,
                profile_kwargs.get("max_items_after_crush"),
            ),
            smart_crusher_with_compaction=cast(
                bool,
                profile_kwargs.get("smart_crusher_with_compaction", True),
            ),
            ccr_inject_marker=config.ccr_inject_marker,
            force_kompress_all=config.force_kompress_all,
            lossless=config.lossless,
        )
        # Compressor selection (opt-in). None keeps every built-in enabled
        # (default, byte-identical to today); a selection maps the recognized
        # built-in names onto the `enable_*` flags just constructed above.
        # Runs BEFORE the disable_kompress override below so that flag stays
        # authoritative for turning Kompress off.
        _apply_compressor_selection(router_config, config.compressors)
        # The proxy is long-lived: keep compression results it has no memory
        # budget for in a SQLite file instead of compressing them again
        # (headroom.cache.result_store; off in stateless mode).
        router_config.result_cache_disk = True
        # External (non-built-in) `headroom.compressor` entry points are opted
        # into with `entrypoint:<entry-point-name>` and ignored by
        # `_apply_compressor_selection` (they have no enable_* flag). Thread
        # those entry-point names to the router here so it can route matching
        # blocks through them; None (no external selected) keeps the
        # external-dispatch branch inert.
        router_config.active_external_compressors = _external_compressor_selection(
            config.compressors
        )
        # No-CCR lossless mode: compress tool outputs with format-native
        # lossless compaction and marker-free SmartCrusher, and suppress every
        # retrieval marker + the retrieve-tool injection so no MCP round-trip is
        # needed. Mirrors the force_kompress_all wiring precedent.
        if config.lossless:
            router_config.lossless = True
            router_config.smart_crusher_lossless_only = True
            router_config.ccr_inject_marker = False
            if hasattr(config, "ccr_inject_tool"):
                config.ccr_inject_tool = False
        if config.disable_kompress:
            router_config.enable_kompress = False
            # Opt-in restore of the legacy behaviour: send fall-through content
            # to PASSTHROUGH instead of the default KOMPRESS fallback strategy.
            if config.disable_kompress_fallback:
                router_config.fallback_strategy = CompressionStrategy.PASSTHROUGH
        # `HEADROOM_LOSSLESS_ONLY=1` routes SmartCrusher through strict
        # marker-free mode: lossless tabular compaction still applies, but
        # any path that would emit a `<<ccr:…>>` marker (row-drop or
        # opaque-blob offload) leaves the content uncompacted instead — so
        # the session needs no CCR retrieval round-trips to stay recoverable.
        if "HEADROOM_LOSSLESS_ONLY" in os.environ:
            router_config.smart_crusher_lossless_only = _get_env_bool(
                "HEADROOM_LOSSLESS_ONLY", False
            )
        # A non-None exclude_tools replaces DEFAULT_EXCLUDE_TOOLS in
        # ContentRouter, so merge rather than assign.
        if config.exclude_tools:
            router_config.exclude_tools = set(DEFAULT_EXCLUDE_TOOLS) | config.exclude_tools
        # protect_tool_results: force-merge named tools into the exclude set
        # so their results are never lossy-compressed, regardless of mode.
        if config.protect_tool_results:
            base = (
                router_config.exclude_tools
                if router_config.exclude_tools is not None
                else set(DEFAULT_EXCLUDE_TOOLS)
            )
            router_config.exclude_tools = base | config.protect_tool_results
        # Token mode: allow compression of older excluded-tool results,
        # and emit search results grouped by file (path once per file
        # instead of repeated on every match line).
        if is_token_mode(config.mode):
            router_config.protect_recent_reads_fraction = 0.3
            router_config.search_group_by_file = True
        # Note: protect_tool_results runs AFTER token mode (ordering matters).
        # It resets protect_recent_reads_fraction from 0.3→0.0, restoring
        # full protection for ALL excluded-tool results regardless of age.
        # This means naming any tool with --protect-tool-results also
        # protects Read/Glob/Grep/Write/Edit results indefinitely.
        if config.protect_tool_results:
            router_config.protect_recent_reads_fraction = 0.0
        # `--compress-user-messages` flips the router's default skip rule.
        # Off by default for prefix-cache safety; enabled for workloads where
        # user-message content dominates input (OpenAI/Azure chat with pasted
        # code/RAG context — see issue #454).
        if profile_kwargs.get("compress_user_messages"):
            router_config.skip_user_messages = False
        # Kompress (lossy ML text compression) is resolved per provider. The
        # global `disable_kompress` above is the baseline for both; a per-
        # provider override (disable_kompress_{anthropic,openai}) wins when set.
        # Only `enable_kompress` differs between providers — routing, tool
        # exclusion, and read-protection are identical — so when both resolve
        # the same we reuse ONE ContentRouter instance and the Kompress model
        # still loads once (startup warmup dedupes transforms by id()).
        base_kompress_disabled = not router_config.enable_kompress
        anthropic_kompress_disabled = (
            base_kompress_disabled
            if config.disable_kompress_anthropic is None
            else config.disable_kompress_anthropic
        )
        openai_kompress_disabled = (
            base_kompress_disabled
            if config.disable_kompress_openai is None
            else config.disable_kompress_openai
        )

        def _router_config_for(kompress_disabled: bool) -> ContentRouterConfig:
            if kompress_disabled == base_kompress_disabled:
                return router_config
            return replace(router_config, enable_kompress=not kompress_disabled)

        cache_aligner = CacheAligner(CacheAlignerConfig(enabled=False))
        anthropic_router = ContentRouter(
            _router_config_for(anthropic_kompress_disabled), observer=self.metrics
        )
        openai_router = (
            anthropic_router
            if openai_kompress_disabled == anthropic_kompress_disabled
            else ContentRouter(_router_config_for(openai_kompress_disabled), observer=self.metrics)
        )
        self._code_aware_status = "lazy" if config.code_aware_enabled else "disabled"

        _intercept_prefix: list = []
        assert config.rollout is not None
        if config.rollout.is_enabled("tool_result_interceptors"):
            from headroom.proxy.interceptors import ToolResultInterceptorTransform

            _intercept_prefix = [ToolResultInterceptorTransform()]

        self.anthropic_pipeline = TransformPipeline(
            transforms=[*_intercept_prefix, cache_aligner, anthropic_router],
            provider=self.anthropic_provider,
        )
        self.openai_pipeline = TransformPipeline(
            transforms=[*_intercept_prefix, cache_aligner, openai_router],
            provider=self.openai_provider,
        )
        # Build the DEFAULT /v1/compress pipeline now, not on first request.
        # It is a ContentRouter derived from `openai_router` (marker-free), so
        # a lazy build would land inside the bounded compression executor on a
        # cold pod's very first gateway request — paying router construction
        # and, when the ML model runs in-process, model load against the 30 s
        # compression budget. Building it here also lets startup warmup see it
        # (`_eager_preload_transforms`). Never fatal: on failure the handler
        # falls back to the original lazy path.
        try:
            self._no_ccr_pipeline()
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(
                "Eager /v1/compress pipeline build failed (%s); deferring to first request",
                exc,
            )

        # Initialize components
        self.cache = (
            SemanticCache(
                max_entries=config.cache_max_entries,
                ttl_seconds=config.cache_ttl_seconds,
            )
            if config.cache_enabled
            else None
        )

        self.rate_limiter = (
            TokenBucketRateLimiter(
                requests_per_minute=config.rate_limit_requests_per_minute,
                tokens_per_minute=config.rate_limit_tokens_per_minute,
            )
            if config.rate_limit_enabled
            else None
        )

        # `cost_tracker` and `metrics` were hoisted to before transforms so
        # ContentRouter / SmartCrusher could take `self.metrics` as their
        # compression observer at __init__ time.

        # Prefix cache tracking: freeze already-cached messages to avoid
        # invalidating the provider's prefix cache with our transforms
        from headroom.cache.prefix_tracker import PrefixFreezeConfig, SessionTrackerStore

        self.session_tracker_store = SessionTrackerStore(
            default_config=PrefixFreezeConfig(
                enabled=config.prefix_freeze_enabled,
                session_ttl_seconds=config.prefix_freeze_session_ttl,
            )
        )
        # Session-aware /v1/compress state in Redis, so any replica serves any
        # turn (HEADROOM_COMPRESS_SESSION_STORE); None keeps it in memory.
        from headroom.cache.shared_sessions import open_shared_sessions

        self.shared_compress_sessions = open_shared_sessions()
        # Set by startup() when HEADROOM_PREFIX_STATE_FILE opts in.
        self._prefix_state_file: str | None = None
        self._undo_exit_signal_save: Callable[[], None] | None = None

        # Compression cache store for token mode (session-scoped). The dict
        # itself is mutated under `_compression_caches_lock`; the per-session
        # `CompressionCache` instances have their own internal lock guarding
        # `_cache`/`_stable_hashes`/`_first_seen` against concurrent
        # async-dispatched requests for the same session.
        # Ordered by last access: `_get_compression_cache` moves a session to
        # the end on every hit, so capacity eviction drops the idlest sessions
        # — whose provider prefix cache has lapsed anyway — never a busy
        # long-lived one. `_compression_cache_last_seen` drives the idle-TTL
        # sweep in `_maybe_cleanup_compression_caches`.
        self._compression_caches: OrderedDict[str, CompressionCache] = OrderedDict()
        self._compression_cache_last_seen: dict[str, float] = {}
        self._compression_caches_last_cleanup: float = time.time()
        self._compression_caches_lock = threading.RLock()

        # Gateway turn contract: its pending-turn registry (`gateway_turns`) is
        # attached by headroom.proxy.gateway_extension.install, which
        # create_app runs by default (HEADROOM_GATEWAY_CONTRACT=0 leaves it out).
        self.gateway_turns = None
        self._gateway_tasks: list[asyncio.Task[Any]] = []

        self.logger = (
            RequestLogger(
                # Stateless mode writes nothing to disk, whatever the launch path.
                log_file=None if config.stateless else config.log_file,
                log_full_messages=config.log_full_messages,
            )
            if config.log_requests
            else None
        )

        # Enterprise security plugin (loaded dynamically if available + licensed)
        self.security = None

        # HTTP client
        self.http_client: httpx.AsyncClient | None = None
        # HTTP/1.1-only client for ChatGPT passthrough (Cloudflare challenges
        # our HTTP/2 fingerprint on its sensitive account endpoints).
        self.http_client_h1: httpx.AsyncClient | None = None
        # Extensions append ``observer(url, headers, payload)`` to see each frame
        # sent upstream on a Responses WebSocket (see _notify_ws_upstream_observers).
        self.ws_upstream_observers: list[Callable[[str, dict[str, str], str], None]] = []
        # Extensions append httpx request hooks here at install time. They run on
        # every HTTP request sent upstream, after its final URL is chosen, and
        # clients the watchdog rebuilds keep them.
        self.upstream_request_hooks: list[Callable[[httpx.Request], Awaitable[None]]] = []
        # The clients' generation; the watchdog recycles them once per generation.
        self._upstream_generation: UpstreamClientGeneration | None = None
        self._upstream_retirer = UpstreamClientRetirer()
        self._upstream_http2 = False
        self._upstream_client_kwargs: dict[str, Any] = {}
        self._shutdown_event: asyncio.Event | None = None

        # Shared cold-start warmup registry (populated by startup()).
        # Holds typed slots with loaded / loading / null / error status for
        # each preloaded heavy asset. Exposed as ``proxy.warmup`` and
        # serialized by the /debug/warmup route (Unit 5).
        self.warmup: WarmupRegistry = WarmupRegistry()
        # Unit 3: live registry of Codex WS sessions. Populated by
        # ``handle_openai_responses_ws`` on accept; drained in its
        # outermost ``finally``. Consumed by ``/debug/ws-sessions``.
        self.ws_sessions: WebSocketSessionRegistry = WebSocketSessionRegistry()

        # Unit 4: bounded pre-upstream concurrency for the Anthropic HTTP
        # path. Caps how many ``handle_anthropic_messages`` calls may be
        # running deep-copy / first-stage compression / memory-context
        # lookup / upstream connect concurrently. ``/livez``, ``/readyz``,
        # ``/health``, ``/metrics``, ``/stats``, and the Codex WS path are
        # intentionally NOT gated by this semaphore.
        #
        # A value of ``0`` or negative disables the semaphore (unbounded
        # mode); this is useful for the Unit 6 counter-factual where we
        # deliberately reproduce the original starvation. The default is
        # ``max(2, min(8, os.cpu_count() or 4))``.
        _pre_upstream_cfg = config.anthropic_pre_upstream_concurrency
        if _pre_upstream_cfg is None:
            _pre_upstream_resolved = max(2, min(8, os.cpu_count() or 4))
        else:
            _pre_upstream_resolved = _pre_upstream_cfg
        self.anthropic_pre_upstream_concurrency: int = _pre_upstream_resolved
        self.anthropic_pre_upstream_acquire_timeout_seconds = float(
            config.anthropic_pre_upstream_acquire_timeout_seconds
        )
        self.anthropic_pre_upstream_memory_context_timeout_seconds = float(
            config.anthropic_pre_upstream_memory_context_timeout_seconds
        )
        if _pre_upstream_resolved > 0:
            self.anthropic_pre_upstream_sem: asyncio.Semaphore | None = asyncio.Semaphore(
                _pre_upstream_resolved
            )
        else:
            self.anthropic_pre_upstream_sem = None

        # Dedicated compression executor — see C3 in the audit followup.
        # Replaces ``asyncio.to_thread(...)`` for ``pipeline.apply()`` calls
        # so that:
        #   1. Compression work is bounded — CPU-bound Rust runs here, and
        #      bursts cannot starve other ``asyncio.to_thread`` callers
        #      sharing the loop's default executor (file IO, etc.).
        #   2. Tasks that exceed ``COMPRESSION_TIMEOUT_SECONDS`` and complete
        #      *after* the asyncio future was cancelled are counted in the
        #      ``compression_timed_out_workers_total`` counter — Python cannot
        #      preempt the worker, so this is the only signal that some pool
        #      slots sat on work past its deadline. Cumulative: it counts
        #      workers that finished late, not threads still stuck (#3653).
        _compression_max_cfg = config.compression_max_workers
        if _compression_max_cfg is None:
            _compression_max = max(1, os.cpu_count() or 1)
        else:
            _compression_max = max(1, _compression_max_cfg)
        self.compression_max_workers: int = _compression_max
        self._compression_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_compression_max,
            thread_name_prefix="headroom-compress",
        )
        # Phase 3 (#1171): off-path background compression. When enabled, a
        # cold-start-large request (frozen=0 + large live zone) forwards
        # uncompressed immediately and enqueues the compression here instead of
        # blocking the request thread under the 30s budget (which leaks a
        # non-preemptible worker -> executor saturation -> cascade). Default
        # off (opt-in), fail-open. Per-process, matching _compression_caches.
        self._background_compression_enabled: bool = os.environ.get(
            "HEADROOM_BACKGROUND_COMPRESSION", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        try:
            self._background_compression_min_tokens: int = int(
                os.environ.get("HEADROOM_BACKGROUND_COMPRESSION_MIN_TOKENS", "50000")
            )
        except ValueError:
            self._background_compression_min_tokens = 50000
        # Dedicated single thread: no-timeout background jobs never contend with
        # the request-path executor (Phase 3, #1171). Lazy -- no thread spawns
        # until the first off-path job is submitted.
        self._background_compression_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="headroom-bg-compress"
        )
        self._background_compressor = BackgroundCompressor(self._run_compression_background)
        # Gauge: currently-running compression tasks. Mutated under
        # ``_compression_metrics_lock`` from worker threads + the asyncio
        # event loop.
        self._compression_queued: int = 0
        self._compression_queued_max: int = 0
        self._compression_queue_timeouts: int = 0
        self._compression_queue_wait_seconds_total: float = 0.0
        self._compression_queue_wait_seconds_max: float = 0.0
        self._compression_in_flight: int = 0
        # High-water mark for in-flight count.
        self._compression_in_flight_max: int = 0
        self._compression_run_seconds_total: float = 0.0
        self._compression_run_seconds_max: float = 0.0
        # Counter: workers that finished AFTER their asyncio future hit the
        # timeout. Cumulative total, never decremented: a late-finishing
        # worker is counted once when it exits. It does NOT report live
        # stuck threads — a steady value means past timeouts, not a
        # growing leak (#3653).
        self._compression_timed_out_workers_total: int = 0
        # Timeout-debt quarantine. Python cannot preempt a worker after its
        # asyncio waiter times out, so accepting more compression while those
        # workers are still running can multiply slow calls into a saturated
        # executor. Once half the pool is held by post-timeout workers, new work
        # raises immediately until the debt drops below that again, and callers
        # follow their existing compression-failure policy. One straggler on a
        # mostly idle pool does not saturate it, so it does not refuse work;
        # pools of 1-3 workers still quarantine on the first timeout.
        # HEADROOM_COMPRESSION_QUARANTINE_THRESHOLD=1 restores that everywhere.
        self._compression_quarantine_threshold: int = _get_env_int(
            "HEADROOM_COMPRESSION_QUARANTINE_THRESHOLD",
            max(1, _compression_max // 2),
            min_value=1,
        )
        self._compression_timed_out_in_flight: int = 0
        self._compression_timed_out_in_flight_max: int = 0
        self._compression_quarantine_activations: int = 0
        self._compression_quarantine_skips: int = 0
        # Time cap on the timeout-debt quarantine. Python cannot preempt a
        # worker, so one that never returns (a hung/pathological compression)
        # would keep ``_compression_timed_out_in_flight > 0`` forever and pin the
        # quarantine open — zeroing out ALL further compression (#2360). The
        # deadline is (re)set on every fresh timeout; once it lapses with no new
        # timeouts the leaked worker is presumed abandoned and compression
        # resumes. The bounded executor still caps thread growth, and any new
        # timeout re-arms the quarantine.
        self._compression_quarantine_deadline: float = 0.0
        self._compression_quarantine_max_seconds: float = _get_env_float(
            "HEADROOM_COMPRESSION_QUARANTINE_MAX_SECONDS", 60.0
        )
        self._compression_quarantine_releases: int = 0
        self._compression_metrics_lock = threading.Lock()
        # Daemon thread that warms the Kompress model after startup when the
        # eager preload deferred the native load (GH #2730). None until started.
        self._kompress_warm_thread: threading.Thread | None = None
        self._kompress_warm_compressor: Any = None
        # In gateway mode /readyz waits for Kompress and extension primes.
        self.readiness = ReadinessGate(required=gateway_mode())

        # Backend for Anthropic API (direct, LiteLLM, or any-llm)
        # Supports: "anthropic" (direct), "bedrock", "vertex", "litellm-<provider>", or "anyllm"
        self.anthropic_backend: Backend | None = create_proxy_backend(
            backend=config.backend,
            anyllm_provider=config.anyllm_provider,
            bedrock_region=config.bedrock_region,
            bedrock_profile=config.bedrock_profile,
            logger=logger,
            openai_api_url=config.openai_api_url,
            anyllm_backend_cls=AnyLLMBackend,
            litellm_backend_cls=LiteLLMBackend,
        )

        # Request counter for IDs
        self._request_counter = 0
        self._request_counter_lock = asyncio.Lock()
        self._active_requests = 0
        self._activity_generation = 0

        # CCR Response Handler (handles CCR tool calls automatically)
        self.ccr_response_handler = (
            CCRResponseHandler(
                ResponseHandlerConfig(
                    enabled=True,
                    max_retrieval_rounds=config.ccr_max_retrieval_rounds,
                )
            )
            if config.ccr_handle_responses
            else None
        )

        # CCR Context Tracker (tracks compressed content across turns)
        self.ccr_context_tracker = (
            ContextTracker(
                ContextTrackerConfig(
                    enabled=True,
                    proactive_expansion=config.ccr_proactive_expansion,
                    max_proactive_expansions=config.ccr_max_proactive_expansions,
                    max_turn_distance=config.ccr_max_turn_distance,
                )
            )
            if config.ccr_context_tracking
            else None
        )

        # Turn counter for context tracking
        self._turn_counter = 0

        # Memory Handler (persistent user memory)
        self.memory_handler: MemoryHandler | None = None
        # Memory was requested but its store path is unusable, so it is off.
        self.memory_store_refused = False
        if config.memory_enabled and config.stateless:
            # Persistent memory writes a SQLite DB + markdown files to disk,
            # which stateless mode forbids. Memory is cross-session learning and
            # is contradictory with an ephemeral/read-only deployment, so we
            # disable it rather than persist. Run without --stateless to use it.
            logger.warning(
                "Memory is disabled in stateless mode (it persists to disk). "
                "Run without --stateless to enable persistent memory."
            )
        elif config.memory_enabled:
            from headroom.memory.storage_router import MemoryStorageMode, ProjectKeyStrategy

            try:
                _storage_mode = MemoryStorageMode(config.memory_storage_mode)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid memory_storage_mode={config.memory_storage_mode!r}; "
                    f"expected one of {[m.value for m in MemoryStorageMode]}"
                ) from exc

            # Resolve memory DB path: empty → project-scoped default. In the
            # routed modes an explicit storage root owns the layout, so its
            # directory hosts the implicit bootstrap DB too: creating .headroom
            # in the launch directory fails a routed proxy started from a
            # read-only checkout even though its memory root is writable. Global
            # mode uses this file AS the shared store, so it keeps the
            # launch-local path — relocating it would silently point an existing
            # global deployment at a new, empty DB. Explicit paths are never
            # rewritten.
            _mem_db_path = config.memory_db_path
            if not _mem_db_path:
                _mem_storage_root = memory_storage_root_from_config(config)
                _routed = _storage_mode is not MemoryStorageMode.GLOBAL
                _mem_dir = (
                    Path(_mem_storage_root)
                    if _mem_storage_root and _routed
                    else Path.cwd() / ".headroom"
                )
                _mem_db_path = str(_mem_dir / "memory.db")

            # The local backend's SQLite store may sit in the project, so a
            # symlinked or unusable one is refused with a warning (memory
            # disabled for this launch, never opened unguarded) and the proxy
            # still serves model traffic. Remote Qdrant
            # stores are never gated on a local filesystem path.
            if config.memory_backend == "local":
                from headroom.memory.storage_paths import guard_memory_db_path

                try:
                    _mem_db_path = str(
                        guard_memory_db_path(_mem_db_path, create_parent=True, cwd=Path.cwd())
                    )
                except OSError as exc:
                    logger.warning(
                        "Memory: refusing local memory store %s (%s); continuing "
                        "without memory for this launch",
                        _mem_db_path,
                        exc,
                    )
                    self.memory_store_refused = True
            if not self.memory_store_refused:
                logger.info(f"Memory: Project-scoped DB at {_mem_db_path}")

                # PR-B6: translate the string-typed ``ProxyConfig.memory_mode``
                # into the typed ``MemoryMode`` enum. Unknown values raise
                # loudly per the no-silent-fallback policy.
                from headroom.proxy.memory_handler import MemoryMode

                try:
                    _memory_mode = MemoryMode(config.memory_mode)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid memory_mode={config.memory_mode!r}; "
                        f"expected one of {[m.value for m in MemoryMode]}"
                    ) from exc

                memory_config = MemoryConfig(
                    enabled=True,
                    backend=config.memory_backend,
                    db_path=_mem_db_path,
                    storage_root=memory_storage_root_from_config(config),
                    inject_tools=config.memory_inject_tools,
                    use_native_tool=config.memory_use_native_tool,
                    inject_context=config.memory_inject_context,
                    top_k=config.memory_top_k,
                    min_similarity=config.memory_min_similarity,
                    mode=_memory_mode,
                    storage_mode=_storage_mode,
                    project_root_override=config.memory_project_root_override,
                    project_key_strategy=ProjectKeyStrategy(
                        mode=config.memory_project_key_strategy
                    ),
                    qdrant_url=config.memory_qdrant_url,
                    qdrant_host=config.memory_qdrant_host,
                    qdrant_port=config.memory_qdrant_port,
                    qdrant_api_key=config.memory_qdrant_api_key,
                    neo4j_uri=config.memory_neo4j_uri,
                    neo4j_user=config.memory_neo4j_user,
                    neo4j_password=config.memory_neo4j_password,
                    bridge_enabled=config.memory_bridge_enabled,
                    bridge_md_paths=config.memory_bridge_md_paths,
                    bridge_md_format=config.memory_bridge_md_format,
                    bridge_auto_import=config.memory_bridge_auto_import,
                    bridge_export_path=config.memory_bridge_export_path,
                )
                self.memory_handler = MemoryHandler(
                    memory_config,
                    agent_type=config.traffic_learning_agent_type,
                )

                # Migration UX (GH #462). When the user is on the new
                # project-scoped default but a legacy single-file DB exists
                # with prior memories, surface that clearly so it doesn't
                # look like an upgrade ate their data.
                if _storage_mode is MemoryStorageMode.PROJECT:
                    _legacy_path = Path(_mem_db_path)
                    if _legacy_path.exists() and _legacy_path.stat().st_size > 0:
                        logger.info(
                            "event=memory_storage_legacy_detected path=%s mode=project "
                            "hint=pass_--memory-storage=global_to_reach_pre-fix_memories",
                            _legacy_path,
                        )

                # The Memory Bridge binds to the single legacy backend at
                # init time; it doesn't (yet) follow per-project routing.
                # Warn so users running bridge + project mode aren't
                # surprised that only the legacy DB syncs with markdown.
                if config.memory_bridge_enabled and _storage_mode is MemoryStorageMode.PROJECT:
                    logger.warning(
                        "event=memory_bridge_global_only mode=project "
                        "hint=bridge_syncs_only_the_legacy_DB_today_per-project_bridge_follow-up_planned"
                    )

        # Usage Reporter (licence validation + phone-home for managed deployments).
        # Explicit opt-in only: a licence being present must not start outbound
        # reporting on its own (HEADROOM_USAGE_REPORTING=1 is required).
        # Suppressed entirely in offline mode — the air-gap switch must stop all
        # egress, including licence phone-home, even when opted in.
        self.usage_reporter: UsageReporter | None = None
        if config.license_key and config.usage_reporting and not (config.offline or is_offline()):
            from headroom.telemetry.reporter import UsageReporter

            self.usage_reporter = UsageReporter(
                license_key=config.license_key,
                cloud_url=config.license_cloud_url,
                report_interval=config.license_report_interval,
            )

        # Traffic Learner (live pattern extraction from proxy traffic)
        # Only activates with --learn flag; requires --memory for backend
        self.traffic_learner: TrafficLearner | None = None
        self.traffic_learning_agent_type: str = config.traffic_learning_agent_type
        if config.traffic_learning_enabled:
            from headroom.memory.traffic_learner import TrafficLearner

            self.traffic_learner = TrafficLearner(
                user_id=os.environ.get("HEADROOM_USER_ID", os.environ.get("USER", "default")),
                agent_type=config.traffic_learning_agent_type,
                min_evidence=config.traffic_learning_min_evidence,
            )

        # Code graph file watcher (live reindex on file changes)
        self.code_graph_watcher: CodeGraphWatcher | None = None  # type: ignore[annotation-unchecked]
        if config.code_graph_watcher:
            from headroom.graph.watcher import CodeGraphWatcher

            self.code_graph_watcher = CodeGraphWatcher(project_dir=Path.cwd())
            if self.code_graph_watcher.start():
                logger.info("Code graph: file watcher started")
            else:
                self.code_graph_watcher = None

        self.pipeline_extensions.emit(
            PipelineStage.SETUP,
            operation="proxy.setup",
            metadata={
                "mode": self.config.mode,
                "optimize": self.config.optimize,
                "backend": self.config.backend,
                "memory_enabled": self.config.memory_enabled,
            },
        )

    async def _run_compression_in_executor(
        self,
        fn,  # noqa: ANN001 — caller-supplied no-arg sync callable
        *,
        timeout: float,
    ):
        """Run a synchronous compression callable on the bounded executor
        with cancel-aware metrics.

        Replaces ``asyncio.wait_for(asyncio.to_thread(fn), timeout=...)``.

        Why a dedicated executor: the proxy's compression path is CPU-bound
        Rust work that releases the GIL via ``py.allow_threads``. Sharing
        the loop's default executor (used by ``asyncio.to_thread``) means
        a burst of slow compressions can starve unrelated ``to_thread``
        callers (file IO, etc.). The compression executor is sized
        independently via ``config.compression_max_workers``.

        Why "cancel-aware metrics": when ``asyncio.wait_for`` times out, it
        cancels the *asyncio future*. The underlying
        ``concurrent.futures.Future`` from ``run_in_executor`` cannot
        actually cancel a thread that has started — Python has no way to
        preempt running CPython bytecode or in-flight Rust calls. The
        worker keeps running to completion, ignored. We detect this by
        marking the call timed out on the asyncio side and incrementing
        ``_compression_timed_out_workers_total`` from the worker's ``finally``
        block after it eventually finishes. While such workers hold half the
        pool (``_compression_quarantine_threshold``), new calls raise
        :class:`CompressionQuarantinedError` immediately so callers apply the
        existing compression-failure policy instead of filling the rest of the
        pool with the same timeout debt. Jobs that are
        successfully cancelled before a worker starts are removed from the
        queued gauge and do not activate the quarantine. If cancellation races
        with worker startup, the now-running job is tracked as timeout debt and
        does activate it.

        Args:
            fn: A no-arg sync callable that runs the compression. Must not
                raise asyncio Cancellation; if it does, the wrapper still
                decrements the in-flight gauge but the timed-out-worker
                counter may double-count.
            timeout: Wall-clock timeout for the asyncio side. The
            executor worker keeps running past this (Python limitation
            — see above), but at least the awaiter unblocks.

        Returns:
            Whatever ``fn()`` returns.

        Raises:
            ``asyncio.TimeoutError`` if the callable doesn't return within
            ``timeout``. Any exception raised by ``fn`` propagates
            unchanged. :class:`CompressionQuarantinedError` (an
            ``asyncio.TimeoutError`` subclass) if prior timed-out workers still
            hold half the pool.
        """
        now = time.monotonic()
        with self._compression_metrics_lock:
            timed_out_in_flight = self._compression_timed_out_in_flight
            saturating = timed_out_in_flight >= self._compression_quarantine_threshold
            quarantined = saturating and now < self._compression_quarantine_deadline
            # Debt outlived the cap: presume the worker leaked/hung and stop
            # blocking on it. Count the release once per lapse (while debt stands
            # and the deadline has passed) so operators can see it happened.
            released = (
                saturating and not quarantined and self._compression_quarantine_deadline > 0.0
            )
            if quarantined:
                self._compression_quarantine_skips += 1
            if released:
                self._compression_quarantine_releases += 1
                # Clear the deadline so the release is recorded once, not on
                # every subsequent request until the worker (maybe never) exits.
                self._compression_quarantine_deadline = 0.0

        if released:
            self.metrics.record_compression_quarantine("released")
            logger.warning(
                "Compression quarantine released after %.0fs cap; %d timed-out "
                "worker(s) presumed leaked. Compression resumes.",
                self._compression_quarantine_max_seconds,
                timed_out_in_flight,
            )

        if quarantined:
            self.metrics.record_compression_quarantine("skipped")
            raise CompressionQuarantinedError(
                f"compression quarantined: {timed_out_in_flight} timed-out worker(s) still running"
            )

        loop = asyncio.get_running_loop()
        queued_at = time.monotonic()
        request_context = contextvars.copy_context()
        state = {
            "queued": True,
            "started": False,
            "finished": False,
            "timed_out": False,
            "timeout_debt_recorded": False,
        }
        with self._compression_metrics_lock:
            self._compression_queued += 1
            if self._compression_queued > self._compression_queued_max:
                self._compression_queued_max = self._compression_queued

        def _record_timeout_debt_locked() -> bool:
            """Record a still-running post-timeout worker; lock must be held.

            Returns ``True`` only when this worker transitions the executor
            from clear (or released by the time cap) to quarantined.
            """
            if (
                not state["timed_out"]
                or not state["started"]
                or state["finished"]
                or state["timeout_debt_recorded"]
            ):
                return False
            now = time.monotonic()
            threshold = self._compression_quarantine_threshold
            was_quarantined = (
                self._compression_timed_out_in_flight >= threshold
                and now < self._compression_quarantine_deadline
            )
            self._compression_timed_out_in_flight += 1
            self._compression_timed_out_in_flight_max = max(
                self._compression_timed_out_in_flight_max,
                self._compression_timed_out_in_flight,
            )
            # (Re)arm the quarantine time cap on every fresh timeout, so ongoing
            # slowness keeps quarantining while a single leaked worker cannot
            # hold it past the cap (#2360).
            self._compression_quarantine_deadline = now + self._compression_quarantine_max_seconds
            state["timeout_debt_recorded"] = True
            activated = not was_quarantined and self._compression_timed_out_in_flight >= threshold
            if activated:
                self._compression_quarantine_activations += 1
            return activated

        def _announce_quarantine() -> None:
            self.metrics.record_compression_quarantine("activated")
            logger.warning(
                "Compression worker exceeded its request deadline and is still running; "
                "new compression is quarantined until fewer than %d timed-out workers remain",
                self._compression_quarantine_threshold,
            )

        def _wrapped():  # noqa: ANN202
            started_at = time.monotonic()
            queue_wait = started_at - queued_at
            with self._compression_metrics_lock:
                state["started"] = True
                if state["queued"]:
                    self._compression_queued -= 1
                    state["queued"] = False
                self._compression_queue_wait_seconds_total += queue_wait
                if queue_wait > self._compression_queue_wait_seconds_max:
                    self._compression_queue_wait_seconds_max = queue_wait
                self._compression_in_flight += 1
                if self._compression_in_flight > self._compression_in_flight_max:
                    self._compression_in_flight_max = self._compression_in_flight
                quarantine_activated = _record_timeout_debt_locked()
            if quarantine_activated:
                _announce_quarantine()
            try:
                return request_context.run(fn)
            finally:
                elapsed = time.monotonic() - started_at
                with self._compression_metrics_lock:
                    state["finished"] = True
                    self._compression_in_flight -= 1
                    self._compression_run_seconds_total += elapsed
                    if elapsed > self._compression_run_seconds_max:
                        self._compression_run_seconds_max = elapsed
                    if state["timed_out"]:
                        self._compression_timed_out_workers_total += 1
                    if state["timeout_debt_recorded"]:
                        self._compression_timed_out_in_flight -= 1
                        state["timeout_debt_recorded"] = False
                        remaining = self._compression_timed_out_in_flight
                        quarantine_cleared = remaining == self._compression_quarantine_threshold - 1
                    else:
                        quarantine_cleared = False
                if quarantine_cleared:
                    logger.info(
                        "Compression quarantine cleared; %d timed-out worker(s) still running",
                        remaining,
                    )

        # run_in_executor doesn't copy contextvars into the worker thread
        # (unlike asyncio.to_thread) -- without this, get_registered_cwd()
        # etc. would silently see the ContextVar default, not what the
        # request middleware bound.
        ctx = contextvars.copy_context()
        future = loop.run_in_executor(self._compression_executor, ctx.run, _wrapped)
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            with self._compression_metrics_lock:
                state["timed_out"] = True
                if state["queued"]:
                    self._compression_queued -= 1
                    state["queued"] = False
                    self._compression_queue_timeouts += 1
                quarantine_activated = _record_timeout_debt_locked()
            if quarantine_activated:
                _announce_quarantine()
            raise

    async def _run_compression_background(self, fn):  # noqa: ANN001, ANN201
        """Run a compression callable on the shared executor with NO request-
        coupled deadline (Phase 3 off-path, #1171).

        Unlike ``_run_compression_in_executor`` there is no ``asyncio.wait_for``
        and no leaked-thread accounting: no caller is waiting, so a slow run
        backs up the background queue rather than starving the request executor.
        Runs on the dedicated single-thread background executor.
        """
        loop = asyncio.get_running_loop()
        # Same context-propagation fix as _run_compression_in_executor above.
        ctx = contextvars.copy_context()
        return await loop.run_in_executor(self._background_compression_executor, ctx.run, fn)

    # How often the lazy TTL sweep in `_get_compression_cache` may run.
    _COMPRESSION_CACHE_CLEANUP_INTERVAL_SECONDS = 60.0

    def _maybe_cleanup_compression_caches(self, now: float) -> None:
        """Evict per-session compression caches idle past their TTL.

        Caller must hold `_compression_caches_lock`. Piggybacked on
        `_get_compression_cache` (the same lazy-sweep pattern as
        `PrefixCacheTrackerRegistry._maybe_cleanup`) so no background task is
        needed: any traffic at all keeps memory tracking the active-session
        window, and a fully idle process has no memory pressure worth a timer.

        A session idle longer than `COMPRESSION_CACHE_TTL_SECONDS` has
        outlived the provider prompt cache its entries protect — the default
        exceeds Anthropic's 1h extended breakpoint, the longest provider TTL
        served — so evicting it cannot bust anything: the provider already
        forgot the prefix. If the session does return, the cost is one
        cache-write turn (fail-open), which it was going to pay regardless.
        The TTL must never be set below the prefix tracker's session TTL:
        after the tracker expires, this cache's byte-identical swap is the
        only remaining protection for a still-live provider prefix.
        """
        if now - self._compression_caches_last_cleanup < (
            self._COMPRESSION_CACHE_CLEANUP_INTERVAL_SECONDS
        ):
            return
        self._compression_caches_last_cleanup = now
        # Skip sessions with a turn in flight (session_turn_lock held): popping
        # one would hand its retry a FRESH cache with a NEW lock — straggler
        # and retry then run unserialized against the same tracker, and the
        # retry's empty cache recompresses previously-returned content into
        # different bytes. An in-flight session is by definition not idle; it
        # will be swept on a later pass once genuinely quiet.
        expired = [
            sid
            for sid, seen in self._compression_cache_last_seen.items()
            if now - seen > COMPRESSION_CACHE_TTL_SECONDS
            and (cache := self._compression_caches.get(sid)) is not None
            and not cache.session_turn_lock.locked()
        ]
        for sid in expired:
            self._compression_caches.pop(sid, None)
            self._compression_cache_last_seen.pop(sid, None)
        if expired:
            logger.info(
                "Evicted %d compression caches idle > %.0fs (%d sessions remain)",
                len(expired),
                COMPRESSION_CACHE_TTL_SECONDS,
                len(self._compression_caches),
            )

    def _peek_compression_cache(self, session_id: str) -> CompressionCache | None:
        """Return the session's cache if one exists — no create, no LRU bump.

        For lookup paths that must not leave a footprint or distort access
        recency (e.g. /v1/usage taking the session turn lock): an unknown
        session answers None instead of allocating an empty cache.
        """
        with self._compression_caches_lock:
            return self._compression_caches.get(session_id)

    def _get_compression_cache(self, session_id: str) -> CompressionCache:
        """Get or create a CompressionCache for a session.

        Thread-safe under `_compression_caches_lock`: a concurrent pair of
        `_get_compression_cache(session_id)` calls (e.g. two async requests
        for the same conversation) must return the **same** instance,
        otherwise the per-session cache state splits and the two halves
        diverge across requests.

        Every access refreshes both the LRU position and the idle-TTL clock,
        so eviction — capacity or TTL — only ever hits sessions that have
        gone quiet. Losing one costs at most a single cache-write turn
        upstream; it never fails a request.
        """
        from headroom.cache.compression_cache import CompressionCache
        from headroom.paths import retains_content

        if not retains_content():
            # HEADROOM_STATE=none: the cache lives only as long as the request.
            return CompressionCache(
                max_entries=COMPRESSION_CACHE_MAX_ENTRIES,
                files=getattr(self, "file_retrieval", None),
            )
        with self._compression_caches_lock:
            now = time.time()
            self._maybe_cleanup_compression_caches(now)
            cache = self._compression_caches.get(session_id)
            if cache is None:
                # Evict the least-recently-used quarter at capacity. The
                # OrderedDict is maintained in access order, so the front is
                # always the idlest session — never a busy long-lived one.
                # Sessions with a turn in flight (session_turn_lock held) are
                # skipped: popping one splits its lock across two cache
                # instances and desyncs the straggler from its retry (see the
                # TTL sweep's comment). If every candidate is mid-turn, no
                # eviction happens this round — briefly exceeding the cap is
                # cheaper than a guaranteed prefix bust.
                if len(self._compression_caches) >= MAX_COMPRESSION_CACHE_SESSIONS:
                    evict_count = min(
                        max(1, MAX_COMPRESSION_CACHE_SESSIONS // 4),
                        len(self._compression_caches),
                    )
                    evictable = [
                        sid
                        for sid, c in self._compression_caches.items()
                        if not c.session_turn_lock.locked()
                    ][:evict_count]
                    for sid in evictable:
                        del self._compression_caches[sid]
                        self._compression_cache_last_seen.pop(sid, None)
                    if evictable:
                        logger.info(
                            "Evicted %d least-recently-used compression caches "
                            "(exceeded %d max sessions)",
                            len(evictable),
                            MAX_COMPRESSION_CACHE_SESSIONS,
                        )

                cache = CompressionCache(
                    max_entries=COMPRESSION_CACHE_MAX_ENTRIES,
                    files=getattr(self, "file_retrieval", None),
                )
                self._compression_caches[session_id] = cache
            else:
                self._compression_caches.move_to_end(session_id)
            self._compression_cache_last_seen[session_id] = now
            return cache

    def _eager_preload_transforms(self) -> tuple[dict[str, str], list[dict[str, str]]]:
        """Eagerly load every compressor/parser/detector once (dedup by ``id()``).

        Pure load: returns the merged ``eager_status`` plus the per-transform
        status dicts for the caller to merge into ``self.warmup`` on the main
        thread (``WarmupRegistry`` is not written off-thread). This runs via
        ``asyncio.to_thread`` so a slow or hung native model load cannot keep
        startup from binding the port (#790).
        """
        eager_status: dict[str, str] = {}
        transform_statuses: list[dict[str, str]] = []
        seen_transform_ids: set[int] = set()
        # The derived /v1/compress pipelines (built eagerly in __init__) own
        # their own ContentRouter instances, so dedup-by-id() does not cover
        # them via the two request pipelines — warm them explicitly or the
        # first gateway request still pays the compressor load.
        derived_pipelines = list(getattr(self, "_compress_pipeline_cache", {}).values())
        for pipeline in (self.anthropic_pipeline, self.openai_pipeline, *derived_pipelines):
            for transform in pipeline.transforms:
                if id(transform) in seen_transform_ids:
                    continue
                seen_transform_ids.add(id(transform))
                if not hasattr(transform, "eager_load_compressors"):
                    continue
                try:
                    transform_status = transform.eager_load_compressors()
                except Exception as exc:
                    logger.warning(
                        "Eager preload failed for %s: %s",
                        type(transform).__name__,
                        exc,
                    )
                    continue
                if not isinstance(transform_status, dict):
                    continue
                # Merge: later writers win only if the key wasn't set. Preload a
                # transform ONCE — if another pipeline also has
                # ``eager_load_compressors`` it contributes only new keys.
                for key, value in transform_status.items():
                    eager_status.setdefault(key, value)
                transform_statuses.append(transform_status)

        # LiteLLM's pricing tables. MEASURED 2.9-3.8s to import, and it was
        # being imported lazily ON THE EVENT LOOP during the first request:
        # emit_request_outcome -> record_request -> _estimate_compression_savings_usd
        # calls it before its own `tokens_saved <= 0` early return, so even a
        # request that saved nothing pays for it. Nothing about that is visible
        # as a failure; it just makes one unlucky user wait ~3s.
        #
        # This function already runs under asyncio.to_thread, so importing here
        # cannot delay the port bind.
        try:
            from .savings_tracker import _get_litellm_module

            eager_status.setdefault(
                "litellm", "ready" if _get_litellm_module() is not None else "not installed"
            )
        except Exception as exc:  # pricing is optional; never block startup on it
            logger.debug("LiteLLM pre-load skipped: %s", exc)
            eager_status.setdefault("litellm", "skipped")

        return eager_status, transform_statuses

    def _start_kompress_background_warmup(self) -> bool:
        """Load the Kompress model on a daemon thread once startup has returned.

        Startup must not build the model (native init before the port binds
        segfaults on RHEL/CentOS 7-family hosts, #1908), so it used to load
        inside the first request that needed it: a benchmark turn through a
        gateway stalled 21 s while transformers, torch and the ONNX session
        came up. Loading on a background thread after a short delay moves that
        cost off the request path. Skipped on glibc older than 2.28 (the
        affected host family) and when ``HEADROOM_KOMPRESS_WARMUP`` is ``0``;
        ``1`` forces it. Returns ``True`` when a warm-up thread was started.

        The thread also promotes ``warmup.kompress``. The eager preload
        deliberately skips ``preload()`` so a native load can never block the
        port bind (GH #790), which left the slot at ``status="null"``, and
        ``_reconcile_kompress_health`` only promotes it once a compressor
        reports ``is_ready()`` — so an idle proxy reported
        ``kompress: unhealthy, backend: null`` forever (GH #2730).
        """
        raw = os.environ.get("HEADROOM_KOMPRESS_WARMUP", "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        if not raw and os.environ.get("PYTEST_CURRENT_TEST"):
            # Test apps boot by the hundred; none of them should load a model.
            return False
        if raw not in ("1", "true", "yes", "on"):
            import platform

            try:
                libc, version = platform.libc_ver()
            except OSError:
                # libc_ver() reads sys.executable; Microsoft Store Python's
                # python.exe is an app-execution alias that can't be opened.
                libc, version = "", ""
            if libc == "glibc":
                try:
                    major, minor = (int(part) for part in version.split(".")[:2])
                except ValueError:
                    major, minor = 0, 0
                if (major, minor) < (2, 28):
                    return False
        compressor = None
        for pipeline in (self.anthropic_pipeline, self.openai_pipeline):
            for transform in getattr(pipeline, "transforms", []):
                getter = getattr(transform, "_get_kompress", None)
                if getter is None:
                    continue
                try:
                    compressor = getter()
                except Exception:
                    compressor = None
                if compressor is not None and hasattr(compressor, "preload"):
                    break
                compressor = None
            if compressor is not None:
                break
        if compressor is None:
            return False

        try:
            delay = float(os.environ.get("HEADROOM_KOMPRESS_WARMUP_DELAY_SECONDS", "2") or 2)
        except ValueError:
            delay = 2.0

        slot = self.warmup.kompress

        def _warm() -> None:
            time.sleep(max(0.0, delay))
            started = time.monotonic()
            try:
                from headroom.transforms.kompress_compressor import (
                    KompressModelBusy,
                    KompressModelNotCached,
                    wait_for_inflight_imports,
                )

                not_cached: tuple[type[BaseException], ...] = (KompressModelNotCached,)
            except Exception:  # ML extras absent; every failure is just "failed"
                not_cached = ()
            backend: str | None = None
            for attempt in range(2):
                try:
                    backend = compressor.preload(allow_download=True)
                    break
                except not_cached as exc:
                    # KompressModelBusy subclasses NotCached, but for the warm-up
                    # it means "someone is mid-load" -- usually the first-touch
                    # transformers import, which the loader's budget cut short.
                    # Giving up here would leave the model unloaded until a
                    # request pays for the load; wait the import out and retry
                    # once, so an idle proxy still ends up ready.
                    if attempt == 0 and not_cached and isinstance(exc, KompressModelBusy):
                        wait_for_inflight_imports(timeout=_WARM_BUSY_WAIT_SECONDS)
                        continue
                    slot.info["detail"] = KOMPRESS_DETAIL_NOT_CACHED
                    logger.debug("Kompress background warm-up: model not cached")
                    return
                except Exception:
                    # The detail lands on the auth-exempt /health payload, so it
                    # stays a bounded token; loader failures embed paths, model
                    # ids and URLs. The real cause goes to the log only.
                    slot.info["detail"] = KOMPRESS_DETAIL_WARM_FAILED
                    logger.warning("Kompress background warm-up failed", exc_info=True)
                    return
            if not backend:
                return
            slot.info.pop("detail", None)
            slot.mark_loaded(handle=compressor, backend=backend, source_status="background")
            logger.info(
                "Kompress: warmed in the background in %.0f ms (backend %s)",
                (time.monotonic() - started) * 1000,
                backend,
            )

        from headroom.transforms.kompress_compressor import start_kompress_warmup_thread

        # Registered as the model's loader, so a request during the warm-up
        # doesn't start a second load thread.
        self._kompress_warm_compressor = compressor
        self._kompress_warm_thread = start_kompress_warmup_thread(compressor.config.model_id, _warm)
        return True

    def _start_readiness_gate(self) -> None:
        """Start the readiness sequence: wait out the Kompress background
        warm-up when one runs (then a tiny self-test compress), then the
        extension primes. See :mod:`headroom.proxy.readiness`."""
        thread = self._kompress_warm_thread
        compressor = self._kompress_warm_compressor
        if thread is None or compressor is None:
            self.readiness.start()
            return
        slot = self.warmup.kompress

        def wait_kompress() -> bool:
            # The gate bounds this wait (KOMPRESS_WAIT_SECONDS).
            thread.join()
            return slot.status == "loaded"

        def self_test() -> bool:
            # Kompress passes short or failing input through unchanged, so only
            # dropped words prove inference ran. A CCR-free copy keeps the
            # probe out of the store; it shares the loaded model.
            if getattr(compressor, "_degraded_reason", None) is not None:
                return False
            probe = type(compressor)(replace(compressor.config, enable_ccr=False))
            result = probe.compress(
                _KOMPRESS_SELF_TEST_TEXT, allow_download=False, record_toin=False
            )
            return bool(result.compressed_tokens < result.original_tokens)

        self.readiness.start(wait_kompress=wait_kompress, self_test=self_test)

    async def startup(self):
        """Initialize async resources."""
        self._get_shutdown_event().clear()
        # Opt-in: resume the prefix trackers the previous process saved on its
        # graceful shutdown, so warm conversations replay their cached prefix.
        from headroom.cache.prefix_tracker import PREFIX_STATE_FILE_ENV, prefix_state_file

        self._prefix_state_file = prefix_state_file()
        if self._prefix_state_file and _MULTI_WORKER_CONFIG_ENV in os.environ:
            # Each worker holds its own trackers; one file cannot hold them all.
            logger.warning("%s ignored: not supported with multiple workers", PREFIX_STATE_FILE_ENV)
            self._prefix_state_file = None
        if self._prefix_state_file:
            self.session_tracker_store.load_state(self._prefix_state_file)
            self._undo_exit_signal_save = _save_prefix_state_on_exit_signal(
                self.session_tracker_store, self._prefix_state_file
            )
        from headroom.proxy.gateway_turn import start_gateway_tasks

        self._gateway_tasks = start_gateway_tasks(self)
        from headroom.cache.prefix_replay import warn_prefix_unstable
        from headroom.proxy.turn_hooks import registered_turn_hooks

        warn_prefix_unstable(
            [*registered_turn_hooks(), self.config.hooks], self.pipeline_extensions.extensions
        )
        self.pipeline_extensions.emit(
            PipelineStage.PRE_START,
            operation="proxy.startup",
            metadata={"port": self.config.port, "host": self.config.host},
        )
        # Resolve TLS verification: the OS trust store (where IT installs a
        # corporate TLS-inspection root) plus certifi by default, else a custom
        # CA bundle, else a strict-relaxed default context when
        # HEADROOM_TLS_STRICT=0, else httpx's default strict verification.
        # Injection covers the third-party clients that build their own
        # contexts; it also runs here because uvicorn workers can import the
        # app without going through the CLI (they inherit the CLI's marker).
        ensure_process_trust_if_owned()
        _verify = build_httpx_verify()
        _http2, _client_kwargs = _provider_httpx_client_options(self.config, _verify)
        _client_kwargs["event_hooks"]["request"].extend(self.upstream_request_hooks)
        # `install_upstream_pinning` is what makes the SSRF guard's verdict
        # binding: a caller-supplied upstream that passed `is_safe_upstream_url`
        # is dialled at the address that was checked, instead of being resolved
        # a second time here (DNS rebinding). It swaps the pool's DNS layer for
        # direct routes, and refuses guarded upstreams on routes that cannot
        # honour a pin at all — a proxy resolves the target itself, on its own
        # network. Operator-configured upstreams have no pin and are untouched,
        # so trust_env, limits, HTTP/2 and connection reuse are unchanged.
        # Keepalive goes on first: pinning hides proxy pools behind a wrapper.
        self._upstream_http2 = _http2
        self._upstream_client_kwargs = _client_kwargs
        self._install_upstream_clients()
        logger.info("Headroom Proxy started (version %s)", __version__)
        logger.info(f"Optimization: {'ENABLED' if self.config.optimize else 'DISABLED'}")
        self.config.mode = normalize_proxy_mode(self.config.mode)
        logger.info(f"Mode: {self.config.mode}")
        if self.config.mode == PROXY_MODE_TOKEN:
            logger.info("  Prefix freeze: re-freeze after compression")
            logger.info("  Read protection window: 30%% of excluded-tool messages")
            logger.info("  CCR TTL: extended for session lifetime")
            logger.info("  Compression cache: active")
        if self.config.mode == PROXY_MODE_CACHE:
            logger.info("  Prefix freeze: strict (all prior turns immutable)")
            logger.info("  Mutations: latest turn only")
        if self.config.read_maturation:
            _inert = read_maturation_inert_reason(
                self.config.mode,
                quiesce_turns=self.config.read_maturation_quiesce_turns,
                max_hold_turns=self.config.read_maturation_max_hold_turns,
            )
            if _inert:
                logger.warning(
                    "Read maturation: INERT (%s); use --mode token or disable read_maturation",
                    _inert,
                )
            else:
                logger.info(
                    "Read maturation: ENABLED (quiesce_turns=%d max_hold_turns=%d "
                    "min_size_bytes=%d)",
                    self.config.read_maturation_quiesce_turns,
                    self.config.read_maturation_max_hold_turns,
                    self.config.read_maturation_min_size_bytes,
                )
        # Effective compression posture, resolved (not merely requested). The
        # savings profile reaches the router through two paths — the config
        # object and the seeded process env — and `setdefault` semantics mean a
        # stale HEADROOM_* value silently overrides the profile that names it.
        # A deployment can therefore log `savings_profile=coding` while actually
        # running balanced's thresholds, and the only prior evidence was a
        # single easily-missed WARNING. Print what is actually in force so
        # "which profile am I really running?" is answerable from the banner.
        try:
            _eff = proxy_pipeline_kwargs(self.config)
            # Read cross-turn dedup off the CONSTRUCTED router, not off the env.
            # ContentRouter resolves it as `config.enable_cross_turn_dedup OR
            # $HEADROOM_DEDUPE`, so reporting the env alone would be a guess that
            # happens to be right only while nothing sets the config field. A
            # banner line exists to be trusted; it must read what was resolved.
            _dedupe: object = "unknown"
            for _t in getattr(self.anthropic_pipeline, "transforms", []):
                if isinstance(_t, ContentRouter):
                    _dedupe = bool(getattr(_t, "_cross_turn_dedup_enabled", False))
                    break
            logger.info(
                "Savings profile: %s (effective: min_tokens=%s min_chars_block=%s "
                "compress_user=%s dedupe=%s tool_search=%s)",
                self.config.savings_profile or DEFAULT_PROFILE,
                _eff.get("min_tokens_to_compress", "default"),
                _eff.get("min_chars_for_block_compression", "default(500)"),
                _eff.get("compress_user_messages", False),
                _dedupe,
                tool_search_deferral_enabled(),
            )
        except Exception:  # never let a banner line block startup
            logger.debug("effective savings-profile banner skipped", exc_info=True)
        logger.info(f"Caching: {'ENABLED' if self.config.cache_enabled else 'DISABLED'}")
        logger.info(f"Rate Limiting: {'ENABLED' if self.config.rate_limit_enabled else 'DISABLED'}")
        logger.info(
            f"Connection Pool: max_connections={self.config.max_connections}, "
            f"max_keepalive={self.config.max_keepalive_connections}, "
            f"http2={'ENABLED' if _http2 else 'DISABLED'}"
        )

        # Unit 4 pre-upstream concurrency announcement. Report the resolved
        # value (auto-detected vs. explicit) so operators can correlate
        # ``pre_upstream_wait_ms`` log lines with the configured cap.
        if self.anthropic_pre_upstream_sem is None:
            logger.info("Anthropic pre-upstream concurrency: unbounded (explicitly disabled)")
        else:
            _explicit = self.config.anthropic_pre_upstream_concurrency
            _origin = "auto-detected" if _explicit is None else "explicit"
            logger.info(
                "Anthropic pre-upstream concurrency: %d (%s)",
                self.anthropic_pre_upstream_concurrency,
                _origin,
            )
        logger.info(
            "Anthropic pre-upstream timeouts: acquire=%.1fs compression=%.1fs memory_context=%.1fs",
            self.anthropic_pre_upstream_acquire_timeout_seconds,
            float(COMPRESSION_TIMEOUT_SECONDS),
            self.anthropic_pre_upstream_memory_context_timeout_seconds,
        )

        logger.info("Smart Routing: ENABLED (ContentRouter is always active)")

        # Eagerly load ALL compressors, parsers, and detectors at startup
        # This eliminates cold-start latency spikes on first requests.
        # Iterate BOTH pipelines (Anthropic + OpenAI) and dedupe transforms
        # by id() so shared-transform instances never load twice. The
        # resulting status dict is merged into ``self.warmup`` so /debug/warmup
        # (Unit 5) and /readyz have a single source of truth.
        self._kompress_status = "not installed"
        eager_status: dict[str, str] = {}

        if self.config.optimize:
            logger.info("Pre-loading compressors and parsers...")
            # Run the preload OFF the event loop with a bound. The loop body
            # already swallows per-transform Exceptions, so the only thing that
            # can still block ASGI lifespan startup (and therefore the socket
            # bind) is a hang or an uncatchable native stall during a model load
            # on Windows — the "never opens its port" failure in #790. Capping it
            # means startup always returns and uvicorn binds; on timeout the
            # transforms simply fall back to lazy loading on first use.
            transform_statuses: list[dict[str, str]] = []
            try:
                eager_status, transform_statuses = await asyncio.wait_for(
                    asyncio.to_thread(self._eager_preload_transforms),
                    timeout=EAGER_PRELOAD_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                logger.warning(
                    "Eager preload exceeded %.0fs or failed (%s); continuing so "
                    "the proxy still binds — transforms load lazily on first use.",
                    EAGER_PRELOAD_TIMEOUT_SECONDS,
                    exc,
                )
                eager_status, transform_statuses = {}, []
            # Merge warmup status on the main thread (WarmupRegistry is not
            # written off-thread).
            for transform_status in transform_statuses:
                self.warmup.merge_transform_status(transform_status)

        # Update internal status from eager loading results
        if eager_status.get("kompress") in {"enabled", "deferred"}:
            self._kompress_status = eager_status["kompress"]
        if eager_status.get("code_aware") == "enabled":
            self._code_aware_status = "enabled"
        kompress_enabled = any(
            transform.config.enable_kompress
            for pipeline in (self.anthropic_pipeline, self.openai_pipeline)
            for transform in pipeline.transforms
            if isinstance(transform, ContentRouter)
        )

        # Log component status
        if self._kompress_status == "enabled":
            if eager_status.get("kompress_backend") == "remote":
                logger.info("Kompress: ENABLED (remote endpoint; no local model)")
            else:
                logger.info("Kompress: ENABLED (ModernBERT token compressor)")
        elif self._kompress_status == "deferred":
            if self._start_kompress_background_warmup():
                logger.info("Kompress: DEFERRED (warming in the background after startup)")
            else:
                logger.info("Kompress: DEFERRED (model loads on first request)")
        elif not kompress_enabled and (
            self.config.optimize
            or self.config.disable_kompress
            or self.config.disable_kompress_anthropic is True
            or self.config.disable_kompress_openai is True
        ):
            logger.info("Kompress: DISABLED")
        elif self.config.optimize:
            logger.info("Kompress: not installed (pip install headroom-ai[ml] for ML compression)")
        self._start_readiness_gate()

        if self._code_aware_status == "enabled":
            logger.info("Code-Aware: ENABLED (AST-based compression)")
            if "tree_sitter" in eager_status:
                logger.info(f"Tree-Sitter: {eager_status['tree_sitter']}")
        elif self._code_aware_status == "lazy":
            logger.info("Code-Aware: LAZY (will load when code content detected)")
        elif self._code_aware_status == "available":
            logger.info("Code-Aware: available but disabled (use --code-aware)")
        elif self._code_aware_status == "unavailable":
            logger.info("Code-Aware: not installed (pip install headroom-ai[code])")
        elif self._code_aware_status == "disabled":
            logger.info("Code-Aware: DISABLED")

        if eager_status.get("magika") == "enabled":
            logger.info("Magika: ENABLED (ML content detection)")

        if self.memory_handler:
            if (
                self.config.memory_backend == "qdrant-neo4j"
                and not self.config.memory_neo4j_password
            ):
                logger.warning(
                    "NEO4J password is not set — using default credentials is insecure in production"
                )
            self.warmup.memory_backend.mark_loading()
            try:
                await self.memory_handler.ensure_initialized()
            except Exception as exc:  # pragma: no cover - defensive
                self.warmup.memory_backend.mark_error(str(exc))
                logger.warning("Memory: backend initialization failed (startup continues): %s", exc)
            memory_status = self.memory_handler.health_status()
            if memory_status.get("initialized"):
                self.warmup.memory_backend.mark_loaded(
                    handle=self.memory_handler,
                    backend=memory_status.get("backend"),
                )
                # Force one embed call so the ONNX graph is compiled now,
                # not lazily during the first request. Best-effort — any
                # failure is swallowed inside warmup_embedder.
                self.warmup.memory_embedder.mark_loading()
                warmed = await self.memory_handler.warmup_embedder()
                if warmed:
                    self.warmup.memory_embedder.mark_loaded()
                else:
                    # Not an error — e.g. qdrant-neo4j has no embedder slot
                    # we can reach, or the backend simply exposes no handle.
                    self.warmup.memory_embedder.mark_null()
            else:
                if self.warmup.memory_backend.status != "error":
                    self.warmup.memory_backend.mark_null()
                self.warmup.memory_embedder.mark_null()
            logger.info(
                "Memory: ENABLED "
                f"(backend={memory_status['backend']}, initialized={memory_status['initialized']})"
            )
        else:
            logger.info("Memory: DISABLED")

        # CCR status
        ccr_features = []
        if self.config.ccr_inject_tool:
            ccr_features.append("tool_injection")
        if self.config.ccr_handle_responses:
            ccr_features.append("response_handling")
        if self.config.ccr_context_tracking:
            ccr_features.append("context_tracking")
        if self.config.ccr_proactive_expansion:
            ccr_features.append("proactive_expansion")
        if ccr_features:
            logger.info(f"CCR (Compress-Cache-Retrieve): ENABLED ({', '.join(ccr_features)})")
        else:
            logger.info("CCR: DISABLED")
        logger.info(f"Savings history: {self.metrics.savings_tracker.storage_path}")

        # Reset and rebuild the quota tracker registry for this server instance.
        # reset_quota_registry() ensures a clean slate when the proxy is restarted
        # (e.g. in tests that spin up multiple app instances in the same process).
        reset_quota_registry()
        registry = get_quota_registry()
        tracker = configure_subscription_tracker(
            poll_interval_s=self.config.subscription_poll_interval_s,
            active_window_s=self.config.subscription_active_window_s,
            enabled=self.config.subscription_tracking_enabled,
        )
        registry.register(tracker)
        registry.register(get_codex_rate_limit_state())
        registry.register(get_copilot_quota_tracker())
        await registry.start_all()

        if self.config.subscription_tracking_enabled:
            logger.info(
                "Subscription tracking: ENABLED "
                f"(poll_interval={self.config.subscription_poll_interval_s}s, "
                f"active_window={self.config.subscription_active_window_s}s)"
            )
        else:
            logger.info("Subscription tracking: DISABLED")

        copilot_tracker = get_copilot_quota_tracker()
        if copilot_tracker.is_available():
            logger.info("GitHub Copilot quota tracking: ENABLED")
        else:
            logger.info(
                "GitHub Copilot quota tracking: DISABLED "
                "(set GITHUB_TOKEN or GITHUB_COPILOT_GITHUB_TOKEN to enable)"
            )

        # Log local telemetry status so operators can see it in the log stream.
        # This is HEADROOM_TELEMETRY only (local aggregate stats; nothing
        # sent externally). It is NOT a statement about the anonymous upload
        # beacon (HEADROOM_BEACON), which is a separate, ON-by-default switch
        # (telemetry/beacon.py) still present in this codebase — the previous
        # wording here ("the anonymous telemetry beacon was removed") was
        # false and predates this fix. See is_beacon_enabled() below for the
        # accurate beacon-shipping status.
        if is_telemetry_enabled():
            logger.info(
                "Local telemetry: ENABLED (aggregate stats, local only — nothing sent "
                "externally). Opt out: HEADROOM_TELEMETRY=off or --no-telemetry"
            )
        else:
            logger.info(
                "Local telemetry: DISABLED (off by default — opt in: "
                "HEADROOM_TELEMETRY=on or --telemetry)"
            )
        if is_beacon_enabled():
            logger.info(
                "Anonymous upload beacon: ENABLED (default — session summaries are sent to "
                "Headroom Labs). Opt out: HEADROOM_BEACON=off, HEADROOM_TELEMETRY=off or "
                "DO_NOT_TRACK=1"
            )
        else:
            logger.info("Anonymous upload beacon: DISABLED (%s)", beacon_off_reason())

        self.pipeline_extensions.emit(
            PipelineStage.POST_START,
            operation="proxy.startup",
            metadata={
                "port": self.config.port,
                "host": self.config.host,
                "warmup": self.warmup.to_dict(),
            },
        )

    def _new_upstream_client(self, *, http2: bool) -> httpx.AsyncClient:
        """One shared upstream client: keepalive, then pinning (see startup)."""
        return install_upstream_pinning(
            install_tcp_keepalive(
                httpx.AsyncClient(http2=http2, **self._upstream_client_kwargs),
                self.config.upstream_tcp_keepalive_seconds,
            )
        )

    def _install_upstream_clients(self) -> None:
        """Build a new generation of the shared clients under the watchdog."""
        previous = self._upstream_generation
        generation = UpstreamClientGeneration(0 if previous is None else previous.number + 1)
        deadline = float(getattr(self.config, "upstream_watchdog_seconds", 0) or 0)

        def build(http2: bool) -> httpx.AsyncClient:
            return install_upstream_watchdog(
                self._new_upstream_client(http2=http2),
                send_deadline=deadline,
                generation=generation,
                on_send_timeout=self._recycle_upstream_clients,
            )

        primary = build(self._upstream_http2)
        # Reuse the primary client when HTTP/2 is already off; otherwise keep a
        # dedicated HTTP/1.1 client for ChatGPT passthrough.
        h1 = primary if not self._upstream_http2 else build(False)
        self._upstream_generation = generation
        self.http_client = primary
        self.http_client_h1 = h1

    def _recycle_upstream_clients(self, generation: UpstreamClientGeneration) -> None:
        """Swap in fresh clients after a send-phase watchdog expiry.

        Runs synchronously on the event loop, so the generation check and the
        swap are atomic: of many requests timing out together, the first swaps
        and the rest find their generation already retired. The old clients
        close in the background once their open streams drain.
        """
        if generation is not self._upstream_generation or self.http_client is None:
            return
        old_clients = [self.http_client]
        if self.http_client_h1 is not None and self.http_client_h1 is not self.http_client:
            old_clients.append(self.http_client_h1)
        try:
            self._install_upstream_clients()
        except Exception:
            logger.exception("Upstream watchdog: could not build replacement clients")
            return
        logger.warning(
            "Upstream watchdog: replaced upstream clients (generation %d -> %d); "
            "%d request(s) still open on the old ones",
            generation.number,
            generation.number + 1,
            generation.in_flight,
        )
        self._upstream_retirer.retire(old_clients, generation)

    async def shutdown(self):
        """Cleanup async resources."""
        self._get_shutdown_event().set()
        # First, before any await can hit the shutdown step timeout.
        if self._prefix_state_file:
            self.session_tracker_store.save_state(self._prefix_state_file)
        if self._undo_exit_signal_save is not None:
            self._undo_exit_signal_save()
            self._undo_exit_signal_save = None
        gateway_tasks = getattr(self, "_gateway_tasks", [])
        for task in gateway_tasks:
            task.cancel()
        await asyncio.gather(*gateway_tasks, return_exceptions=True)
        self._gateway_tasks = []

        from headroom.proxy.gateway_turn import drain_bookings

        await drain_bookings(SHUTDOWN_CLOSE_TIMEOUT_SECONDS)
        await self._upstream_retirer.shutdown()
        if self.http_client_h1 and self.http_client_h1 is not self.http_client:
            await close_upstream_client(self.http_client_h1, timeout=SHUTDOWN_CLOSE_TIMEOUT_SECONDS)
        self.http_client_h1 = None
        if self.http_client:
            await close_upstream_client(self.http_client, timeout=SHUTDOWN_CLOSE_TIMEOUT_SECONDS)
            self.http_client = None

        if self.memory_handler and hasattr(self.memory_handler, "close"):
            await self.memory_handler.close()

        if self.shared_compress_sessions is not None:
            with contextlib.suppress(Exception):
                self.shared_compress_sessions.close()
            self.shared_compress_sessions = None

        with contextlib.suppress(Exception):
            from headroom.models.ml_models import MLModelRegistry

            released_models = []
            released_models.extend(MLModelRegistry.unload_prefix("technique_router:"))
            released_models.extend(MLModelRegistry.unload_prefix("siglip:"))
            if released_models:
                logger.info("Released image optimizer models: %s", ", ".join(released_models))

        # Stop all quota trackers via the registry
        await get_quota_registry().stop_all()

        # Persist any savings the tracker's write throttle is still holding, so
        # a graceful shutdown doesn't drop the last few requests' totals.
        with contextlib.suppress(Exception):
            self.metrics.savings_tracker.flush()

        # Print final stats
        self._print_summary()

    def _print_summary(self):
        """Print session summary."""
        m = self.metrics
        logger.info("=" * 70)
        logger.info("HEADROOM PROXY SESSION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Total requests:        {m.requests_total}")
        logger.info(f"Cached responses:      {m.requests_cached}")
        logger.info(f"Rate limited:          {m.requests_rate_limited}")
        if m.requests_rate_limited:
            # The split an operator acts on differently: our limiter firing
            # means raise the cap, the provider's means back off / shard keys.
            by_source = m.requests_rate_limited_by_source
            logger.info(f"  headroom limiter:    {by_source.get('headroom', 0)}")
            logger.info(f"  upstream 429s:       {by_source.get('upstream', 0)}")
        logger.info(f"Failed:                {m.requests_failed}")
        logger.info(f"Input tokens:          {m.tokens_input_total:,}")
        logger.info(f"Output tokens:         {m.tokens_output_total:,}")
        # ONE headline: message compression + tool-schema deferral. Deferral can't move
        # tok_before/after (tool bytes never reach count_messages), so it used to print
        # as a separate line that read like a side metric rather than savings.
        logger.info(f"Tokens saved:          {m.tokens_saved_total + m.tool_search_saved_total:,}")
        if m.tool_search_saved_total > 0:
            logger.info(f"  messages:            {m.tokens_saved_total:,}")
            logger.info(f"  tool schemas:        {m.tool_search_saved_total:,}")
        # Active-compression ratio: savings as a fraction of what we
        # *attempted* to compress (extracted units + tool schema),
        # NOT the whole request. The full-request denominator is
        # dominated by frozen prefix bytes (instructions, user msgs,
        # prior turns) that we never touch — including them collapses
        # the headline number even on sessions where every attempted
        # compression succeeded.
        attempted = getattr(m, "attempted_input_tokens_total", 0)
        if attempted > 0:
            # `attempted` is pre-compression; savings rate is plain
            # saved / attempted.
            savings_pct = (m.tokens_saved_total / attempted) * 100
            logger.info(f"Active compression:    {savings_pct:.1f}%")
            logger.info(f"  (attempted tokens:   {attempted:,})")
        if m.tokens_input_total > 0:
            whole_request_pct = (
                m.tokens_saved_total / (m.tokens_input_total + m.tokens_saved_total)
            ) * 100
            logger.info(f"Of total wire traffic: {whole_request_pct:.2f}%")
        if m.latency_count > 0:
            avg_latency = m.latency_sum_ms / m.latency_count
            logger.info(f"Avg latency:           {avg_latency:.0f}ms")
        logger.info("=" * 70)

    async def _record_request_outcome(self, outcome: RequestOutcome) -> None:
        """Single funnel for per-request bookkeeping.

        Thin wrapper around :func:`headroom.proxy.outcome.emit_request_outcome`
        so call sites can write ``await self._record_request_outcome(outcome)``
        (idiomatic) instead of ``await emit_request_outcome(self, outcome)``.
        The real implementation lives in ``outcome.py`` as a free function so
        test dummies and provider mixins can call it without inheriting from
        ``HeadroomProxy``.

        See ``docs/superpowers/specs/P0-proxy-pipeline-audit.md`` for the
        divergence catalog this funnel collapses.
        """
        from headroom.proxy.outcome import emit_request_outcome

        # Shielded because four call sites are `finally:` blocks inside streaming
        # async generators (streaming.py:1611, :1859, :2069, openai.py:8614). A
        # client disconnect cancels that task, and the funnel now suspends partway
        # through: `record_request` commits the Prometheus counters, then awaits
        # the ledger append in a worker thread. A cancellation landing on that
        # await leaves the request counted in Prometheus but missing from the cost
        # tracker, the request log, and the PERF line `headroom perf` reads.
        #
        # The shield does not swallow the cancellation — the await below still
        # raises CancelledError, so generator teardown propagates exactly as
        # before. It only keeps the bookkeeping from being torn in half.
        await asyncio.shield(emit_request_outcome(self, outcome))

    async def _next_request_id(self) -> str:
        """Generate unique request ID."""
        async with self._request_counter_lock:
            self._request_counter += 1
            return f"hr_{int(time.time())}_{self._request_counter:06d}"

    @property
    def active_request_count(self) -> int:
        """Number of active HTTP and WebSocket ASGI scopes."""
        return self._active_requests

    @property
    def activity_generation(self) -> int:
        """Monotonic generation advanced at request entry and completion."""
        return self._activity_generation

    def _extract_tags(self, headers: dict) -> dict[str, str]:
        """Backwards-compat wrapper around :func:`extract_tags`.

        Handlers call ``extract_tags(headers)`` directly. Kept here for
        any external caller still using ``proxy._extract_tags(headers)``.
        """
        from headroom.proxy.helpers import extract_tags

        return extract_tags(headers)

    def _get_shutdown_event(self) -> asyncio.Event:
        event = getattr(self, "_shutdown_event", None)
        if event is None:
            event = asyncio.Event()
            self._shutdown_event = event
        return event

    async def _wait_for_retry_delay_or_shutdown(self, delay_seconds: float) -> bool:
        try:
            await asyncio.wait_for(self._get_shutdown_event().wait(), timeout=delay_seconds)
            return True
        except asyncio.TimeoutError:
            return False

    def _shutdown_retry_response(self, method: str, url: str) -> httpx.Response:
        return httpx.Response(
            503,
            request=httpx.Request(method, url),
            headers={"content-type": "application/json", "retry-after": "0"},
            json={
                "error": {
                    "type": "shutdown",
                    "message": "Proxy is shutting down; retry backoff cancelled.",
                }
            },
        )

    async def _retry_request(
        self,
        method: str,
        url: str,
        headers: dict,
        body: dict,
        stream: bool = False,
        *,
        original_body_bytes: bytes | None = None,
        body_mutated: bool = True,
        mutation_reasons: list[str] | None = None,
        request_id: str | None = None,
        forwarder_name: str = "server",
        path_for_log: str | None = None,
        timeout: httpx.Timeout | float | None = None,
    ) -> httpx.Response:
        """Make request with retry and exponential backoff.

        Byte-faithful forwarding (PR-A3, fixes P0-2):
          * If ``original_body_bytes`` is provided AND ``body_mutated`` is
            ``False``, the original bytes are forwarded verbatim. SHA-256
            of upstream-received bytes equals client-sent bytes.
          * Otherwise the body dict is canonically re-serialized via
            ``serialize_body_canonical`` (compact separators, ensure_ascii=False).
          * ``HEADROOM_PROXY_PYTHON_FORWARDER_MODE=legacy_json_kwarg`` is an
            explicit operator opt-in for emergency rollback to the old
            ``httpx ... json=body`` behavior.

        The default ``body_mutated=True`` preserves backward compatibility
        for callers that still pass only ``body`` (e.g. CCR continuations
        construct their body from scratch, so canonical serialization is
        correct and original bytes do not exist).
        """
        from headroom.proxy.body_forwarding import select_outbound_body
        from headroom.proxy.helpers import log_outbound_request
        from headroom.proxy.turn_telemetry import note_forwarded_body

        last_error = None
        reasons = list(mutation_reasons or [])
        outbound = select_outbound_body(
            body=body,
            original_body_bytes=original_body_bytes,
            body_mutated=body_mutated,
            mutation_reasons=reasons,
        )
        outbound_bytes, source = outbound.content, outbound.source
        note_forwarded_body(outbound_bytes, url)
        outbound_headers = {**headers, "content-type": "application/json"}

        log_outbound_request(
            forwarder=forwarder_name,
            method=method,
            path=path_for_log or url,
            body_bytes_count=len(outbound_bytes),
            body_mutated=body_mutated,
            mutation_reasons=reasons,
            request_id=request_id,
            source=source,
            dropped_mutation_reasons=outbound.dropped_mutation_reasons,
        )

        post_kwargs: dict = {"content": outbound_bytes, "headers": outbound_headers}
        if timeout is not None:
            post_kwargs["timeout"] = timeout

        from headroom.proxy.handlers.openai import prefers_http1_passthrough

        prefers_h1 = prefers_http1_passthrough(url)

        for attempt in range(self.config.retry_max_attempts):
            # Resolved per attempt: a watchdog expiry may have swapped the
            # clients, and the retry belongs on the fresh one.
            req_client = (
                getattr(self, "http_client_h1", None) or self.http_client
                if prefers_h1
                else self.http_client
            )
            request_trace = RequestWriteTrace()
            post_kwargs["extensions"] = {"trace": request_trace}
            try:
                if stream:
                    # For streaming, we return early - retry happens at higher level
                    return await req_client.post(  # type: ignore[union-attr]
                        url, **post_kwargs
                    )
                else:
                    response = await req_client.post(  # type: ignore[union-attr]
                        url, **post_kwargs
                    )

                    # Transient overloads (429 rate-limit, 529 overloaded):
                    # retry honoring Retry-After, but return verbatim once
                    # exhausted — a clean overload signal beats a synthesized 5xx
                    # (extends #1221 to 529, Anthropic's overloaded_error).
                    if response.status_code in RETRYABLE_OVERLOAD_STATUSES:
                        if (
                            not self.config.retry_enabled
                            or attempt >= self.config.retry_max_attempts - 1
                            or overload_retry_is_futile(
                                response,
                                self.config.retry_max_delay_ms,
                                retries_left=self.config.retry_max_attempts - attempt - 1,
                            )
                        ):
                            return response
                        delay_ms = retry_after_ms(
                            response, self.config.retry_max_delay_ms
                        ) or jitter_delay_ms(
                            self.config.retry_base_delay_ms,
                            self.config.retry_max_delay_ms,
                            attempt,
                        )
                        logger.warning(
                            f"Upstream {response.status_code} (attempt {attempt + 1}), "
                            f"retrying in {delay_ms:.0f}ms"
                        )
                        if await self._wait_for_retry_delay_or_shutdown(delay_ms / 1000):
                            logger.info(
                                "Shutdown interrupted retry backoff for %s %s",
                                method,
                                path_for_log or "<upstream-url>",
                            )
                            return self._shutdown_retry_response(method, url)
                        continue

                    # Don't retry other client errors (4xx)
                    if 400 <= response.status_code < 500:
                        return response

                    # Retry other server errors (5xx)
                    if response.status_code >= 500:
                        raise httpx.HTTPStatusError(
                            f"Server error: {response.status_code}",
                            request=response.request,
                            response=response,
                        )

                    return response

            # httpx.TransportError covers ConnectError, the timeout family, and —
            # crucially — the protocol errors (Local/RemoteProtocolError, e.g. an
            # HTTP/2 `StreamReset`) that a poisoned shared h2 connection raises on
            # every in-flight request. Retrying drops the bad connection and
            # re-sends on a fresh one instead of collapsing to a 502. (#1639)
            # A raw ssl.SSLError escapes httpx's TransportError mapping; it is
            # retried only if the request write failed (RequestWriteTrace).
            except (httpx.TransportError, httpx.HTTPStatusError, ssl.SSLError) as e:
                last_error = e

                if (
                    not self.config.retry_enabled
                    or attempt >= self.config.retry_max_attempts - 1
                    or request_trace.forbids_retry(e)
                ):
                    # On exhaustion, preserve the upstream 5xx status (e.g. 503
                    # Service Unavailable, 500, 502, 504) so the client can apply
                    # its own retry/backoff. Collapsing every exhausted 5xx into a
                    # generic 502 hides the retryable signal and makes clients give
                    # up. The 429/529 overload statuses are already returned
                    # verbatim by the RETRYABLE_OVERLOAD_STATUSES branch above and
                    # never reach here. ConnectError/TimeoutException carry no
                    # response, so those still raise.
                    if isinstance(e, httpx.HTTPStatusError) and e.response is not None:
                        return e.response
                    raise

                # Exponential backoff with jitter
                delay_with_jitter = jitter_delay_ms(
                    self.config.retry_base_delay_ms,
                    self.config.retry_max_delay_ms,
                    attempt,
                )

                logger.warning(
                    f"Request failed (attempt {attempt + 1}), retrying in {delay_with_jitter:.0f}ms: {e!r}"
                )
                if await self._wait_for_retry_delay_or_shutdown(delay_with_jitter / 1000):
                    logger.info(
                        "Shutdown interrupted retry backoff for %s %s",
                        method,
                        path_for_log or "<upstream-url>",
                    )
                    return self._shutdown_retry_response(method, url)

        if last_error is None:
            raise RuntimeError(
                "retry loop exhausted with no error recorded; retry_max_attempts must be >= 1"
            )
        raise last_error


async def _log_toin_stats_periodically(interval_seconds: int = 300) -> None:
    """Background task that logs TOIN stats periodically.

    Args:
        interval_seconds: How often to log stats (default: 5 minutes).
    """
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            toin = get_toin()
            stats = toin.get_stats()
            total_compressions = stats.get("total_compressions", 0)
            if total_compressions > 0:
                patterns = stats.get("patterns_tracked", 0)
                retrievals = stats.get("total_retrievals", 0)
                retrieval_rate = stats.get("global_retrieval_rate", 0.0)
                logger.info(
                    "TOIN: %d patterns, %d compressions, %d retrievals, %.1f%% retrieval rate",
                    patterns,
                    total_compressions,
                    retrievals,
                    retrieval_rate * 100,
                )
        except Exception as e:
            logger.debug("Failed to log TOIN stats: %s", e)


def _register_memory_components(proxy: HeadroomProxy, tracker: MemoryTracker) -> None:
    """Register all memory-tracked components with the tracker.

    This function is idempotent - it checks if components are already registered.

    Args:
        proxy: The HeadroomProxy instance.
        tracker: The MemoryTracker instance.
    """
    # Register compression store (global singleton)
    if "compression_store" not in tracker.registered_components:
        store = get_compression_store()
        tracker.register("compression_store", store.get_memory_stats)
    gateway_turns = proxy.gateway_turns
    if gateway_turns is not None and "gateway_pending_turns" not in tracker.registered_components:
        tracker.register("gateway_pending_turns", gateway_turns.memory_stats)

    # Register semantic cache (instance on proxy)
    if proxy.cache and "semantic_cache" not in tracker.registered_components:
        tracker.register("semantic_cache", proxy.cache.get_memory_stats)

    # Register request logger (instance on proxy)
    if proxy.logger and "request_logger" not in tracker.registered_components:
        tracker.register("request_logger", proxy.logger.get_memory_stats)

    if "session_tracker" not in tracker.registered_components:
        tracker.register("session_tracker", proxy.session_tracker_store.memory_stats)

    # Register batch context store (global singleton)
    if "batch_context_store" not in tracker.registered_components:
        try:
            from ..ccr.batch_store import get_batch_context_store

            batch_store = get_batch_context_store()
            if hasattr(batch_store, "get_memory_stats"):
                tracker.register("batch_context_store", batch_store.get_memory_stats)
        except ImportError:
            pass

    # Note: graph_store and vector_index are created per-user within the
    # LocalMemoryBackend, not as global singletons. They would need to be
    # registered when the memory system is initialized with specific backends.


def _request_is_loopback(request: Request, *, allow_gateway_peer: bool = True) -> bool:
    """Return True iff the caller is on loopback by *both* peer IP and Host header.

    Mirrors the two-gate check in :func:`loopback_guard.require_loopback`
    (loopback client IP + loopback ``Host`` header, the DNS-rebinding defence)
    but returns a bool instead of raising. Endpoints use it to vary their
    payload — serving sensitive sub-blocks (upstream URLs, per-request logs)
    only to loopback callers — rather than 404ing network callers that still
    have a legitimate use for the non-sensitive aggregate fields.

    ``allow_gateway_peer=False`` drops the trusted-gateway-CIDR equivalence
    below, for callers (settings writes) that need a genuine loopback peer.
    """
    from headroom.proxy.loopback_guard import is_loopback_host, is_loopback_host_header

    client = getattr(request, "client", None)
    client_host = getattr(client, "host", None) if client is not None else None
    try:
        host_header = request.headers.get("host")
    except AttributeError:
        host_header = None

    # The Host-header gate is the DNS-rebinding defence and always applies.
    if not is_loopback_host_header(host_header):
        return False

    # Genuine loopback peer (native run, or curl inside the container).
    if is_loopback_host(client_host):
        return True
    if not allow_gateway_peer:
        return False

    # Containerized dashboards: when Headroom runs in a bridge-network
    # container, a browser on the host reaches it via the container's
    # gateway, so ``request.client.host`` is the gateway IP, not 127.0.0.1
    # — and the per-request logs / upstream URLs get stripped even though
    # the operator is local. Treat a peer inside an operator-configured
    # trusted-gateway CIDR as loopback-equivalent. Opt-in and empty by
    # default (HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS), so this is a no-op
    # unless the operator explicitly allow-lists their container gateway.
    from headroom.proxy.forwarded_headers import (
        load_trusted_gateway_cidrs,
        peer_is_trusted_gateway,
    )

    return peer_is_trusted_gateway(client_host, load_trusted_gateway_cidrs())


def _request_can_view_dashboard_metadata(
    request: Request,
    trusted_dashboard_client_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
    *,
    allow_gateway_peer: bool = True,
) -> bool:
    """Authorize sensitive ``/stats`` metadata without widening admin access."""
    if _request_is_loopback(request, allow_gateway_peer=allow_gateway_peer):
        return True

    from headroom.proxy.forwarded_headers import peer_is_trusted_gateway, resolve_client_ip

    try:
        host_header = request.headers.get("host")
    except AttributeError:
        return False
    if not is_ip_literal_host_header(host_header):
        return False
    # is_ip_literal_host_header() rejects a missing Host, so host_header is a str here.
    assert host_header is not None

    # CIDR authorization makes this endpoint usable by a remote dashboard, but
    # it must not let an unrelated site read sensitive metadata through a
    # victim's browser. Native CLI clients usually send neither header, so
    # absence remains valid. If either browser provenance header is present,
    # require it to identify this exact scheme/host/port.
    if not _request_has_same_origin_or_no_provenance(request, host_header):
        return False

    return peer_is_trusted_gateway(
        resolve_client_ip(request),
        trusted_dashboard_client_cidrs,
    )


def _request_can_view_stats_metadata(
    request: Request,
    trusted_dashboard_client_cidrs: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    """Authorize per-request ``/stats`` metadata (ids, providers, models, errors).

    Everything :func:`_request_can_view_dashboard_metadata` allows, plus callers
    that proved they hold ``HEADROOM_PROXY_TOKEN``: the security gate sets
    ``request.state.proxy_authenticated`` only after a constant-time token match.
    That is what a dashboard fronted by an authenticating reverse proxy sends
    (the proxy adds the token after its own sign-in). Such a caller reaches
    ``/stats`` with a domain ``Host`` and a peer outside any trusted CIDR, so
    the Host/CIDR rule above can never admit it, and the dashboard's
    "Recent Requests" table stays empty. This widens what the token grants:
    every holder sees the request metadata of every caller on this proxy
    (docs/content/docs/security-model.mdx, "What the proxy token unlocks").
    The settings routes and the loopback-only routes keep their own guards.
    """
    if getattr(request.state, "proxy_authenticated", False) is True:
        return True
    return _request_can_view_dashboard_metadata(request, trusted_dashboard_client_cidrs)


def _request_has_same_origin_or_no_provenance(request: Request, host_header: str) -> bool:
    """Accept no browser provenance, otherwise require same-origin headers."""

    request_scheme = effective_request_scheme(request)
    expected_origin = _normalized_http_origin(f"{request_scheme}://{host_header}")
    if expected_origin is None:
        return False

    for header_name in ("origin", "referer"):
        header_value = request.headers.get(header_name)
        if header_value and _normalized_http_origin(header_value) != expected_origin:
            return False
    return True


#: Feedback-pattern keys built verbatim from agent query text. They are useful
#: in-process for compression decisions but must never reach an HTTP response —
#: same privacy contract the TOIN endpoints were brought under in #2926/#2927.
_FEEDBACK_QUERY_TEXT_KEYS = ("common_queries", "queried_fields")


def _feedback_stats_without_query_text(stats: dict[str, Any]) -> dict[str, Any]:
    """Return ``stats`` with per-tool query text stripped from ``tool_patterns``.

    Copies only the levels it edits; the aggregate counters are shared with the
    caller's dict, which is fine because they are scalars.
    """

    patterns = stats.get("tool_patterns")
    if not isinstance(patterns, dict):
        return stats

    scrubbed: dict[str, Any] = {}
    for name, pattern in patterns.items():
        if isinstance(pattern, dict):
            scrubbed[name] = {
                key: value for key, value in pattern.items() if key not in _FEEDBACK_QUERY_TEXT_KEYS
            }
        else:
            scrubbed[name] = pattern

    return {**stats, "tool_patterns": scrubbed}


_is_known_websocket_callback_failure = is_known_websocket_callback_failure


_tool_schema_saved_from_tags = tool_schema_saved_from_tags


def read_proxy_token(headers: Mapping[str, str]) -> str | None:
    """Return the caller-supplied proxy token from request headers, or ``None``.

    Shared by the HTTP security gate and :class:`WebSocketAuthMiddleware` so the
    two transports cannot drift on what counts as a credential. Header names are
    expected to be lowercase (Starlette's ``Headers`` is case-insensitive; the
    WebSocket middleware lowercases the raw ASGI pairs itself).
    """
    raw = headers.get("x-headroom-proxy-token")
    if raw is not None:
        return str(raw) or None

    # A provider credential can legitimately occupy Authorization (for example,
    # an OAuth/subscription client). Prefer the explicit proxy header whenever
    # it is present so that the upstream credential is not mistaken for the
    # proxy credential.
    auth = str(headers.get("authorization") or "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


# Generic HTTP clients a ``proxy_auth_rejected`` line may name by their
# User-Agent product token, after the agent harnesses in CLIENT_UA_MAP. Any
# other User-Agent logs as ``other``: the header is caller-controlled text.
_AUTH_REJECTION_CLIENTS = frozenset(
    {
        "anthropic",
        "axios",
        "codex_cli_rs",
        "curl",
        "go-http-client",
        "mozilla",
        "node",
        "okhttp",
        "openai",
        "python-httpx",
        "python-requests",
        "python-urllib",
        "wget",
    }
)


def _auth_rejection_context(headers: Mapping[str, str]) -> tuple[str, str]:
    """``(ua, xff)`` for a rejection log line, drawn from a fixed vocabulary.

    Both headers are caller-controlled, so neither is logged as received.
    ``ua`` is the harness name ``CLIENT_UA_MAP`` gives the User-Agent (the
    same names the rest of the proxy uses, e.g. ``claude-code``, ``codex``),
    else its product token when ``_AUTH_REJECTION_CLIENTS`` lists it, else
    ``other``. ``X-Client`` is deliberately not consulted: unlike
    ``classify_client``, nothing here may echo free text. ``xff`` is the leftmost
    ``X-Forwarded-For`` hop when it is a plain IP address, else ``invalid``.
    Either is ``none`` when its header is absent. ``xff`` is unverified, so it
    only helps attribute rejected callers behind a gateway whose peer address
    is all the gate sees. It is never used for any decision. Credentials are
    never read here.
    """
    from headroom.proxy.forwarded_policy import header_first

    ua_lower = str(headers.get("user-agent") or "").lower()
    product = ua_lower.partition("/")[0].strip()
    harness = next((name for needle, name in CLIENT_UA_MAP if needle in ua_lower), None)
    if not ua_lower:
        ua = "none"
    elif harness is not None:
        ua = harness
    else:
        ua = product if product in _AUTH_REJECTION_CLIENTS else "other"

    hop = header_first(str(headers.get("x-forwarded-for") or ""))
    try:
        address = ipaddress.ip_address(hop)
    except ValueError:
        return ua, "invalid" if hop else "none"
    # An IPv6 zone index (fe80::1%<zone>) is free text, so refuse it too.
    return ua, "invalid" if getattr(address, "scope_id", None) else str(address)


def _auth_rejection_path(path: object) -> str:
    """The request path for a rejection log line, with control characters escaped.

    The ASGI server percent-decodes the path, so an unauthenticated caller can
    put raw CR/LF, NUL or terminal escapes in it (``%0A``, ``%1B``) and forge or
    garble log lines. ``unicode_escape`` renders every non-printable or
    non-ASCII character (and the backslash itself) as an escape sequence.
    """
    return str(path).encode("unicode_escape").decode("ascii")


_PROXY_TOKEN_HEADER = b"x-headroom-proxy-token"
_FRONT_RELAY_PROOF_HEADER = FRONT_RELAY_PROOF_HEADER.encode("ascii")


def _is_proxy_token_bearer(value: bytes, token_bytes: bytes) -> bool:
    """Whether a raw ``Authorization`` value is ``Bearer <proxy token>``.

    Parses exactly as :func:`read_proxy_token` does (case-insensitive scheme,
    stripped credential) and compares the way the gates do, so a value the gate
    accepted as the proxy credential is always recognised here.
    """
    auth = value.decode("latin-1")
    if not auth.lower().startswith("bearer "):
        return False
    credential = auth[7:].strip()
    return bool(credential) and hmac.compare_digest(
        credential.encode("utf-8", "replace"), token_bytes
    )


def scrub_proxy_token_headers(scope: Any, token_bytes: bytes) -> None:
    """Remove the proxy credential from an ASGI scope before any handler reads it.

    The proxy token authenticates the caller to Headroom and nothing else, but
    the handlers build their upstream headers from the inbound request and only
    drop ``x-headroom-*`` names. A token sent as ``Authorization: Bearer <token>``
    (the documented scraper form, and what the TypeScript SDK sends when it has
    no provider credential) was therefore forwarded to Anthropic/OpenAI. Doing
    this once, on the scope, covers every handler and transport at once instead
    of relying on each upstream call site to remember.

    ``x-headroom-proxy-token`` and the Rust front's ``x-headroom-front-proof``
    are dropped unconditionally, so neither can reach an upstream even with ``HEADROOM_STRIP_INTERNAL_HEADERS=disabled``. An
    ``Authorization`` header is dropped only when it carries the configured
    token; any other value is a provider credential and is left alone.
    """
    headers = scope.get("headers")
    if not headers:
        return
    kept = [
        (name, value)
        for name, value in headers
        if not (
            name.lower() in (_PROXY_TOKEN_HEADER, _FRONT_RELAY_PROOF_HEADER)
            or (
                token_bytes
                and name.lower() == b"authorization"
                and _is_proxy_token_bearer(value, token_bytes)
            )
        )
    ]
    if len(kept) != len(headers):
        scope["headers"] = kept


class WebSocketAuthMiddleware:
    """Enforce ``HEADROOM_PROXY_TOKEN`` on WebSocket handshakes.

    The HTTP security gate is registered with ``@app.middleware("http")``, which
    is a Starlette ``BaseHTTPMiddleware`` — and that class hands any scope whose
    type is not ``http`` straight to the wrapped app. WebSocket connections
    therefore never reached the gate, so every ``app.websocket(...)`` route
    accepted unauthenticated callers even with a token configured. Those routes
    are not incidental: ``/v1/responses`` and ``/v1/live`` relay to the upstream
    provider using the operator's own credentials, and they are registered
    unconditionally. ``/v1/responses`` exists on both transports, so the POST was
    authenticated while the upgrade on the very same path was not.

    Written as a raw ASGI middleware rather than folded into the gate because
    that is the only layer that sees the ``websocket`` scope at all.

    Loopback callers are exempt, matching the HTTP gate exactly (same trust
    boundary as the admin/debug routes). Credentials are read from headers only:
    the handshake carries them fine for the programmatic clients these routes
    serve, and accepting a token from the query string would put it in access
    logs and browser history.
    """

    def __init__(self, app: Any, *, proxy_token: str | None = None) -> None:
        self.app = app
        self.proxy_token = proxy_token
        # Pre-encoded for constant-time comparison, mirroring the HTTP gate:
        # compare_digest on str raises TypeError for non-ASCII input, which
        # would turn a rejected handshake into a 500.
        self.token_bytes = proxy_token.encode("utf-8") if proxy_token else b""
        self.front_relay_proof = (
            front_relay_proof(proxy_token).encode("ascii") if proxy_token else b""
        )

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "websocket":
            await self.app(scope, receive, send)
            return
        if not self.proxy_token:
            scrub_proxy_token_headers(scope, self.token_bytes)
            await self.app(scope, receive, send)
            return

        # Starlette's own Headers rather than a hand-built dict: on a repeated
        # header it returns the FIRST occurrence, which is what the HTTP gate
        # sees. Building a dict here instead took the LAST one, so the two
        # transports disagreed about which `Authorization` counted — exactly the
        # drift the shared reader below exists to prevent.
        from starlette.datastructures import Headers

        headers = Headers(scope=scope)
        client = scope.get("client")
        client_host = client[0] if client else None
        # Loopback exemption needs a loopback peer *and* a local ``Host:``
        # (_loopback_trusted, shared with the HTTP gate). The Host check is
        # the DNS-rebinding defence — a browser on this machine coerced into
        # opening a socket to 127.0.0.1 still sends ``Host: attacker.com``. A
        # missing peer address (UDS, adapters) is not loopback (fails closed).
        host = _host_with_default_port(headers.get("host"), scope)
        if _loopback_trusted(client_host, host, headers, _own_port(scope)):
            # Exempt from the token, not from the scrub: a loopback client that
            # sends the token anyway must not have it forwarded upstream.
            scrub_proxy_token_headers(scope, self.token_bytes)
            await self.app(scope, receive, send)
            return

        provided = read_proxy_token(headers)
        token_ok = provided is not None and hmac.compare_digest(
            provided.encode("utf-8", "replace"), self.token_bytes
        )
        # The Rust front stripped the token of a caller it authenticated and
        # sends the proof instead, as on HTTP.
        if token_ok or _is_front_relay(headers, self.front_relay_proof):
            scrub_proxy_token_headers(scope, self.token_bytes)
            await self.app(scope, receive, send)
            return

        user_agent, forwarded_for = _auth_rejection_context(headers)
        logger.warning(
            "event=proxy_auth_rejected transport=websocket path=%s client=%s reason=%s "
            "ua=%s xff=%s",
            _auth_rejection_path(scope.get("path")),
            client_host,
            "missing_token" if provided is None else "bad_token",
            user_agent,
            forwarded_for,
        )
        # Receive the handshake before refusing it: ASGI servers send
        # ``websocket.connect`` and wait for the application to answer, and
        # answering with ``websocket.close`` *before* an accept is what refuses
        # the upgrade on the wire instead of accepting and then dropping it.
        message = await receive()
        if message["type"] == "websocket.connect":
            await send({"type": "websocket.close", "code": 1008})


class WebSocketProjectPrefixMiddleware:
    """Normalize project-prefixed WebSocket paths before route matching."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "websocket":
            prefix_project = strip_project_path_prefix(scope)
            headers = {
                name.decode("latin-1"): value.decode("latin-1") for name, value in scope["headers"]
            }
            set_current_project(classify_project(headers) or prefix_project)
        await self.app(scope, receive, send)


class ActivityMiddleware:
    """Track HTTP and WebSocket scopes through their complete ASGI lifetime."""

    def __init__(self, app: Any, *, proxy: HeadroomProxy) -> None:
        self.app = app
        self.proxy = proxy

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        self.proxy._active_requests += 1
        self.proxy._activity_generation += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.proxy._active_requests -= 1
            self.proxy._activity_generation += 1


def _kompress_routers(proxy: HeadroomProxy) -> list[ContentRouter]:
    """Kompress-enabled ContentRouters across both pipelines, deduped by identity."""
    routers: list[ContentRouter] = []
    for pipeline in (proxy.anthropic_pipeline, proxy.openai_pipeline):
        for transform in getattr(pipeline, "transforms", ()):
            if (
                isinstance(transform, ContentRouter)
                and transform.config.enable_kompress
                and all(transform is not item for item in routers)
            ):
                routers.append(transform)
    return routers


def _kompress_compressors(proxy: HeadroomProxy) -> list[Any]:
    """Compressor instances held by the kompress-enabled routers, deduped."""
    compressors: list[Any] = []
    for router in _kompress_routers(proxy):
        for name in ("_kompress", "_kompress_remote"):
            compressor = getattr(router, name, None)
            if compressor is not None and all(compressor is not item for item in compressors):
                compressors.append(compressor)
    return compressors


def create_app(config: ProxyConfig | None = None) -> FastAPI:
    """Create FastAPI application."""
    if not FASTAPI_AVAILABLE:
        raise ImportError("FastAPI required. Install: pip install fastapi uvicorn httpx")

    from headroom.exceptions import ConfigurationError
    from headroom.proxy.forwarded_headers import (
        TRUSTED_GATEWAY_CIDRS_ENV,
        load_trusted_dashboard_client_cidrs,
        load_trusted_gateway_cidrs,
    )

    # Parse once at startup so invalid operator configuration fails loudly.
    trusted_dashboard_client_cidrs = load_trusted_dashboard_client_cidrs()
    # Every HTTP request resolves its client address against the gateway list
    # (see the upstream-client binding below), so a malformed entry must stop
    # the proxy here rather than fail each request with a 500.
    try:
        load_trusted_gateway_cidrs()
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid {TRUSTED_GATEWAY_CIDRS_ENV} entry: {exc}. Fix the CIDR "
            f"list (comma-separated, e.g. 10.0.0.0/8) or unset {TRUSTED_GATEWAY_CIDRS_ENV}."
        ) from exc

    from contextlib import asynccontextmanager

    # Resolve config before file logging so the log can be keyed by port
    # (below). Tradeoff: any log record emitted while ``ProxyConfig`` is
    # constructed on the no-config path (e.g. an invalid HEADROOM_QDRANT_PORT
    # warning) predates the file handler and so is not captured in the file log;
    # the port must be known first, and it is always present (``port`` defaults
    # to 8787), so this is accepted.
    config = config or ProxyConfig()

    # Every process that serves the app (each --workers N worker builds its
    # own) keeps query values out of uvicorn's access log.
    install_access_log_query_filter()

    # Always-on file logging to ~/.headroom/logs/ for `headroom perf` analysis.
    # Installed here (not at module import) so importing headroom.proxy.server
    # in tests or library contexts does not silently attach a RotatingFileHandler
    # to the user's live proxy log. Multi-worker processes add their PID so
    # same-port workers never share a RotatingFileHandler target. Stateless
    # mode must not create a log directory or file; read the process flag too,
    # since an ASGI factory caller may set it only through the environment
    # (HEADROOM_STATELESS, or any HEADROOM_STATE but full).
    from headroom import paths as _hr_paths

    if not config.stateless and not _hr_paths.process_is_stateless():
        _setup_file_logging(
            config.instance_key,
            process_id=os.getpid() if config.worker_processes > 1 else None,
        )

    # Defensive re-apply of file-backed settings for embedded/non-CLI callers
    # that construct the app without going through the `headroom` CLI entrypoint
    # (which already applies them before Click parsing). setdefault keeps
    # explicit env exports authoritative; fail-open so it never blocks startup.
    # settings_store.load() already reports an unreadable or corrupt file; this
    # catches anything else that goes wrong while applying it.
    settings_file: object = "the saved settings file"
    try:
        from headroom import paths as _hr_paths
        from headroom import settings_store

        settings_file = _hr_paths.settings_path()
        settings_store.apply_to_environ(settings_store.load())
    except Exception as exc:  # noqa: BLE001 — settings load must never break startup
        # Settings values can hold credentials, so the exception is described by
        # type and code location only, never its message.
        logger.warning(
            "Could not apply saved settings from %s (%s); continuing with env and "
            "defaults. Fix or remove that file and restart the proxy.",
            settings_file,
            describe_exception(exc),
        )

    # Air-gap master switch. Propagate config.offline to the env so the
    # env-based egress predicates (telemetry, update check, license) all honor
    # it, force HF/transformers offline before any model code loads, and say
    # what is covered.
    #
    # The banner names the exception rather than claiming a whole-process kill
    # switch, and the exception is permanent rather than a to-do: a proxy that
    # refused to forward the caller's request to the caller's own upstream
    # would not be a proxy. Every connection Headroom itself initiates IS
    # refused; tests/test_offline_egress_chokepoint.py fails the build if a new
    # egress path appears that is neither guarded nor one of the four written
    # exceptions. TestDocsMatchTheGuarantee scans this file for the absolute
    # phrasings and fails while any remain.
    if config.offline:
        os.environ.setdefault("HEADROOM_OFFLINE", "1")
    if is_offline():
        apply_offline_env()
        logger.warning(
            "event=proxy_offline_mode air-gap active — every connection Headroom "
            "initiates is refused (telemetry, update check, license reporter, "
            "model/tokenizer/binary/dataset downloads, remote Kompress, "
            "OTLP/Langfuse export, Copilot auth, subscription polling, OpenAI "
            "embedders, Headroom Cloud compression). Still allowed on purpose: "
            "forwarding your requests to the upstream you configured, "
            "operator-configured local endpoints, loopback health probes."
        )

    proxy = HeadroomProxy(config)

    # cc-switch reconciler (opt-in: HEADROOM_CC_SWITCH_RECONCILE=1).
    # Keeps Headroom in the request path while cc-switch overwrites
    # ~/.claude/settings.json on every provider switch. See
    # headroom/proxy/cc_switch_reconciler.py for the full rationale.
    from headroom.proxy.cc_switch_reconciler import (
        CCSwitchReconciler,
        reconciler_enabled,
        refuse_unix_socket_listener,
    )

    refuse_unix_socket_listener(config.uds)
    _cc_reconciler: CCSwitchReconciler | None = None
    if reconciler_enabled():
        _cc_proxy_port = config.port if hasattr(config, "port") else 8787

        def _set_anthropic_upstream(url: str) -> None:
            from headroom.providers.registry import _normalize_api_url

            HeadroomProxy.ANTHROPIC_API_URL = _normalize_api_url(
                url, default=DEFAULT_ANTHROPIC_API_URL
            )

        _cc_reconciler = CCSwitchReconciler(
            proxy_url=f"http://127.0.0.1:{_cc_proxy_port}",
            default_upstream=DEFAULT_ANTHROPIC_API_URL,
            set_upstream=_set_anthropic_upstream,
        )

    # Single-worker-owner lock. With uvicorn workers > 1, each worker runs the
    # lifespan independently. A file lock elects ONE owner worker so that
    # single-instance background tasks (currently the cc-switch reconciler) run
    # once across all workers instead of N times.
    from headroom import paths as _hr_paths

    _beacon_lock_path = _hr_paths.beacon_lock_path(config.instance_key)
    _beacon_lock_fd: list = [None]  # mutable holder for the lock file descriptor
    _beacon_is_owner: list = [False]

    def _try_acquire_beacon_lock() -> bool:
        """Try to acquire the beacon file lock (non-blocking).

        Returns True if this process is the beacon owner.
        """
        if not HAS_FCNTL:
            return True

        fd = None
        try:
            _beacon_lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = open(_beacon_lock_path, "w")  # noqa: SIM115
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fd.write(str(os.getpid()))
            fd.flush()
            _beacon_lock_fd[0] = fd
            return True
        except OSError:
            if fd is not None:
                fd.close()
            return False

    def _release_beacon_lock() -> None:
        """Release the beacon file lock."""
        fd = _beacon_lock_fd[0]
        if fd:
            try:
                if HAS_FCNTL:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                fd.close()
            except Exception:
                pass
            _beacon_lock_fd[0] = None
        try:
            _beacon_lock_path.unlink(missing_ok=True)
        except Exception:
            pass

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        # Arm the C-level liveness watchdog before anything that can touch
        # native code: a GIL seized during startup freezes the process just as
        # thoroughly as one seized while serving (#3178). Per worker, because
        # the timer and the GIL are both process-local.
        from headroom.proxy.hard_watchdog import start_hard_watchdog

        start_hard_watchdog()

        # Complement, not duplicate: the hard watchdog only fires when native
        # code seizes the GIL, so it stays silent when the loop thread is parked
        # inside a GIL-*releasing* call -- every asyncio timeout is then dead
        # too, and the proxy freezes with no log line at all (#4967). This one
        # watches the loop's own heartbeat and dumps the stacks that name the
        # culprit, without ever exiting.
        from headroom.proxy.loop_watchdog import start_loop_watchdog

        start_loop_watchdog()

        # Everything between arming and the startup try/finally below has to
        # run the watchdog's cleanup on failure. A raise here -- a rust-core
        # refusal, the observability gate -- otherwise leaves the monitor armed
        # on a loop that is about to close, and a retry in the same process
        # would inherit a heartbeat that can never tick on its new loop.
        from headroom.proxy.loop_watchdog import stop_loop_watchdog

        try:
            # Hotfix-A0: Rust core deployment smoke test. Refuse to accept
            # traffic if the Rust extension is missing unless the operator
            # explicitly opted out with HEADROOM_REQUIRE_RUST_CORE=false. See
            # Finding #2 in HEADROOM_PROXY_LOG_FINDINGS_2026_05_03.md.
            # `_check_rust_core` either returns ("loaded"|"disabled", _) or
            # calls `sys.exit(78)` — execution past this line implies the
            # rust_core_status is recorded.
            _rust_core_status, _rust_core_error = _check_rust_core()
            app.state.rust_core_status = _rust_core_status
            app.state.rust_core_error = _rust_core_error

            # Degraded mode has to mean something. Every compressor reaches
            # `headroom._core` eventually, so leaving `optimize` on while the
            # extension is unloadable turns each request into an ImportError
            # instead of a proxied response. Drop to the same passthrough path
            # `--no-optimize` uses: no savings, but the client keeps working
            # rather than getting a connection refused (issue #2918).
            #
            # Safe to mutate here: `HeadroomProxy` holds this exact config
            # object, its compressors are built lazily on first use, and
            # `proxy.startup()` has not run yet.
            if _rust_core_status == "disabled" and config.optimize:
                config.optimize = False
                logger.warning(
                    "event=proxy_optimization_disabled reason=rust_core_unavailable "
                    "detail=%r mode=passthrough; traffic is forwarded unmodified, "
                    "restore `headroom._core` to re-enable compression",
                    _rust_core_error,
                )

            _configure_observability_or_refuse()

            app.state.started_at = time.time()
            app.state.ready = False
            app.state.startup_error = None
            app.state.ccr_cleanup_task = None
            app.state.periodic_toin_stats_task = None
            app.state.periodic_malloc_trim_task = None
            app.state.orphan_watchdog_task = None
            app.state.price_refresh_task = None
        except BaseException:
            stop_loop_watchdog()
            raise

        try:
            try:
                previous_handler = _install_loop_exception_handler()
                # Startup
                await proxy.startup()
                # Current model prices, fetched off the startup path (see module).
                from headroom.pricing.live_prices import refresh_periodically

                app.state.price_refresh_task = asyncio.create_task(refresh_periodically())
                if (files := saved_files(proxy)) is not None:
                    await asyncio.to_thread(files.cleanup)
                    app.state.ccr_cleanup_task = asyncio.create_task(files.cleanup_periodically())
                if config.periodic_toin_stats_enabled:
                    app.state.periodic_toin_stats_task = asyncio.create_task(
                        _log_toin_stats_periodically()
                    )
                # Per-worker on purpose: allocator state is per-process, so
                # every worker must trim its own zones (no beacon-owner gate).
                if config.periodic_malloc_trim_enabled:
                    app.state.periodic_malloc_trim_task = asyncio.create_task(
                        trim_periodically(config.malloc_trim_interval_seconds)
                    )
                # Only wrap-spawned proxies carry the env marker; standalone
                # `headroom proxy` and persistent installs never self-exit.
                # Multi-worker runs (HEADROOM_PROXY_CONFIG_JSON is set before
                # forking workers) are excluded: WS sessions are per-worker,
                # so no single worker can observe "zero active sessions", and
                # wrap never requests multiple workers anyway.
                if orphan_watchdog_enabled() and _MULTI_WORKER_CONFIG_ENV not in os.environ:
                    app.state.orphan_watchdog_task = asyncio.create_task(
                        orphan_watchdog_loop(proxy, grace_seconds=orphan_grace_seconds()),
                        name="headroom-orphan-watchdog",
                    )
                if proxy.usage_reporter:
                    await proxy.usage_reporter.start(proxy)
                if proxy.traffic_learner:
                    await proxy.traffic_learner.start()
                if proxy._background_compression_enabled:
                    await proxy._background_compressor.start()

                # Elect the single owner worker (first worker wins the lock).
                _beacon_is_owner[0] = _try_acquire_beacon_lock()

                # Only the owner worker runs the reconciler. With uvicorn
                # workers > 1 each worker runs this lifespan; without this guard
                # every worker would watch + rewrite settings.json concurrently
                # and each process would hold its own HeadroomProxy.ANTHROPIC_API_URL,
                # so workers could disagree on the upstream.
                if _cc_reconciler is not None and _beacon_is_owner[0]:
                    await _cc_reconciler.start()

                app.state.ready = True
                yield
            except Exception as exc:
                app.state.startup_error = str(exc)
                raise
        finally:
            loop: asyncio.AbstractEventLoop | None
            previous: LoopExceptionHandler | None
            try:
                loop = asyncio.get_running_loop()
                previous = previous_handler
            except RuntimeError:
                loop = None
                previous = app.state.previous_loop_exception_handler
            if loop is not None:
                loop.set_exception_handler(previous)

            app.state.ready = False
            logger.info("event=proxy_shutdown reason=signal pid=%d", os.getpid())

            async def _timed(coro: Any, *, label: str, timeout: float) -> None:
                try:
                    await asyncio.wait_for(coro, timeout=timeout)
                except Exception as exc:
                    logger.warning(
                        "event=shutdown_step_timeout_or_error label=%s timeout=%.1fs exc=%r",
                        label,
                        timeout,
                        exc,
                    )

            stop_loop_watchdog()

            price_refresh_task = app.state.price_refresh_task
            if price_refresh_task is not None:
                price_refresh_task.cancel()
                await _timed(
                    asyncio.gather(price_refresh_task, return_exceptions=True),
                    label="price_refresh.stop",
                    timeout=3.0,
                )
                app.state.price_refresh_task = None

            if app.state.ccr_cleanup_task is not None:
                app.state.ccr_cleanup_task.cancel()
                await asyncio.gather(app.state.ccr_cleanup_task, return_exceptions=True)
                app.state.ccr_cleanup_task = None

            periodic_toin_stats_task = app.state.periodic_toin_stats_task
            if periodic_toin_stats_task is not None:
                periodic_toin_stats_task.cancel()
                await _timed(
                    asyncio.gather(periodic_toin_stats_task, return_exceptions=True),
                    label="periodic_toin_stats.stop",
                    timeout=3.0,
                )
                app.state.periodic_toin_stats_task = None

            periodic_malloc_trim_task = app.state.periodic_malloc_trim_task
            if periodic_malloc_trim_task is not None:
                periodic_malloc_trim_task.cancel()
                await _timed(
                    asyncio.gather(periodic_malloc_trim_task, return_exceptions=True),
                    label="periodic_malloc_trim.stop",
                    timeout=3.0,
                )
                app.state.periodic_malloc_trim_task = None

            orphan_watchdog_task = app.state.orphan_watchdog_task
            if orphan_watchdog_task is not None:
                orphan_watchdog_task.cancel()
                await _timed(
                    asyncio.gather(orphan_watchdog_task, return_exceptions=True),
                    label="orphan_watchdog.stop",
                    timeout=3.0,
                )
                app.state.orphan_watchdog_task = None

            if _cc_reconciler is not None:
                await _timed(_cc_reconciler.stop(), label="cc_reconciler.stop", timeout=3.0)
            if _beacon_is_owner[0]:
                _release_beacon_lock()
            if proxy.usage_reporter:
                await _timed(proxy.usage_reporter.stop(), label="usage_reporter.stop", timeout=3.0)
            if proxy.traffic_learner:
                await _timed(
                    proxy.traffic_learner.stop(), label="traffic_learner.stop", timeout=3.0
                )
            if proxy._background_compression_enabled:
                await _timed(
                    proxy._background_compressor.stop(),
                    label="background_compressor.stop",
                    timeout=3.0,
                )
            proxy._background_compression_executor.shutdown(wait=False)
            if proxy.code_graph_watcher:
                proxy.code_graph_watcher.stop()
            await _timed(proxy.shutdown(), label="proxy.shutdown", timeout=5.0)
            shutdown_headroom_tracing()
            shutdown_otel_metrics()

    app = FastAPI(
        title="Headroom Proxy",
        description="Production-ready LLM optimization proxy",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(WebSocketProjectPrefixMiddleware)
    loop_health_state: LoopHealthState = {
        "status": "healthy",
        "known_failures": 0,
        "last_known_failure": None,
    }
    app.state.proxy = proxy
    app.state.started_at = None
    app.state.ready = False
    app.state.startup_error = None
    app.state.loop_callback_health = loop_health_state
    app.state.loop_exception_handler = None
    app.state.previous_loop_exception_handler = None
    # Set by the lifespan startup smoke test (`_check_rust_core`). Default
    # "missing" means lifespan hasn't run yet — anything reading /health
    # before startup completes (rare; lifespan runs before the first
    # request) sees an honest "missing" rather than a stale "loaded".
    app.state.rust_core_status = "missing"
    app.state.rust_core_error = None

    def _iso_utc_now() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _uptime_seconds() -> float:
        started_at = getattr(app.state, "started_at", None)
        if not isinstance(started_at, int | float):
            return 0.0
        return round(max(0.0, time.time() - float(started_at)), 3)

    def _component_health(
        *,
        enabled: bool,
        ready: bool,
        optional: bool = False,
        **details: Any,
    ) -> dict[str, Any]:
        if not enabled:
            status = "disabled"
        elif ready:
            status = "healthy"
        elif optional:
            # Optional/non-gating components report "degraded" rather than
            # "unhealthy" so the top-level status: "healthy" / ready: true
            # payload is not contradicted by a component-level failure label.
            status = "degraded"
        else:
            status = "unhealthy"
        result: dict[str, Any] = {
            "enabled": enabled,
            "ready": (ready if enabled else True),
            "status": status,
        }
        if optional:
            result["optional"] = True
        result.update(details)
        return result

    def _kompress_health_routers() -> list[ContentRouter]:
        return _kompress_routers(proxy)

    def _reconcile_kompress_health() -> bool:
        if not _kompress_health_routers():
            return False

        for compressor in _kompress_compressors(proxy):
            try:
                if not compressor.is_ready():
                    continue
                backend = compressor.ready_backend()
                if not backend:
                    continue
            except Exception:
                continue
            if proxy.warmup.kompress.status == "loaded":
                return True
            proxy.warmup.kompress.mark_loaded(
                handle=compressor, backend=backend, source_status="runtime"
            )
            return True

        try:
            from headroom.transforms.kompress_compressor import HF_MODEL_ID, _kompress_cache
        except ImportError:
            return True

        cached = _kompress_cache.get(HF_MODEL_ID)
        if cached is not None:
            try:
                model, _tokenizer, backend = cached
            except (TypeError, ValueError):
                pass
            else:
                if backend and proxy.warmup.kompress.status != "loaded":
                    proxy.warmup.kompress.mark_loaded(
                        handle=model, backend=backend, source_status="runtime"
                    )
        return True

    def _kompress_detail() -> str:
        """Human-readable reason behind the kompress readiness bit.

        ``ready=false`` on its own is ambiguous — the model may be warming in
        the background, missing from the local cache, or the extras may not be
        installed at all (GH #2730).

        This value is served by the auth-exempt ``/health`` and ``/readyz``, so
        every candidate goes through :func:`public_detail` and anything outside
        ``KOMPRESS_HEALTH_DETAILS`` collapses to ``unavailable``. That matters
        most for ``slot.error``, which carries raw loader exception text.
        ``/debug/warmup`` and the proxy log still hold the precise cause.
        """
        slot = proxy.warmup.kompress
        if slot.status == "loaded":
            return KOMPRESS_DETAIL_LOADED
        detail = slot.info.get("detail")
        if isinstance(detail, str) and detail:
            return public_detail(detail)
        if slot.error:
            return public_detail(slot.error)
        warm_thread = getattr(proxy, "_kompress_warm_thread", None)
        if warm_thread is not None and warm_thread.is_alive():
            return KOMPRESS_DETAIL_WARMING
        source_status = slot.info.get("source_status")
        if isinstance(source_status, str) and source_status:
            return public_detail(source_status)
        return KOMPRESS_DETAIL_NOT_INSTALLED

    def _health_checks() -> dict[str, dict[str, Any]]:
        from headroom.cache.redis_client import states as _redis_states

        features = _redis_states()
        kompress_enabled = _reconcile_kompress_health()
        memory_status = (
            proxy.memory_handler.health_status()
            if proxy.memory_handler
            else {
                "enabled": False,
                "backend": None,
                "initialized": False,
                "native_tool": False,
                "bridge_enabled": False,
            }
        )
        memory_enabled = bool(memory_status.get("enabled", False))
        memory_initialized = bool(memory_status.get("initialized", False))
        session_store_enabled = bool(features)
        session_store_ready = session_store_enabled and all(
            v == "available" for v in features.values()
        )
        return {
            "startup": _component_health(
                enabled=True,
                ready=bool(getattr(app.state, "ready", False)),
                error=getattr(app.state, "startup_error", None),
            ),
            "http_client": _component_health(
                enabled=True,
                ready=proxy.http_client is not None,
            ),
            "cache": _component_health(
                enabled=config.cache_enabled,
                ready=(proxy.cache is not None),
            ),
            "rate_limiter": _component_health(
                enabled=config.rate_limit_enabled,
                ready=(proxy.rate_limiter is not None),
            ),
            "memory": _component_health(
                enabled=memory_enabled,
                ready=memory_initialized,
                backend=memory_status["backend"],
                initialized=memory_initialized,
                native_tool=bool(memory_status.get("native_tool", False)),
                bridge_enabled=bool(memory_status.get("bridge_enabled", False)),
            ),
            "upstream": _component_health(
                enabled=os.environ.get("HEADROOM_SKIP_UPSTREAM_CHECK", "").strip() != "1",
                ready=bool(_upstream_check_cache["ok"]),
                # Reachability is reported, not gated on: the proxy itself is
                # up, and a TLS-inspecting middlebox can fail the probe while
                # real traffic still flows.
                optional=True,
                url=_upstream_check_cache["url"],
                error=_upstream_check_cache["error"],
            ),
            "kompress": _component_health(
                enabled=kompress_enabled,
                ready=proxy.warmup.kompress.status == "loaded",
                optional=True,
                backend=proxy.warmup.kompress.info.get("backend", None),
                detail=_kompress_detail(),
            ),
            # Gateway mode only: Kompress loaded and extension primes done
            # (headroom.proxy.readiness). Disabled, so always ready, otherwise.
            "readiness": _component_health(
                enabled=proxy.readiness.required,
                ready=proxy.readiness.ready,
                **proxy.readiness.check(),
            ),
            "session_store": _component_health(
                enabled=session_store_enabled,
                ready=session_store_ready,
                optional=True,
                features=features,
            ),
        }

    def _runtime_payload() -> dict[str, Any]:
        ws_registry = getattr(proxy, "ws_sessions", None)
        ws_active_sessions = ws_registry.active_count() if ws_registry is not None else 0
        ws_active_relay_tasks = (
            ws_registry.active_relay_task_count() if ws_registry is not None else 0
        )
        # Snapshot compression executor metrics under their lock (gauges
        # mutated by worker threads; not safe to read without).
        with proxy._compression_metrics_lock:
            _comp_queued = proxy._compression_queued
            _comp_queued_max = proxy._compression_queued_max
            _comp_queue_timeouts = proxy._compression_queue_timeouts
            _comp_queue_wait_total = proxy._compression_queue_wait_seconds_total
            _comp_queue_wait_max = proxy._compression_queue_wait_seconds_max
            _comp_in_flight = proxy._compression_in_flight
            _comp_in_flight_max = proxy._compression_in_flight_max
            _comp_run_total = proxy._compression_run_seconds_total
            _comp_run_max = proxy._compression_run_seconds_max
            _comp_leaked = proxy._compression_timed_out_workers_total
            _comp_timed_out_in_flight = proxy._compression_timed_out_in_flight
            _comp_quarantine_active = (
                _comp_timed_out_in_flight >= proxy._compression_quarantine_threshold
                and time.monotonic() < proxy._compression_quarantine_deadline
            )
            _comp_timed_out_in_flight_max = proxy._compression_timed_out_in_flight_max
            _comp_quarantine_activations = proxy._compression_quarantine_activations
            _comp_quarantine_skips = proxy._compression_quarantine_skips
        return {
            "anthropic_pre_upstream": {
                "enabled": proxy.anthropic_pre_upstream_sem is not None,
                "resolved_concurrency": proxy.anthropic_pre_upstream_concurrency,
                "source": (
                    "auto" if config.anthropic_pre_upstream_concurrency is None else "explicit"
                ),
                "acquire_timeout_seconds": proxy.anthropic_pre_upstream_acquire_timeout_seconds,
                "compression_timeout_seconds": float(COMPRESSION_TIMEOUT_SECONDS),
                "memory_context_timeout_seconds": (
                    proxy.anthropic_pre_upstream_memory_context_timeout_seconds
                ),
                "codex_ws_gated": False,
            },
            "compression_executor": {
                "max_workers": proxy.compression_max_workers,
                "queued": _comp_queued,
                "queued_max": _comp_queued_max,
                "queue_timeouts_total": _comp_queue_timeouts,
                "queue_wait_seconds_total": _comp_queue_wait_total,
                "queue_wait_seconds_max": _comp_queue_wait_max,
                "running": _comp_in_flight,
                "in_flight": _comp_in_flight,
                "in_flight_max": _comp_in_flight_max,
                "run_seconds_total": _comp_run_total,
                "run_seconds_max": _comp_run_max,
                "leaked_threads_total": _comp_leaked,
                # Canonical name: this is a cumulative count of workers that
                # finished after their deadline, not live stuck threads.
                # `leaked_threads_total` is kept as a deprecated alias so
                # existing dashboards and watchdogs keep working (#3653).
                "timed_out_workers_total": _comp_leaked,
                "quarantine_active": _comp_quarantine_active,
                "timed_out_workers": _comp_timed_out_in_flight,
                "timed_out_workers_max": _comp_timed_out_in_flight_max,
                "quarantine_activations_total": _comp_quarantine_activations,
                "quarantine_skips_total": _comp_quarantine_skips,
                "source": ("auto" if config.compression_max_workers is None else "explicit"),
            },
            "websocket_sessions": {
                "active_sessions": ws_active_sessions,
                "active_relay_tasks": ws_active_relay_tasks,
            },
            # A wedged loop and a wedged compression worker look identical from
            # the client's side (both freeze a request past every timeout) and
            # nothing distinguishes them in the log while the loop is stalled.
            # These counters make the difference observable after the fact
            # (#4967): a non-zero ``current_stall_seconds`` means the loop is
            # blocked *now*, so no asyncio deadline in the proxy can fire.
            "event_loop_watchdog": _loop_watchdog_snapshot(),
        }

    def _loop_watchdog_snapshot() -> dict[str, Any]:
        """Read the event-loop watchdog counters without ever failing /health."""
        try:
            from headroom.proxy.loop_watchdog import snapshot as _loop_snapshot

            return _loop_snapshot()
        except Exception:  # pragma: no cover - diagnostics must not break /health
            logger.debug("event-loop watchdog snapshot failed", exc_info=True)
            return {"enabled": False}

    def _loop_callback_payload() -> LoopHealthState:
        return {
            "status": loop_health_state["status"],
            "known_failures": loop_health_state["known_failures"],
            "last_known_failure": loop_health_state["last_known_failure"],
        }

    def _install_loop_exception_handler() -> LoopExceptionHandler | None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None

        previous_handler = loop.get_exception_handler()

        def _loop_exception_handler(
            _loop: asyncio.AbstractEventLoop, context: dict[str, Any]
        ) -> None:
            if _is_known_websocket_callback_failure(context):
                loop_health_state["status"] = "unhealthy"
                loop_health_state["known_failures"] += 1
                loop_health_state["last_known_failure"] = {
                    "message": context.get("message"),
                    "exception": str(context.get("exception"))
                    if context.get("exception")
                    else None,
                }
                return

            delegate_handler = app.state.previous_loop_exception_handler
            if delegate_handler is not None:
                delegate_handler(_loop, context)
                return
            _loop.default_exception_handler(context)

        loop.set_exception_handler(_loop_exception_handler)
        app.state.loop_exception_handler = _loop_exception_handler
        app.state.previous_loop_exception_handler = previous_handler
        return previous_handler

    def _health_payload(*, include_config: bool) -> dict[str, Any]:
        checks = _health_checks()
        # Optional soft components must not degrade overall health: a cold
        # model cache, a Redis backoff or an unreachable upstream is not a
        # local failure.
        ready = all(check["ready"] for check in checks.values() if not check.get("optional"))
        payload: dict[str, Any] = {
            "service": "headroom-proxy",
            "status": "healthy" if ready else "unhealthy",
            "ready": ready,
            "version": __version__,
            "timestamp": _iso_utc_now(),
            "uptime_seconds": _uptime_seconds(),
            "checks": checks,
            "runtime": _runtime_payload(),
            # Hotfix-A0: surface rust core load state so operators can alert
            # on `rust_core != "loaded"` (Finding #2).
            "rust_core": getattr(app.state, "rust_core_status", "missing"),
        }
        # Bridge clients cannot see the loopback-only config. Advertise
        # just this capability, never the volume paths or upstream settings.
        if proxy.gateway_retrieval is not None:
            payload["ccr_http_retrieval"] = True
        elif proxy.file_retrieval is not None:
            payload["ccr_file_retrieval"] = True
        elif proxy.file_fallback is not None:
            payload["ccr_file_fallback"] = True
        rust_core_error = getattr(app.state, "rust_core_error", None)
        if rust_core_error:
            payload["rust_core_error"] = rust_core_error
        deployment_profile = os.environ.get("HEADROOM_DEPLOYMENT_PROFILE")
        if deployment_profile:
            payload["deployment"] = {
                "profile": deployment_profile,
                "preset": os.environ.get("HEADROOM_DEPLOYMENT_PRESET"),
                "runtime": os.environ.get("HEADROOM_DEPLOYMENT_RUNTIME"),
                "supervisor": os.environ.get("HEADROOM_DEPLOYMENT_SUPERVISOR"),
                "scope": os.environ.get("HEADROOM_DEPLOYMENT_SCOPE"),
            }
        if include_config:
            profile_kwargs = proxy_pipeline_kwargs(config)
            effective_target_ratio = cast(
                float | None,
                profile_kwargs.get("target_ratio", config.target_ratio),
            )
            payload["config"] = {
                # What *this* process trusts upstream; doctor reads it so it
                # reports the proxy's policy, not the calling shell's.
                "tls": describe_trust_policy(),
                "backend": config.backend,
                # Boot-time proxy mode; `headroom wrap` compares it to the
                # session's requested mode when reusing this proxy.
                "mode": config.mode,
                "optimize": config.optimize,
                "cache": config.cache_enabled,
                "rate_limit": config.rate_limit_enabled,
                "disable_kompress": config.disable_kompress,
                "disable_kompress_fallback": config.disable_kompress_fallback,
                "disable_kompress_anthropic": config.disable_kompress_anthropic,
                "disable_kompress_openai": config.disable_kompress_openai,
                # False when the store was refused, so `wrap --memory` does not
                # take this proxy for one with working memory.
                "memory": config.memory_enabled and not proxy.memory_store_refused,
                "learn": config.traffic_learning_enabled,
                "code_graph": config.code_graph_watcher,
                "anthropic_api_url": config.anthropic_api_url,
                "openai_api_url": config.openai_api_url,
                "gemini_api_url": config.gemini_api_url,
                "cloudcode_api_url": config.cloudcode_api_url,
                "vertex_api_url": config.vertex_api_url,
                "factory_api_url": config.factory_api_url,
                "savings_profile": config.savings_profile,
                # Enabled extension names only (no plugin state): `headroom
                # wrap` carries them over when it has to start a dedicated
                # proxy beside this one, so an enterprise sink is not lost.
                "proxy_extensions": sorted(normalize_names(config.proxy_extensions)),
                "target_ratio": effective_target_ratio,
                "target_savings_percent": (
                    round(max(0.0, min(1.0, 1.0 - float(effective_target_ratio))) * 100, 1)
                    if effective_target_ratio is not None
                    else None
                ),
                "compress_user_messages": bool(
                    profile_kwargs.get("compress_user_messages", config.compress_user_messages)
                ),
                "compress_system_messages": bool(
                    profile_kwargs.get(
                        "compress_system_messages",
                        config.compress_system_messages,
                    )
                ),
                "protect_recent": profile_kwargs.get(
                    "read_protection_window",
                    config.protect_recent,
                ),
                "protect_analysis_context": profile_kwargs.get(
                    "protect_analysis_context",
                    config.protect_analysis_context,
                ),
                "min_tokens_to_crush": profile_kwargs.get(
                    "min_tokens_to_compress",
                    config.min_tokens_to_crush,
                ),
                "exclude_tools": sorted(
                    {
                        *DEFAULT_EXCLUDE_TOOLS,
                        *(config.exclude_tools or ()),
                        *(config.protect_tool_results or ()),
                    }
                ),
                "max_items_after_crush": profile_kwargs.get(
                    "max_items_after_crush",
                    config.max_items_after_crush,
                ),
                "smart_crusher_with_compaction": profile_kwargs.get(
                    "smart_crusher_with_compaction",
                    config.smart_crusher_with_compaction,
                ),
                "force_kompress": bool(profile_kwargs.get("force_kompress", False)),
                "accuracy_guard": config.accuracy_guard,
                # Live (per-request) env knobs the proxy reads after startup.
                # Surfaced so `headroom wrap` can see what a reused proxy is
                # actually using and hot-sync it via /admin/runtime-env.
                "runtime_env": runtime_env.effective_runtime_env(),
                "pid": os.getpid(),
            }
        return payload

    # ---------------------------------------------------------------------------
    # Upstream connectivity check — cached to avoid hammering the upstream on
    # every /readyz poll.  Set HEADROOM_SKIP_UPSTREAM_CHECK=1 to opt out (e.g.
    # in air-gapped or test environments where the upstream isn't reachable at
    # startup time).
    # ---------------------------------------------------------------------------

    _UPSTREAM_CHECK_TTL = 30.0  # seconds
    _upstream_check_cache: dict[str, Any] = {
        "expires_at": 0.0,
        "ok": True,
        "error": None,
        "url": None,
    }
    _upstream_check_lock = asyncio.Lock()

    def _upstream_target_url() -> str:
        """Return the primary upstream base URL to probe."""
        overrides = config.provider_api_overrides
        targets = proxy.provider_runtime.api_targets
        # An OpenAI-compatible gateway may be the only configured upstream.
        if overrides.openai and not overrides.anthropic:
            return targets.openai
        return targets.anthropic

    async def _check_upstream() -> None:
        """Probe the upstream API endpoint and update the cached result.

        Uses a HEAD request (GET if HEAD fails) with a 5-second timeout — just
        enough to verify TLS + TCP reachability without triggering an
        inference call.
        """
        if os.environ.get("HEADROOM_SKIP_UPSTREAM_CHECK", "").strip() == "1":
            # Opt-out: treat upstream as always reachable.
            _upstream_check_cache["ok"] = True
            _upstream_check_cache["error"] = None
            _upstream_check_cache["expires_at"] = time.monotonic() + _UPSTREAM_CHECK_TTL
            return

        now = time.monotonic()
        # Fast-path: return if the cached result is still fresh (no lock needed
        # for a simple float comparison — worst case we re-check twice).
        if now < _upstream_check_cache["expires_at"]:
            return

        # One deadline over the lock wait and the probe: the HEAD's own
        # timeout does not bound httpcore's internal waits, and a probe stuck
        # there would otherwise hold the lock and queue every later /readyz.
        try:
            async with asyncio.timeout(READYZ_UPSTREAM_CHECK_DEADLINE_SECONDS):
                await _probe_upstream_locked()
        except TimeoutError:
            _upstream_check_cache["ok"] = False
            _upstream_check_cache["error"] = (
                f"upstream check did not finish within {READYZ_UPSTREAM_CHECK_DEADLINE_SECONDS:g}s"
            )
            _upstream_check_cache["expires_at"] = time.monotonic() + _UPSTREAM_CHECK_TTL

    async def _probe_upstream_locked() -> None:
        async with _upstream_check_lock:
            # Re-check inside the lock to handle concurrent waiters.
            if time.monotonic() < _upstream_check_cache["expires_at"]:
                return
            url = _upstream_target_url()
            _upstream_check_cache["url"] = redact_url(url, allow_content=False)
            client = proxy.http_client
            if client is None:
                _upstream_check_cache["ok"] = False
                _upstream_check_cache["error"] = "proxy client not initialised"
                _upstream_check_cache["expires_at"] = time.monotonic() + _UPSTREAM_CHECK_TTL
                return
            probe_token = _in_readiness_probe.set(True)
            # Some TLS-inspecting proxies (Zscaler) drop HEAD while passing
            # GET, so a failed HEAD falls back to GET before calling the
            # upstream unreachable. Errors carry only the exception type:
            # their messages can echo the upstream URL and its credentials.
            failures: list[str] = []

            async def _get_headers_only(target: str, *, timeout: float) -> None:
                # Status and headers prove reachability; leave the body unread
                # so a slow or broken body cannot fail the probe.
                async with client.stream("GET", target, timeout=timeout):
                    pass

            try:
                for method, probe in (("HEAD", client.head), ("GET", _get_headers_only)):
                    try:
                        # Any HTTP response (even 4xx/5xx) means TLS+TCP worked.
                        await probe(url, timeout=5.0)
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"{method} {type(exc).__name__}")
                        continue
                    break
            finally:
                _in_readiness_probe.reset(probe_token)
            reachable = len(failures) < 2
            _upstream_check_cache["ok"] = reachable
            _upstream_check_cache["error"] = None if reachable else "; ".join(failures)
            _upstream_check_cache["expires_at"] = time.monotonic() + _UPSTREAM_CHECK_TTL

    # CORS: no cross-origin reads by default. A page on another loopback port
    # is still a different origin (dev server, Jupyter, local app), and the
    # same-origin dashboard does not need CORS. Set HEADROOM_CORS_ORIGINS
    # (comma-separated) to permit explicit cross-origin pages for Docker or
    # remote-dashboard deployments; "*" restores the old wildcard read policy
    # if the operator accepts the risk.
    _cors_origins_env = os.environ.get("HEADROOM_CORS_ORIGINS", "").strip()
    _cors_allow_origins = (
        [o.strip() for o in _cors_origins_env.split(",") if o.strip()] if _cors_origins_env else []
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_allow_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Authorization", "X-Headroom-Proxy-Token"],
    )

    # X-Headroom-Stack: SDK adapters (TS openai/anthropic/etc.) tag their
    # requests so telemetry can segment by integration surface. Registered
    # before extension middleware so any extension-level auth/guards run
    # outermost and we don't count requests they reject.
    @app.middleware("http")
    async def _record_headroom_stack(request, call_next):
        started = time.perf_counter()
        inbound_id = f"inbound-{time.time_ns()}"
        # Project attribution: an explicit X-Headroom-Project header wins
        # (claude/codex wraps); otherwise a /p/<name> base-URL prefix (aider,
        # Copilot BYOK, Cursor — clients that cannot send custom headers).
        # The prefix strip mutates the scope, so it must happen before
        # request.url is first accessed (Starlette caches the URL).
        prefix_project = strip_project_path_prefix(request.scope)
        path = request.url.path
        method = request.method
        query = request.url.query
        headers = dict(request.headers.items())
        set_current_project(classify_project(headers) or prefix_project)
        # Non-None only if a live wrap session registered this exact token
        # (workspace_registry.py) -- the caller-supplied x-headroom-cwd
        # header is never itself sufficient authority.
        set_registered_cwd(
            resolve_registered_cwd(config.port, headers.get("x-headroom-session-token"))
        )
        # Upstream-name lookups are limited per client network, so one caller
        # cannot take the resolver capacity every other caller needs.
        bind_upstream_client(upstream_client_key(resolve_client_ip(request)))
        # Path-based Codex identification: stamp X-Client: codex on the
        # Responses endpoint for callers that don't otherwise classify (e.g.
        # Codex Desktop, whose User-Agent isn't a known codex UA). Without it
        # the backend refuses oversized
        # requests with a 413 on a compression timeout, which Codex treats as a
        # hard connection failure. Mutating scope["headers"] before call_next
        # makes every downstream classify_client(headers) read "codex".
        if should_stamp_codex_client(path, headers):
            request.scope["headroom_codex_client_stamped"] = True
            request.scope["headers"].append((b"x-client", b"codex"))
        client = getattr(request, "client", None)
        client_addr = ""
        if client is not None:
            client_host = getattr(client, "host", None)
            client_port = getattr(client, "port", None)
            client_addr = f"{client_host}:{client_port}" if client_port else str(client_host)
        try:
            proxy.metrics.record_inbound_request(method=method, path=path)
        except Exception:
            logger.debug("record_inbound_request failed", exc_info=True)
        try:
            from headroom.proxy.loggable_headers import loggable_headers

            safe_headers = loggable_headers(headers)
        except Exception:
            safe_headers = {"redaction_error": True}
        # A desktop or orchestrator polls these every few seconds; at INFO they
        # filled half of an idle proxy log and cut a busy one's history to hours.
        line_level = (
            logging.DEBUG if method == "GET" and path in _HEALTH_PROBE_PATHS else logging.INFO
        )
        logger.log(
            line_level,
            "event=proxy_inbound_request id=%s method=%s path=%s query=%s client=%s "
            "content_length=%s headers=%s",
            inbound_id,
            method,
            path,
            redact_query_string_for_log(query),
            client_addr,
            request.headers.get("content-length", ""),
            json.dumps(safe_headers, ensure_ascii=False, default=str),
        )
        if request.url.path.startswith("/v1/"):
            stack = request.headers.get("x-headroom-stack")
            if stack:
                try:
                    proxy.metrics.record_stack(stack)
                except Exception:
                    logger.debug("record_stack failed", exc_info=True)
        if method == "POST":
            # The harness's own release, for the anonymous beacon. Every route,
            # not only /v1/: Gemini, Bedrock and ChatGPT-auth Codex live
            # elsewhere. Only the middleware sees the User-Agent; nothing but a
            # known harness name and a numeric version leaves this call.
            try:
                harness = client_version_from_user_agent(headers.get("user-agent", ""))
                if harness:
                    record_client_version(*harness)
            except Exception:
                logger.debug("record_client_version failed", exc_info=True)
            # Which conversation the harness says this request belongs to, so
            # the beacon can count a sub-agent's turns apart from the main
            # conversation's. Kept in this process; neither id is sent.
            record_request_agent(
                headers.get("x-claude-code-session-id"), headers.get("x-claude-code-agent-id")
            )
            # Login or API key, per harness, for the same beacon. Only the
            # kind leaves this call, never any part of the credential. `headers`
            # was copied before the Codex stamp above, so apply the stamp here:
            # the harness row must be the one the handlers will see.
            try:
                client_headers = (
                    {**headers, "x-client": "codex"}
                    if request.scope.get("headroom_codex_client_stamped")
                    else headers
                )
                record_credential(classify_client(client_headers), classify_credential(headers))
            except Exception:
                logger.debug("record_credential failed", exc_info=True)
        try:
            response = await call_next(request)
        except asyncio.CancelledError:
            try:
                proxy.metrics.record_inbound_aborted(reason="cancelled")
            except Exception:
                logger.debug("record_inbound_aborted failed", exc_info=True)
            logger.info(
                "event=proxy_inbound_request_aborted id=%s method=%s path=%s reason=cancelled "
                "duration_ms=%.2f",
                inbound_id,
                method,
                path,
                (time.perf_counter() - started) * 1000.0,
            )
            raise
        except Exception as exc:
            try:
                proxy.metrics.record_inbound_aborted(reason=type(exc).__name__)
            except Exception:
                logger.debug("record_inbound_aborted failed", exc_info=True)
            logger.error(
                "event=proxy_inbound_request_aborted id=%s method=%s path=%s reason=%s "
                "duration_ms=%.2f",
                inbound_id,
                method,
                path,
                type(exc).__name__,
                (time.perf_counter() - started) * 1000.0,
                exc_info=True,
            )
            raise
        try:
            proxy.metrics.record_inbound_response(status_code=response.status_code)
        except Exception:
            logger.debug("record_inbound_response failed", exc_info=True)
        logger.log(
            line_level,
            "event=proxy_inbound_response id=%s method=%s path=%s status=%s "
            "duration_ms=%.2f response_content_length=%s",
            inbound_id,
            method,
            path,
            response.status_code,
            (time.perf_counter() - started) * 1000.0,
            response.headers.get("content-length", ""),
        )
        return response

    # ── Security gate (outermost of the HTTP middlewares) ─────────────────
    # Three concerns, kept together because they all wrap every inbound HTTP
    # request: optional inbound auth on the data plane, response security
    # headers, and an audit trail for state-mutating admin endpoints.
    # WebSocket handshakes are covered separately — see the
    # WebSocketAuthMiddleware registration just below this block.
    #
    # Ordering contract. Starlette's ``add_middleware`` prepends, so the LAST
    # layer registered is the OUTERMOST at request time. Everything below is
    # therefore registered inner-to-outer, and the order is load-bearing:
    #
    #   1. third-party extensions (``install_all``)   — innermost of the three
    #   2. RequestBodyLimitMiddleware                 — bounds bodies before
    #                                                    any extension buffers one
    #   3. _security_gate + WebSocketAuthMiddleware   — outermost: auth first
    #
    # Extensions used to install *after* the gate, which made their middleware
    # the outermost layer: an extension that answered a request itself, or
    # buffered its body, or rewrote ``Authorization``, did so before the proxy
    # token was ever checked. ``tests/test_proxy_extension_ordering.py`` pins
    # the order; ``extensions.py`` documents it for extension authors.
    _proxy_token = config.proxy_token or os.environ.get("HEADROOM_PROXY_TOKEN") or None
    # Pre-encode once for constant-time comparison (compare_digest on str raises
    # TypeError for non-ASCII input, which would turn a 401 into a 500).
    _proxy_token_bytes = _proxy_token.encode("utf-8") if _proxy_token else b""
    # What the Rust front sends for a caller it authenticated with this token.
    _front_relay_proof = front_relay_proof(_proxy_token).encode("ascii") if _proxy_token else b""
    # Health/readiness probes must stay reachable without a token so
    # orchestrators can check a container that binds non-loopback.
    #
    # The exemption covers only GET, and only paths with a GET handler below.
    # Anything else on these paths falls through to the catch-all passthrough
    # relay (FastAPI's @app.get does not register HEAD), so exempting it would
    # let an unauthenticated caller relay arbitrary requests upstream.
    _AUTH_EXEMPT_PATHS = _HEALTH_PROBE_PATHS

    # A non-loopback bind with no token is the exact shape (``--host 0.0.0.0``
    # from any launcher) that exposes the unauthenticated /v1/* relay to the
    # surrounding network. It used to be a warning; it is now refused unless
    # the operator acknowledges it explicitly (see bind_policy.py). Enforced
    # here, not only in run_server, so programmatic embeddings and the
    # multi-worker factory get the same guarantee.
    from headroom.proxy.bind_policy import enforce_bind_policy

    _bind_decision = enforce_bind_policy(getattr(config, "host", None), _proxy_token)
    # Whether a caller from the container bridge gateway may be taken for the
    # host on the loopback-or-gateway routes (/debug/memory, /v1/compress,
    # /v1/usage). The gateway address alone cannot tell the host from a peer
    # container (#4794): trust it only when the gate makes every non-loopback
    # caller present the token, or the operator acknowledged the open bind,
    # which is documented to mean a publication on host loopback only.
    app.state.container_gateway_vouched = bool(_proxy_token) or _bind_decision.acknowledged

    def _apply_security_headers(response) -> None:
        # setdefault: never clobber a header an upstream/handler already set.
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )

    # Third-party proxy extensions (Enterprise, custom plugins). Discovered via
    # the `headroom.proxy_extension` entry-point group, but **opt-in only**:
    # only names listed in config.proxy_extensions (CLI: --proxy-extension,
    # env: HEADROOM_PROXY_EXTENSIONS) actually get installed. Discovery alone
    # never runs third-party code. An extension that raises from its install()
    # disables *itself*: `install_all` logs it, prints a SKIPPED line to stderr
    # and the proxy keeps serving without that extension (extensions.py).
    # One bad plugin must not brick the proxy. Note the consequence: a plugin
    # whose licence gate raises is absent, not fatal — the feature fails closed,
    # the process does not.
    #
    # The exception is an extension that marks its install() `fail_closed`
    # (e.g. one that mints the upstream credential): running without it would
    # relay the client's own Authorization upstream, so `install_all` re-raises
    # and create_app fails instead of serving mis-authenticated. See #4737.
    #
    # Installed HERE, before the body limit and the security gate are
    # registered, so any middleware an extension adds sits INSIDE both (see the
    # ordering contract above). Routes an extension registers are unaffected
    # by position. ``_proxy_token`` was read above, before extensions ran, so
    # an extension cannot change which credential the gate enforces.
    from headroom.proxy.extensions import install_all as _install_extensions

    _install_extensions(app, config, enabled=getattr(config, "proxy_extensions", None))

    # Body ceiling for everything inside it (extensions and handlers alike).
    # The handlers keep their own streaming check — this layer exists so that
    # an extension middleware reading the body is bounded too, and so a
    # declared oversize Content-Length is refused before any body is read.
    app.add_middleware(RequestBodyLimitMiddleware)

    # Delegates so the HTTP gate and WebSocketAuthMiddleware read a credential
    # by exactly one rule; they guard the same token on two transports.
    _extract_proxy_token = read_proxy_token

    @app.middleware("http")
    async def _security_gate(request, call_next):
        # 0) Browser provenance. Runs before the token check because loopback
        #    callers skip that check, and a page in the user's browser reaches
        #    the proxy as a loopback caller.
        client = getattr(request, "client", None)
        client_host = getattr(client, "host", None) if client is not None else None
        # Relayed by the Rust front for a caller that presented this token there.
        front_relay = _is_front_relay(request.headers, _front_relay_proof)
        # With no token here there is nothing to prove: a token-less front
        # (acknowledged open bind) relays its remote callers under its relay
        # Host without a proof. They pass as remote, unauthenticated callers,
        # never as local ones. The front itself refuses rebound loopback Hosts.
        unproven_relay = not _proxy_token and _host_header_key(
            request.headers.get("host") or ""
        ) == (_FRONT_RELAY_HOST, None)
        # Health probes answer every caller, as the token check below lets
        # them: the Rust front relays a remote monitor's probe without a proof.
        health_probe = request.method == "GET" and request.url.path in _AUTH_EXEMPT_PATHS
        refused_host = (
            None
            if front_relay or unproven_relay or health_probe
            else _refused_loopback_host(request)
        )
        if refused_host is not None:
            logger.warning(
                "event=proxy_loopback_host_rejected method=%s path=%s host=%s",
                request.method,
                _auth_rejection_path(request.url.path),
                safe_id(refused_host),
            )
            rejection = JSONResponse(
                status_code=403,
                content={
                    "error": "request to a loopback listener under a non-local Host rejected",
                    "hint": (
                        f"if {safe_id(refused_host)} is a name you use for this proxy (a "
                        "reverse proxy on this host, a hosts-file alias), add its origin "
                        "to HEADROOM_WS_ORIGINS"
                    ),
                },
            )
            _apply_security_headers(rejection)
            return rejection
        if _is_refused_browser_request(request):
            logger.warning(
                "event=proxy_browser_origin_rejected method=%s path=%s origin=%s",
                request.method,
                _auth_rejection_path(request.url.path),
                _auth_rejection_path(request.headers.get("origin") or "-"),
            )
            rejection = JSONResponse(
                status_code=403,
                content={
                    "error": "cross-origin request rejected",
                    "hint": "add this page's origin to HEADROOM_WS_ORIGINS to allow it",
                },
            )
            _apply_security_headers(rejection)
            return rejection

        # 1) Optional inbound auth. When a token is configured, require it on
        #    non-loopback requests; loopback callers and health probes are
        #    exempt. Loopback is the same trust boundary the admin/debug
        #    endpoints already use (see loopback_guard).
        if _proxy_token:
            path = request.url.path
            # Anthropic SDK clients (Claude Code among them) probe reachability
            # with an unauthenticated GET/HEAD /api/hello that never carries
            # custom headers, so it cannot hold the proxy token. Let it past
            # the token check, marked so its passthrough route answers it
            # locally and empty instead of relaying an anonymous request
            # upstream. It still runs through extension middleware, which sits
            # inside this gate and may refuse it. The path is matched as
            # routed: a /p/<project> prefix is only stripped further in.
            hello_probe = (
                request.method in ("GET", "HEAD") and split_project_path(path)[1] == "/api/hello"
            )
            if hello_probe:
                request.state.headroom_local_hello_probe = True
            # A preflight announces the token header but never carries it, so
            # demanding it here would stop the browser from sending the request
            # that does. Host and Origin were checked above.
            exempt = (
                hello_probe
                or (request.method == "GET" and path in _AUTH_EXEMPT_PATHS)
                or _is_cors_preflight(request)
            )
            # Gateway service authentication is mandatory even for a co-located
            # gateway. Other loopback endpoints retain their usual policy.
            gateway_path = split_project_path(path)[1]
            gateway_auth = proxy.gateway_retrieval is not None and (
                gateway_path in ("/v1/compress", "/v1/usage") or gateway_path.startswith("/v1/ccr/")
            )
            if front_relay:
                request.state.proxy_authenticated = True
            elif not exempt and (gateway_auth or not _request_loopback_trusted(request)):
                provided = _extract_proxy_token(request.headers)
                if provided is None or not hmac.compare_digest(
                    provided.encode("utf-8", "replace"), _proxy_token_bytes
                ):
                    user_agent, forwarded_for = _auth_rejection_context(request.headers)
                    logger.warning(
                        "event=proxy_auth_rejected method=%s path=%s client=%s reason=%s "
                        "ua=%s xff=%s",
                        request.method,
                        _auth_rejection_path(path),
                        client_host,
                        "missing_token" if provided is None else "bad_token",
                        user_agent,
                        forwarded_for,
                    )
                    rejection = JSONResponse(status_code=401, content={"error": "unauthorized"})
                    _apply_security_headers(rejection)
                    return rejection
                # The caller proved it holds the proxy token. The rate limiter
                # keys authenticated callers per credential and everyone else
                # per peer (headroom/proxy/rate_limit_identity.py).
                request.state.proxy_authenticated = True

        # The credential has done its job; take it off the request so no handler
        # can forward it upstream. Runs on the exempt paths too, since a loopback
        # caller's token is no more the provider's business than a remote one's.
        scrub_proxy_token_headers(request.scope, _proxy_token_bytes)
        response = await call_next(request)
        _apply_security_headers(response)

        # 2) Audit trail for admin / state-mutating endpoints.
        try:
            if is_auditable_path(request.url.path):
                record_admin_action(
                    request=request,
                    action="admin_request",
                    status_code=response.status_code,
                )
        except Exception as exc:
            logger.warning(
                "Admin audit record not written for %s %s (%s); this request is missing "
                "from the headroom.audit trail. Please report this as a bug.",
                request.method,
                safe_id(request.url.path),
                describe_exception(exc),
            )
        return response

    # The gate above is http-only (BaseHTTPMiddleware ignores every other
    # scope), so the same token rule is applied to the `websocket` scope here.
    # Added after it, which makes it the outermost layer — an unauthenticated
    # handshake is refused before any project-prefix or routing work happens.
    app.add_middleware(WebSocketAuthMiddleware, proxy_token=_proxy_token)

    # Health & Metrics
    @app.get("/livez")
    async def livez():
        callback_state = _loop_callback_payload()
        healthy = callback_state["status"] == "healthy"
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={
                "service": "headroom-proxy",
                "status": "healthy" if healthy else "unhealthy",
                "alive": healthy,
                "version": __version__,
                "timestamp": _iso_utc_now(),
                "uptime_seconds": _uptime_seconds(),
                "loop_health": callback_state,
            },
        )

    @app.get("/readyz")
    async def readyz():
        await _check_upstream()
        payload = _health_payload(include_config=False)
        return JSONResponse(status_code=200 if payload["ready"] else 503, content=payload)

    @app.get("/health")
    async def health(request: Request):
        await _check_upstream()
        # /health echoes upstream API URLs + backend config (the `config`
        # block). That is operational detail an external scanner should not
        # see, so include it only for loopback callers; network callers get the
        # same body as /readyz (status + checks, no config). /livez and /readyz
        # remain the unauthenticated probes for orchestration health.
        payload = _health_payload(include_config=_request_is_loopback(request))
        return JSONResponse(status_code=200, content=payload)

    # Loopback-only debug introspection (Unit 5). A remote IP gets 404 —
    # debug endpoints are invisible to external scanners.
    from headroom.proxy.debug_introspection import (
        collect_tasks as _collect_tasks,
    )
    from headroom.proxy.loopback_guard import (
        is_container_host_gateway,
    )
    from headroom.proxy.loopback_guard import (
        require_loopback as _require_loopback,
    )
    from headroom.proxy.loopback_guard import (
        require_loopback_or_container_gateway as _require_loopback_or_container_gateway,
    )
    from headroom.proxy.loopback_guard import (
        require_same_origin as _require_same_origin,
    )

    def _require_loopback_or_trusted_dashboard_client(request: Request) -> None:
        """Allow loopback callers, or gateway-forwarded dashboard clients.

        Mirrors the trust chain already used by /stats and /stats-lifetime
        (see _request_can_view_dashboard_metadata) so the settings UI works
        the same way behind a reverse-proxy/gateway (issue #2466).
        """
        if not _request_can_view_dashboard_metadata(request, trusted_dashboard_client_cidrs):
            raise HTTPException(status_code=404)

    def _require_loopback_or_trusted_dashboard_client_for_write(request: Request) -> None:
        """Like the read guard, but a trusted-gateway peer is not loopback.

        The gateway-CIDR equivalence exists for read-only dashboard views; it
        must not confer settings writes (nor /settings/apply's restart).
        """
        if not _request_can_view_dashboard_metadata(
            request, trusted_dashboard_client_cidrs, allow_gateway_peer=False
        ):
            raise HTTPException(status_code=404)

    def _authenticated_at_gate(request: Request) -> bool:
        """True when the security gate verified this request's proxy token.

        The gate marks exactly the requests whose token it compared
        (``request.state.proxy_authenticated``); a caller it exempted as local
        has proven nothing and must still pass the loopback (peer + Host) check.
        """
        return getattr(request.state, "proxy_authenticated", False) is True

    def _is_host_of_loopback_published_container(request: Request) -> bool:
        """True for the host's own dashboard reaching a loopback-published container.

        Docker relays a ``127.0.0.1:<port>`` publication into the container from
        the bridge gateway, so the host browser's TCP peer is that gateway, not
        127.0.0.1. The shipped launchers acknowledge their token-less 0.0.0.0
        bind only together with that loopback publication, so under the
        acknowledgement the gateway peer can only be a process on the host.
        Matches the exact TCP peer (never a forwarded header, never another
        container on the bridge) and keeps the loopback Host check.
        """
        if not (_bind_decision.open_bind and _bind_decision.acknowledged):
            return False
        client = getattr(request, "client", None)
        peer = getattr(client, "host", None) if client is not None else None
        return is_container_host_gateway(peer) and is_loopback_host_header(
            request.headers.get("host")
        )

    def _require_operator_read_client(request: Request) -> None:
        """Gate the read-only operator routes (history, quota, subscription window).

        A token-authenticated operator on a public bind is entitled to them, as
        is the host of a loopback-published container. Everyone else falls back
        to the /settings* trust chain: loopback, or a trusted dashboard client
        behind a gateway. Settings *writes* deliberately do not get either
        short-cut.
        """
        if _authenticated_at_gate(request) or _is_host_of_loopback_published_container(request):
            return
        _require_loopback_or_trusted_dashboard_client(request)

    def _require_metrics_scrape_client(request: Request) -> None:
        """Gate ``/metrics`` for scrapers without demanding a dashboard's browser shape.

        ``/metrics`` is a Prometheus target, so unlike the dashboard routes it
        cannot require an IP-literal ``Host`` header. Allowed callers:

        * a non-loopback caller that authenticated at the security gate;
        * loopback (peer *and* Host header, the usual two gates);
        * a connecting peer inside ``HEADROOM_PROXY_TRUSTED_GATEWAY_CIDRS``
          (whatever it forwards), or a resolved client inside the
          dashboard-client CIDRs, provided any browser provenance it carries
          is same-origin (a scraper sends neither Origin nor Referer).

        Everyone else gets the same 404 the other operator routes return.
        """
        if _authenticated_at_gate(request):
            return
        if _request_is_loopback(request):
            return
        from headroom.proxy.forwarded_headers import (
            load_trusted_gateway_cidrs,
            peer_is_trusted_gateway,
            resolve_client_ip,
        )

        # Gateway CIDRs describe the TCP peer itself, never a forwarded address;
        # only the dashboard-client CIDRs apply to the resolved client.
        client = getattr(request, "client", None)
        peer = getattr(client, "host", None) if client is not None else None
        if peer_is_trusted_gateway(peer, load_trusted_gateway_cidrs()) or peer_is_trusted_gateway(
            resolve_client_ip(request), trusted_dashboard_client_cidrs
        ):
            host_header = request.headers.get("host")
            if host_header and _request_has_same_origin_or_no_provenance(request, host_header):
                return
        raise HTTPException(status_code=404)

    def _require_same_origin_or_trusted_dashboard_client(request: Request) -> None:
        """Same-origin CSRF guard for settings writes, trusted-dashboard aware.

        ``require_same_origin`` compares ``Origin`` against the request's own
        scheme and Host (loopback callers keep that exact-origin check). For
        non-loopback callers, accept an ``Origin`` that matches this request's
        own Host header, provided the caller is already an IP-literal-Host,
        CIDR-trusted dashboard client (issue #2466).
        """
        if not _request_is_loopback(request, allow_gateway_peer=False):
            origin = request.headers.get("origin")
            host_header = request.headers.get("host")
            if (
                origin
                and origin != "null"
                and host_header
                and _request_has_same_origin_or_no_provenance(request, host_header)
                and _request_can_view_dashboard_metadata(
                    request, trusted_dashboard_client_cidrs, allow_gateway_peer=False
                )
            ):
                return
        _require_same_origin(request)

    @app.get("/admin/upstream", dependencies=[Depends(_require_loopback)])
    async def get_upstream():
        """Current Anthropic upstream + cc-switch reconciler state (loopback-only).

        Read-only. The upstream is mutated only via the in-process cc-switch
        reconciler (driven by ~/.claude/settings.json) — there is deliberately
        no HTTP write route, so a local process cannot redirect credential-
        bearing traffic to an arbitrary URL through this surface.
        """
        return {
            "anthropic": HeadroomProxy.ANTHROPIC_API_URL,
            "cc_switch_reconcile": _cc_reconciler is not None,
            "captured_upstream": getattr(_cc_reconciler, "current_upstream", None),
        }

    @app.get("/debug/tasks", dependencies=[Depends(_require_loopback)])
    async def debug_tasks(stack: bool = False):
        """Enumerate running asyncio tasks.

        Default is cheap — ``stack_depth`` is ``null`` in every entry so
        a storm snapshot does not walk 50+ coroutine frames synchronously.
        Pass ``?stack=true`` to compute ``stack_depth`` for each task
        (useful for single-shot human debugging).
        """
        ws_registry = getattr(proxy, "ws_sessions", None)
        return JSONResponse(
            status_code=200,
            content=_collect_tasks(ws_registry, with_stack_depth=stack),
        )

    @app.get("/debug/ws-sessions", dependencies=[Depends(_require_loopback)])
    async def debug_ws_sessions():
        ws_registry = getattr(proxy, "ws_sessions", None)
        snapshot = ws_registry.snapshot() if ws_registry is not None else []
        return JSONResponse(status_code=200, content=snapshot)

    @app.get("/debug/warmup", dependencies=[Depends(_require_loopback)])
    async def debug_warmup():
        # Promote a deferred Kompress slot from live runtime state before we
        # serialize. Without this the registry keeps reporting the startup
        # snapshot (``status: null`` / ``source_status: deferred``) forever,
        # even while the model is loaded and compressing, unless somebody
        # happens to hit /health or /readyz first. Same read-only
        # reconciliation those endpoints run (issue #2624).
        _reconcile_kompress_health()
        warmup_registry = getattr(proxy, "warmup", None)
        payload = warmup_registry.to_dict() if warmup_registry is not None else {}
        payload["runtime"] = _runtime_payload()
        return JSONResponse(status_code=200, content=payload)

    _MAX_RUNTIME_ENV_BODY_BYTES = 64 * 1024

    @app.post(
        "/admin/runtime-env",
        dependencies=[Depends(_require_loopback), Depends(_require_same_origin)],
    )
    async def admin_runtime_env(request: Request):
        """Hot-reload live env knobs (the output-shaper family, the ast-grep
        read threshold) without restarting the proxy.

        Live knobs are read from the proxy's *process* environment, so a proxy
        that ``headroom wrap`` reused — rather than started — never sees values
        a user exported afterwards. Instead of a disruptive restart (cold ML
        load, dropped requests, lost caches), ``wrap`` POSTs the values here and
        the proxy applies them in memory, effective on the next request.

        Loopback-only. The body is a flat ``{ENV_NAME: "value"}`` map; unknown
        keys and non-string values are ignored. Returns what was applied plus
        the resulting live config. Last writer wins in a single-worker proxy;
        multi-worker proxies reject the update because overrides are process-local.
        """
        body_bytes = bytearray()
        async for chunk in request.stream():
            body_bytes.extend(chunk)
            if len(body_bytes) > _MAX_RUNTIME_ENV_BODY_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"error": "request body too large"},
                )
        try:
            body = json.loads(bytes(body_bytes))
        except (ValueError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content={"error": "expected a JSON object of {ENV_NAME: value}"},
            )
        if proxy.config.worker_processes > 1:
            return JSONResponse(
                status_code=409,
                content={
                    "error": (
                        "runtime environment hot reload is unavailable with multiple "
                        "worker processes; restart the proxy with the desired environment"
                    ),
                    "worker_processes": proxy.config.worker_processes,
                },
            )
        applied = runtime_env.set_overrides(body)
        rollout_aliases = {
            key: value for key, value in applied.items() if key == "HEADROOM_OUTPUT_SHAPER"
        }
        if rollout_aliases:
            assert proxy.config.rollout is not None
            proxy.config.rollout = proxy.config.rollout.with_legacy_env(rollout_aliases)
            async with _stats_snapshot_lock:
                _stats_snapshot["value"] = None
                _stats_snapshot["expires_at"] = 0.0
        if applied:
            logger.info("runtime-env hot-reload applied: %s", sorted(applied))
            # Record which runtime-env keys changed (the "what" of a config
            # change) in addition to the generic admin-request audit emitted by
            # the security middleware. Values are intentionally omitted — keys
            # alone avoid logging any secret values that were set.
            record_admin_action(
                request=request,
                action="runtime_env_update",
                status_code=200,
                details={"changed_keys": sorted(applied)},
            )
        return JSONResponse(
            status_code=200,
            content={
                "applied": applied,
                "runtime_env": runtime_env.effective_runtime_env(),
                "rollout": proxy.config.rollout.to_dict() if proxy.config.rollout else None,
            },
        )

    # Vendored dashboard JS (tailwind/alpine). Mounted before
    # register_provider_routes' catch-all so it is not tunneled upstream.
    from starlette.staticfiles import StaticFiles

    from headroom.dashboard import STATIC_DIR, register_static_mime_types

    # A host whose mime database maps .js to text/plain (stale Windows registry
    # entry, minimal container image) would otherwise have these served as plain
    # text, which the nosniff header above then blocks in the browser (#3179).
    register_static_mime_types()

    # check_dir=False keeps a missing assets directory from aborting proxy
    # startup: the dashboard JS 404s, but proxying itself still works.
    @app.get("/dashboard/static", include_in_schema=False)
    @app.get("/dashboard/static/", include_in_schema=False)
    async def dashboard_static_directory():
        """Keep the static directory boundary out of upstream passthrough."""
        return PlainTextResponse("Not Found", status_code=404)

    app.mount(
        "/dashboard/static",
        StaticFiles(directory=STATIC_DIR, check_dir=False),
        name="dashboard-static",
    )

    # The read-only telemetry routes below carry operator data (model/project/
    # session labels, spend history, subscription utilisation, provider quota)
    # and were served to any network caller. They now answer token-authenticated
    # operators, loopback, or a trusted dashboard client behind a gateway; other
    # network callers get 404. The dashboard shell itself is a static template
    # (like its /dashboard/static assets) and stays reachable, so a container
    # published on host loopback, whose peer is the bridge gateway, still loads.
    _dashboard_gate = [Depends(_require_operator_read_client)]

    # Effective licence state of THIS proxy, resolved once: an explicit
    # ProxyConfig.license_key, else HEADROOM_LICENSE or its deprecated alias.
    from headroom.license_env import resolve_license_token

    _dashboard_licensed = bool(config.license_key) or bool(resolve_license_token())

    @app.get("/dashboard", response_class=HTMLResponse)
    @app.get("/dashboard/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard():
        """Serve the Headroom dashboard UI."""
        return get_dashboard_html(licensed=_dashboard_licensed)

    # --- Dashboard settings API (loopback-gated, registry-validated) ---------
    # Read/write the curated HEADROOM_* knobs the settings GUI manages. Writes
    # reuse the same loopback guard as the /admin and /debug endpoints and only
    # ever touch keys in the settings_store registry allowlist. All curated
    # knobs are startup-captured, so a write always requires a restart to apply
    # (Phase 3's /settings/apply drives that).
    from headroom import settings_store

    @app.get(
        "/settings/schema", dependencies=[Depends(_require_loopback_or_trusted_dashboard_client)]
    )
    async def settings_schema(_request: Request):
        """Registry + grouped fields + effective values for the settings form."""
        from headroom.presets import preset_set_env_keys

        # Values the profile or the preset generated are not operator exports,
        # so they stay editable. Workers inherit the preset's record.
        schema = settings_store.to_schema(
            runtime_values=_settings_runtime_values(config),
            env_override_exclusions=config.profile_seeded_env_keys | preset_set_env_keys(),
        )
        # Tell the UI whether this is a supervised (docker/service) install, where
        # manifest-baked knobs (HEADROOM_PORT/HEADROOM_HOST) are owned by the
        # install manifest and must be rendered read-only. Foreground proxies
        # can edit everything. Fail-open to "not supervised".
        try:
            from headroom.install import runtime as install_runtime

            _manifest, mode = install_runtime.detect_current_deployment()
            schema["supervised"] = mode != "foreground"
        except Exception:  # noqa: BLE001 — schema must render even if detection fails
            schema["supervised"] = False
        from headroom.proxy.orphan_watchdog import orphan_watchdog_enabled

        schema["wrap_owned"] = orphan_watchdog_enabled()
        return JSONResponse(status_code=200, content=schema)

    def _supervised_settings_rejection(values: dict[str, Any]) -> JSONResponse | None:
        """Reject persisting listener settings unsupported on supervised or wrap-owned proxies."""
        from headroom.proxy.orphan_watchdog import orphan_watchdog_enabled

        try:
            from headroom.install import runtime as install_runtime

            _manifest, mode = install_runtime.detect_current_deployment()
        # Fail open like settings_schema.
        except Exception:  # noqa: BLE001
            mode = "foreground"
        if mode != "foreground":
            errs = settings_store.supervised_unsupported_errors(values)
        elif orphan_watchdog_enabled():
            errs = settings_store.supervised_unsupported_errors(
                values,
                reason=(
                    "Unix domain sockets are unsupported on wrap-owned proxies "
                    "(headroom wrap always binds a TCP --port)."
                ),
            )
        else:
            return None
        if not errs:
            return None
        return JSONResponse(
            status_code=422,
            content={"error": "invalid settings value(s)", "field_errors": errs},
        )

    @app.get("/settings", dependencies=[Depends(_require_loopback_or_trusted_dashboard_client)])
    async def settings_get(_request: Request):
        """Return stored (file) values only; secret fields masked."""
        return JSONResponse(status_code=200, content=settings_store.stored_values())

    @app.post(
        "/settings",
        dependencies=[
            Depends(_require_loopback_or_trusted_dashboard_client_for_write),
            Depends(_require_same_origin_or_trusted_dashboard_client),
        ],
    )
    async def settings_post(request: Request):
        """Persist settings. Unknown key -> 400; bad type/enum/range -> 422.

        Loopback-only (mutates process configuration; treated as an admin
        action). The audit log records which keys changed — never their values,
        so no secret is leaked.
        """
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        if not isinstance(body, dict) or not isinstance(body.get("values"), dict):
            return JSONResponse(
                status_code=400,
                content={"error": "expected a JSON object with a `values` object"},
            )
        values = body["values"]
        rejected = _supervised_settings_rejection(values)
        if rejected is not None:
            return rejected
        before = settings_store.load()
        try:
            settings_store.save(values)
        except settings_store.SettingsValidationError as exc:
            if exc.unknown_keys:
                return JSONResponse(
                    status_code=400,
                    content={"error": "unknown settings key(s)", "unknown_keys": exc.unknown_keys},
                )
            return JSONResponse(
                status_code=422,
                content={"error": "invalid settings value(s)", "field_errors": exc.field_errors},
            )
        after = settings_store.load()
        changed_keys = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        record_admin_action(
            request=request,
            action="settings_update",
            status_code=200,
            details={"changed_keys": changed_keys},
        )
        return JSONResponse(
            status_code=200,
            content={"ok": True, "needs_restart": bool(changed_keys), "changed_keys": changed_keys},
        )

    @app.post(
        "/settings/apply",
        dependencies=[
            Depends(_require_loopback_or_trusted_dashboard_client_for_write),
            Depends(_require_same_origin_or_trusted_dashboard_client),
        ],
    )
    async def settings_apply(request: Request):
        """Persist settings (optional body) then restart the proxy to apply them.

        Loopback-only. Service deployments self-restart (one-click): we flush a
        202 BEFORE the detached restarter tears this process down, and the UI
        polls /health to detect the proxy returning. Docker deployments cannot
        self-restart (no docker socket in-container), so we surface the host
        command instead. Foreground `headroom proxy` returns a manual-restart
        instruction. /health is the single source of truth for "proxy is back".
        """
        from starlette.background import BackgroundTask

        from headroom.install import runtime as install_runtime

        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            body = None
        # `values` is optional — the UI may have already saved via POST /settings.
        # When present, persist it under the same validation contract.
        if isinstance(body, dict) and isinstance(body.get("values"), dict):
            rejected = _supervised_settings_rejection(body["values"])
            if rejected is not None:
                return rejected
            try:
                settings_store.save(body["values"])
            except settings_store.SettingsValidationError as exc:
                if exc.unknown_keys:
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": "unknown settings key(s)",
                            "unknown_keys": exc.unknown_keys,
                        },
                    )
                return JSONResponse(
                    status_code=422,
                    content={
                        "error": "invalid settings value(s)",
                        "field_errors": exc.field_errors,
                    },
                )
        _manifest, mode = install_runtime.detect_current_deployment()
        record_admin_action(
            request=request,
            action="settings_apply",
            status_code=202 if mode == "service" else 200,
            details={"mode": mode},
        )
        if mode == "service":
            # Flush the 202 first; run the detached restart only after the
            # response body is sent (Starlette runs BackgroundTask post-response),
            # so restarting our own process never drops this response.
            return JSONResponse(
                status_code=202,
                content={"restarted": True, "mode": "service"},
                background=BackgroundTask(install_runtime.restart_current_deployment),
            )
        result = install_runtime.restart_current_deployment()
        return JSONResponse(status_code=200, content=result)

    @app.get(
        "/dashboard/settings",
        response_class=HTMLResponse,
        dependencies=[Depends(_require_loopback_or_trusted_dashboard_client)],
    )
    async def dashboard_settings():
        """Serve the Headroom settings GUI."""
        from headroom.dashboard import get_settings_html

        return get_settings_html()

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        # Registered before register_provider_routes' catch-all passthrough
        # route so browsers' automatic favicon requests for /dashboard are
        # answered locally instead of being tunneled to the wrapped upstream
        # provider (GH #1787).
        return Response(status_code=204)

    DASHBOARD_STATS_CACHE_TTL_SECONDS = 5.0
    _stats_snapshot_lock = asyncio.Lock()
    _stats_snapshot: dict[str, Any] = {"expires_at": 0.0, "value": None}

    THROUGHPUT_CACHE_TTL_SECONDS = 10.0
    # The /stats throughput probe re-parses the proxy logs. On a long-lived
    # proxy those are hundreds of MB, so cap the per-file tail it reads and
    # put a wall-clock ceiling on the whole scan: /stats backs dashboard and
    # health polling, where a current-ish number beats a complete one.
    STATS_THROUGHPUT_LOG_TAIL_BYTES = 1_000_000
    STATS_THROUGHPUT_TIMEOUT_SECONDS = 1.0
    _throughput_cache: dict[str, Any] = {"expires_at": 0.0, "value": None}
    _throughput_scan: asyncio.Task[None] | None = None

    def _compute_throughput() -> Any:
        from headroom.perf.analyzer import build_perf_summary, parse_log_files

        perf_report = parse_log_files(
            last_n_hours=1.0,
            max_tail_bytes_per_file=STATS_THROUGHPUT_LOG_TAIL_BYTES,
        )
        return build_perf_summary(perf_report).get("throughput")

    async def _refresh_throughput() -> None:
        nonlocal _throughput_scan
        try:
            _throughput_cache["value"] = await asyncio.to_thread(_compute_throughput)
            _throughput_cache["expires_at"] = time.monotonic() + THROUGHPUT_CACHE_TTL_SECONDS
        except Exception as exc:
            logger.warning("Failed to calculate throughput for stats: %s", exc, exc_info=True)
        finally:
            _throughput_scan = None

    async def _get_throughput() -> Any:
        nonlocal _throughput_scan
        cached = _throughput_cache["value"]
        if cached is not None and time.monotonic() < _throughput_cache["expires_at"]:
            return cached

        # Check and publish the shared task on the event loop without yielding.
        # Each request has its own wait budget, and one timeout or cancellation
        # leaves the scan available for other requests.
        if _throughput_scan is None:
            _throughput_scan = asyncio.create_task(_refresh_throughput())
        try:
            await asyncio.wait_for(
                asyncio.shield(_throughput_scan),
                timeout=STATS_THROUGHPUT_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            logger.warning(
                "Timed out calculating throughput for stats after %.2fs; "
                "the scan continues and a later /stats serves its result",
                STATS_THROUGHPUT_TIMEOUT_SECONDS,
            )
        return _throughput_cache["value"]

    RECENT_REQUEST_LOG_WINDOW = 100

    def _is_recent_request_number(value: Any) -> bool:
        return (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )

    def _recent_request_optional_number(log: dict[str, Any], key: str) -> int | float | None:
        value = log.get(key)
        return value if _is_recent_request_number(value) else None

    def _recent_request_token_accounting_status(log: dict[str, Any]) -> str:
        token_fields = (
            "input_tokens_original",
            "input_tokens_optimized",
            "tokens_saved",
            "savings_percent",
        )
        present = [_is_recent_request_number(log.get(field)) for field in token_fields]
        if all(present):
            return "complete"
        if any(present):
            return "partial"
        return "missing"

    def _build_recent_request_payload(limit: int = RECENT_REQUEST_LOG_WINDOW) -> dict[str, Any]:
        recent_request_logs = proxy.logger.get_recent(limit) if proxy.logger else []
        dashboard_recent_requests = []
        for log in reversed(recent_request_logs):
            token_accounting_status = _recent_request_token_accounting_status(log)
            dashboard_recent_requests.append(
                {
                    "request_id": log.get("request_id"),
                    "timestamp": log.get("timestamp"),
                    "provider": resolve_display_provider(
                        log.get("provider"),
                        openai_api_url=proxy.config.openai_api_url,
                        provider_name=proxy.config.provider_name,
                    ),
                    "model": log.get("model"),
                    "input_tokens_original": _recent_request_optional_number(
                        log, "input_tokens_original"
                    ),
                    "input_tokens_optimized": _recent_request_optional_number(
                        log, "input_tokens_optimized"
                    ),
                    "output_tokens": _recent_request_optional_number(log, "output_tokens"),
                    "tokens_saved": _recent_request_optional_number(log, "tokens_saved"),
                    "savings_percent": _recent_request_optional_number(log, "savings_percent"),
                    "optimization_latency_ms": _recent_request_optional_number(
                        log, "optimization_latency_ms"
                    ),
                    "total_latency_ms": _recent_request_optional_number(log, "total_latency_ms"),
                    "has_exact_tokens": token_accounting_status == "complete",
                    "token_accounting_status": token_accounting_status,
                    # Best-effort list-price estimate; null means unavailable,
                    # never fabricated zero. ``turn_id`` lets a consumer group
                    # every priced row by turn, not only the raw log tail.
                    "cost_usd": request_cost_usd(proxy.cost_tracker, log),
                    "turn_id": log.get("turn_id"),
                    "transforms_applied": log.get("transforms_applied", []),
                    "savings_breakdown": log.get("savings_breakdown", []),
                    "waste_signals": log.get("waste_signals"),
                    "tool_schema_saved_tokens": _tool_schema_saved_from_tags(log.get("tags")),
                }
            )
        dashboard_recent_requests = dashboard_recent_requests[:25]
        return {
            "request_logs": recent_request_logs[-10:],
            "recent_requests": dashboard_recent_requests,
        }

    async def _build_stats_payload() -> dict[str, Any]:
        """Build the full `/stats` response payload.

        This is the main stats endpoint - it aggregates data from all subsystems:
        - Request metrics (total, cached, failed, by model/provider)
        - Token usage and savings
        - Cost tracking
        - Canonical persisted display_session metrics for downstream dashboards
        - Compression (CCR) statistics
        - Telemetry/TOIN (data flywheel) statistics
        - Cache and rate limiter stats
        """
        m = proxy.metrics

        throughput = await _get_throughput()

        # Calculate average latency
        avg_latency_ms = round(m.latency_sum_ms / m.latency_count, 2) if m.latency_count > 0 else 0
        min_latency_ms = (
            round(m.latency_min_ms, 2)
            if m.latency_count > 0 and m.latency_min_ms != float("inf")
            else 0
        )
        max_latency_ms = round(m.latency_max_ms, 2) if m.latency_count > 0 else 0

        # Calculate Headroom overhead (optimization time only, excludes pass-through requests)
        avg_overhead_ms = (
            round(m.overhead_sum_ms / m.overhead_count, 2) if m.overhead_count > 0 else 0
        )
        min_overhead_ms = (
            round(m.overhead_min_ms, 2)
            if m.overhead_count > 0 and m.overhead_min_ms != float("inf")
            else 0
        )
        max_overhead_ms = round(m.overhead_max_ms, 2) if m.overhead_count > 0 else 0

        # Calculate TTFB (time to first byte)
        avg_ttfb_ms = round(m.ttfb_sum_ms / m.ttfb_count, 2) if m.ttfb_count > 0 else 0
        min_ttfb_ms = (
            round(m.ttfb_min_ms, 2) if m.ttfb_count > 0 and m.ttfb_min_ms != float("inf") else 0
        )
        max_ttfb_ms = round(m.ttfb_max_ms, 2) if m.ttfb_count > 0 else 0

        def _pct(part: int | float, whole: int | float) -> float:
            return round((float(part) / float(whole)) * 100.0, 2) if whole else 0.0

        # Get compression store stats
        store = get_compression_store()
        compression_stats = store.get_stats()

        # Get telemetry/TOIN stats
        telemetry = get_telemetry_collector()
        telemetry_stats = telemetry.get_stats()

        # Get feedback loop stats
        feedback = get_compression_feedback()
        feedback_stats = feedback.get_stats()

        # Build prefix cache stats once (used in both prefix_cache and cost)
        prefix_cache_stats = build_prefix_cache_stats(m, proxy.cost_tracker)

        # Calculate total tokens before Headroom-side reduction.
        proxy_compression_tokens = m.tokens_saved_total
        # "All layers" must include tool-schema deferral (the tool_search layer
        # enumerated in by_layer below) — otherwise the advertised total omits it.
        all_layers_tokens_saved = proxy_compression_tokens + m.tool_search_saved_total
        total_tokens_before = m.tokens_input_total + all_layers_tokens_saved
        proxy_total_before_compression = m.tokens_input_total + proxy_compression_tokens
        # `attempted_input_tokens` is the compressible-only denominator
        # (extracted units + tool schema). The "active compression"
        # ratio is what fraction of the tokens we *tried* to compress
        # actually got compressed. Excludes prefix-frozen content
        # (user/system messages, prior turns) we never touched —
        # otherwise the ratio is dominated by content we deliberately
        # avoided changing for prefix-cache safety.
        # `attempted_input_tokens_total` is already pre-compression: it
        # accumulates `unit.tokens_before` for each eligible unit that
        # reached the router, plus the original (pre-compaction) tool
        # schema size. So the savings rate is plain `saved / attempted`
        # — adding `saved` again would double-count.
        attempted_input_tokens = getattr(m, "attempted_input_tokens_total", 0)
        # New-content denominator: what the provider actually billed as
        # non-cache-read input (uncached + cache-write tokens, summed
        # across providers from response usage). Unlike
        # `proxy_total_before_compression`, this does NOT recount the
        # full transcript on every turn — a long session's history is
        # served from prefix cache, not re-billed, so it doesn't belong
        # in a denominator that claims to measure what compression had
        # any power over. Tokens Headroom removed never reached the
        # provider at all, so they're added back to form the baseline.
        _pc_totals = prefix_cache_stats.get("totals", {})
        new_input_tokens = int(_pc_totals.get("new_input_tokens", 0) or 0)
        # Paired numerator: savings from the SAME requests that supplied the
        # denominator, accumulated on one predicate in record_request.
        # tokens_saved_total also counts requests with no usage breakdown
        # (Bedrock, MCP tools), which would lend savings to a denominator they
        # never entered: one qualified request at 50 percent plus one
        # unqualified 10,000-token saving read as 99 percent.
        new_input_saved_tokens = int(_pc_totals.get("new_input_saved_tokens", 0) or 0)

        # Build human-readable summary
        summary = build_session_summary(proxy, m, prefix_cache_stats, total_tokens_before)
        # DEBUG: log the summary payload for external upsert consumers
        try:
            logger.debug("/stats summary data: %r", summary)
        except Exception:
            logger.warning("Failed to log /stats summary payload")

        # Compression cache stats (token mode). Snapshot the cache list under
        # the dict lock so a concurrent eviction can't mutate the dict while
        # we iterate. Each per-session `get_stats()` is independently
        # thread-safe via the cache's own internal lock.
        compression_cache_stats: dict = {}
        if proxy.config.mode == PROXY_MODE_TOKEN and proxy._compression_caches:
            with proxy._compression_caches_lock:
                _caches_snapshot = list(proxy._compression_caches.values())
                _active_sessions = len(proxy._compression_caches)
            total_entries = 0
            total_hits = 0
            total_misses = 0
            total_tokens_saved = 0
            for cache in _caches_snapshot:
                s = cache.get_stats()
                total_entries += s.get("entries", 0)
                total_hits += s.get("hits", 0)
                total_misses += s.get("misses", 0)
                total_tokens_saved += s.get("total_tokens_saved", 0)
            compression_cache_stats = {
                "mode": PROXY_MODE_TOKEN,
                "active_sessions": _active_sessions,
                "total_entries": total_entries,
                "total_hits": total_hits,
                "total_misses": total_misses,
                "hit_rate": round(total_hits / max(1, total_hits + total_misses) * 100, 1),
                "total_tokens_saved": total_tokens_saved,
            }
        else:
            compression_cache_stats = {"mode": proxy.config.mode}

        # Build unified savings summary (all layers)
        cache_net_usd = prefix_cache_stats.get("totals", {}).get("net_savings_usd", 0.0)
        # Cache-aware dollar value of tool-schema deferral, the same figure the
        # cost card uses. Exposed beside the token count because tokens alone
        # mislead: deferred schemas would mostly have been cache reads, an order
        # of magnitude cheaper than list input, so a big token number is a small
        # dollar number. The token count without it invited "we removed 90% of
        # the tokens, so we saved 90% of the cost".
        _cost_tracker_stats = proxy.cost_tracker.stats() if proxy.cost_tracker else {}
        tool_schema_usd = float(_cost_tracker_stats.get("tool_savings_usd", 0.0) or 0.0)
        total_tokens_all_layers = all_layers_tokens_saved
        persistent_savings = m.savings_tracker.stats_preview()
        display_session = persistent_savings.get("display_session", {})
        recent_request_logs = proxy.logger.get_recent(10_000) if proxy.logger else []
        recent_request_payload = _build_recent_request_payload()

        # Tool-schema deferral savings: tool-definition tokens kept out of the
        # model's context by deferring heavy schemas until they're needed
        # (native tool-search injection + any registered turn-hook tools
        # rewrite). Attributed to Headroom only — see _tool_schema_saved_from_tags.
        # Aggregated over the recent request-log window.
        tool_schema_tokens = 0
        tool_schema_requests = 0
        for _ts_log in recent_request_logs:
            _ts_saved = _tool_schema_saved_from_tags(_ts_log.get("tags"))
            if _ts_saved > 0:
                tool_schema_tokens += _ts_saved
                tool_schema_requests += 1
        agent_usage = _build_agent_usage_summary(
            recent_request_logs,
            requests_by_provider=_remap_provider_counts(dict(m.requests_by_provider), proxy.config),
            requests_by_model=dict(m.requests_by_model),
            global_before_tokens=proxy_total_before_compression,
            global_after_tokens=m.tokens_input_total,
            global_tokens_saved=proxy_compression_tokens,
            global_output_tokens=m.tokens_output_total,
        )

        # Output-side reduction (counterfactual estimate from the shaper's
        # ledger). Distinct from input compression above: these are OUTPUT
        # tokens the model didn't emit because we steered verbosity / routed
        # effort down. Always labelled estimated-vs-measured + a CI so it's
        # never mistaken for an exact count. Best-effort — never break /stats.
        # Same key set as every other branch: a consumer must not have to
        # discriminate on which failure produced the payload.
        output_reduction: dict[str, Any] = _output_reduction_payload(False)
        output_reduction["available"] = False
        output_reduction["method"] = None
        try:
            from headroom.proxy.output_savings import get_recorder
            from headroom.proxy.output_shaper import (
                OutputShaperSettings,
                resolve_verbosity_level,
                shaper_enabled_for,
                steering_allowed_for,
            )

            # The active steering level enables the modelled fallback, which is
            # what a deployment with no holdout and no learned baseline has --
            # i.e. every fresh install, since `learn --verbosity` needs history
            # that predates the shaper.
            _shaper_active = False
            _olevel: int | None = None
            try:
                _oconfig = getattr(proxy, "config", None)
                _osettings = OutputShaperSettings.from_env(
                    enabled=shaper_enabled_for(_oconfig),
                    # Cache mode forces the resolved level to 0. The request
                    # handlers pass this too; /stats has to build the SAME
                    # settings or it reads a level the handlers never used.
                    steering_enabled=steering_allowed_for(_oconfig),
                )
                if _osettings.enabled:
                    _olevel = resolve_verbosity_level(_osettings)[0]
                    # Steering is the only lever this layer's ledger measures,
                    # and level 0 is the documented "no steering" value -- the
                    # same test `shape_request` applies before it touches a
                    # body. An enabled shaper resolved to 0 (cache mode, an
                    # explicit HEADROOM_VERBOSITY_LEVEL=0, a learned or
                    # controller zero) shapes nothing, so it must not publish
                    # the persisted ledger as a live claim either.
                    _shaper_active = _olevel > 0
            except Exception:  # pragma: no cover - defensive
                _shaper_active = False
                _olevel = None

            _oest = get_recorder().estimate(_olevel)
            output_reduction = _output_reduction_payload(_shaper_active, _oest)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("/stats output_reduction section failed: %s", describe_exception(exc))

        # Model-routing section: populated only when an extension registered a
        # routing-stats provider (headroom.proxy.routing_stats); None otherwise.
        from headroom.proxy.condense_outcomes import get_condense_outcomes
        from headroom.proxy.routing_stats import get_routing_stats

        return {
            "summary": summary,
            "agent_usage": agent_usage,
            "routing": get_routing_stats(),
            # Plugin condensing by outcome (condensed / as_written_pinned),
            # per request and per conversation.
            "condense_outcomes": get_condense_outcomes().snapshot(),
            "savings": {
                "total_tokens": total_tokens_all_layers,
                "per_project": persistent_savings.get("projects", {}),
                # Attribution only: these rows explain the canonical headline
                # and are not added to it again.
                "by_source": sorted(
                    (dict(row) for row in m.savings_by_source.values()),
                    key=lambda row: (-int(row.get("tokens", 0)), str(row["source"])),
                ),
                "by_layer": {
                    "compression": {
                        "tokens": proxy_compression_tokens,
                        "proxy_tokens": proxy_compression_tokens,
                        "all_layers_tokens": all_layers_tokens_saved,
                        "description": ("Tokens removed by Headroom proxy compression."),
                    },
                    "prefix_cache": {
                        "discount_usd": round(cache_net_usd, 4),
                        "description": (
                            "Cost discount from provider prefix caching. "
                            "Headroom's CacheAligner improves hit rates; "
                            "baseline caching is provider-native."
                        ),
                    },
                    "output_shaping": {
                        **output_reduction,
                        "description": (
                            "OUTPUT tokens the model didn't emit because the shaper "
                            "steered verbosity down. Counterfactual — measured "
                            "(A/B holdout), estimated (vs a learned baseline), or "
                            "modelled (a benchmark factor, when this deployment has "
                            "produced neither). Always labelled with which."
                        ),
                    },
                    "tool_search": {
                        "tokens": tool_schema_tokens,
                        "tokens_saved": tool_schema_tokens,
                        "requests": tool_schema_requests,
                        "window": len(recent_request_logs),
                        # Priced at what those tokens would actually have been
                        # billed at (provider cache-read rate for the warm turns,
                        # cache-write for the cold one), not at list input.
                        "lifetime_usd": round(tool_schema_usd, 4),
                        "description": (
                            "Tool-definition tokens kept out of the model's context "
                            "by deferring heavy tool schemas until they're searched "
                            "for. Counted only when Headroom performed the deferral — "
                            "not when the client (e.g. Claude Code / Codex) already "
                            "had tool search enabled. Token and request counts use "
                            "the recent request window; lifetime_usd covers the "
                            "full process lifetime."
                        ),
                    },
                },
            },
            "requests": {
                "total": m.requests_total,
                "cached": m.requests_cached,
                "rate_limited": m.requests_rate_limited,
                # Who issued the 429: "headroom" is our own limiter, "upstream"
                # is the provider (issue #3696). The totals above stay the
                # unlabelled figures existing consumers read.
                "rate_limited_by_source": dict(m.requests_rate_limited_by_source),
                "failed": m.requests_failed,
                "failed_by_provider": _remap_provider_counts(
                    dict(m.requests_failed_by_provider), proxy.config
                ),
                "by_provider": _remap_provider_counts(dict(m.requests_by_provider), proxy.config),
                "by_model": dict(m.requests_by_model),
                "by_stack": dict(m.requests_by_stack),
            },
            "tokens": {
                "input": m.tokens_input_total,
                # Provenance of "input": the provider's own billed count versus
                # Headroom's tokenizer estimate. Only the first reconciles with
                # the provider console (input + cache read + cache write).
                "input_provider_reported": m.tokens_input_provider_reported_total,
                "input_estimated": m.tokens_input_estimated_total,
                "input_provider_reported_percent": round(
                    (m.tokens_input_provider_reported_total / m.tokens_input_total * 100)
                    if m.tokens_input_total > 0
                    else 0,
                    2,
                ),
                "requests_input_provider_reported": m.requests_input_provider_reported,
                "requests_input_estimated": m.requests_input_estimated,
                "output": m.tokens_output_total,
                "output_saved": output_reduction.get("tokens_saved", 0),
                "output_reduction_percent": output_reduction.get("reduction_percent", 0),
                "output_reduction": output_reduction,
                "saved": all_layers_tokens_saved,
                "proxy_compression_saved": proxy_compression_tokens,
                "proxy_total_before_compression": proxy_total_before_compression,
                "total_before_compression": total_tokens_before,
                "all_layers_saved": all_layers_tokens_saved,
                # Compressible-only denominator: tokens we extracted as
                # candidates + tool-schema tokens we compacted. Excludes
                # frozen-prefix content (user msgs, system prompt, prior
                # turns) that we deliberately don't touch. Already
                # pre-compression — do NOT add `tokens_saved` again.
                "proxy_attempted_tokens": attempted_input_tokens,
                # Active compression: savings as a fraction of what we
                # *tried* to compress. The number the dashboard headline
                # should show — it answers "are we doing well *when we
                # have something to compress?*" rather than diluting the
                # win by frozen-prefix bytes we never touched.
                # All-layers numerator, matching denominator: `attempted_input_tokens`
                # already counts tool schemas we COMPACTED, so pairing it with a
                # compression-only numerator undercounted every tool-heavy session.
                # Deferred schemas are added to both sides — they were attempted work
                # that succeeded completely.
                "active_savings_percent": round(
                    (
                        all_layers_tokens_saved
                        / (attempted_input_tokens + m.tool_search_saved_total)
                        * 100
                    )
                    if (attempted_input_tokens + m.tool_search_saved_total) > 0
                    else 0,
                    2,
                ),
                # Whole-request ratio kept for transparency. Heavily
                # diluted by frozen prefix on Codex-style requests
                # where most input is non-compressible by design.
                "proxy_savings_percent": round(
                    (proxy_compression_tokens / proxy_total_before_compression * 100)
                    if proxy_total_before_compression > 0
                    else 0,
                    2,
                ),
                # New-content-relative rate: savings as a fraction of the
                # input that would have newly entered context (provider-
                # billed uncached + cache-write tokens, plus the tokens
                # compression removed before they could be billed). The
                # whole-request ratios above recount the FULL transcript
                # every turn, so a 200-turn session counts its history
                # 200x into the denominator and long-running sessions
                # (1M-context models never compact) read as ~0% no
                # matter how well compression performs on new content.
                # Guarded on new_input_tokens > 0 (not the full sum): a
                # deployment that reports no usage breakdown at all (e.g.
                # Bedrock) contributes to neither side, and would
                # otherwise divide savings by themselves and report
                # ~100%. No usage data -> report 0, not a lie. This is
                # the same cohort `headroom savings` reports from the
                # ledger, so the two figures cannot disagree.
                "new_input_tokens": new_input_tokens,
                "new_input_savings_percent": round(
                    (new_input_saved_tokens / (new_input_tokens + new_input_saved_tokens) * 100)
                    if new_input_tokens > 0
                    else 0,
                    2,
                ),
                "savings_percent": round(
                    (all_layers_tokens_saved / total_tokens_before * 100)
                    if total_tokens_before > 0
                    else 0,
                    2,
                ),
                "all_layers_savings_percent": round(
                    (all_layers_tokens_saved / total_tokens_before * 100)
                    if total_tokens_before > 0
                    else 0,
                    2,
                ),
                # The same saving expressed in money rather than tokens, so a
                # reader is never left to assume the two match. They don't, and
                # not by a little: most tokens Headroom removes would have been
                # prefix-cache reads, billed at roughly a tenth of list input
                # (and less on some providers), so a large token share is a much
                # smaller cost share. Mirrors summary.cost.savings_pct, which
                # prices every layer at the rate its tokens would really have
                # cost.
                "cost_weighted_savings_percent": float(
                    (summary.get("cost") or {}).get("savings_pct", 0.0) or 0.0
                ),
                # False when the session's spend cannot carry a rate, so the
                # 0.0 above is "unavailable", not a measured zero.
                "cost_weighted_savings_percent_available": bool(
                    (summary.get("cost") or {}).get("savings_pct_available", True)
                ),
            },
            "latency": {
                "average_ms": avg_latency_ms,
                "min_ms": min_latency_ms,
                "max_ms": max_latency_ms,
                "total_requests": m.latency_count,
            },
            "overhead": {
                "average_ms": avg_overhead_ms,
                "min_ms": min_overhead_ms,
                "max_ms": max_overhead_ms,
            },
            "ttfb": {
                "average_ms": avg_ttfb_ms,
                "min_ms": min_ttfb_ms,
                "max_ms": max_ttfb_ms,
            },
            "pipeline_timing": {
                name: {
                    "average_ms": round(
                        m.transform_timing_sum[name] / m.transform_timing_count[name], 2
                    ),
                    "max_ms": round(m.transform_timing_max[name], 2),
                    "count": m.transform_timing_count[name],
                }
                for name in sorted(m.transform_timing_sum.keys())
            }
            if m.transform_timing_sum
            else {},
            "compressions_by_strategy": dict(m.compressions_by_strategy),
            "tokens_saved_by_strategy": dict(m.tokens_saved_by_strategy),
            "extension_savings": m.extension_savings_by_source(),
            "codex_ws": {
                "units_total": m.codex_ws_units_total,
                "units_modified_total": m.codex_ws_units_modified_total,
                "units_by_strategy": dict(m.codex_ws_units_by_strategy),
                "units_by_category": dict(m.codex_ws_units_by_category),
                "units_by_content_type": dict(m.codex_ws_units_by_content_type),
                "units_by_text_shape": dict(m.codex_ws_units_by_text_shape),
                "units_to_kompress_total": m.codex_ws_units_to_kompress_total,
                "units_kompress_attempted_total": m.codex_ws_units_kompress_attempted_total,
                "units_to_kompress_percent": _pct(
                    m.codex_ws_units_to_kompress_total,
                    m.codex_ws_units_total,
                ),
                "units_kompress_attempted_percent": _pct(
                    m.codex_ws_units_kompress_attempted_total,
                    m.codex_ws_units_total,
                ),
                "unit_elapsed_ms": {
                    "average": round(
                        m.codex_ws_unit_elapsed_ms_sum / m.codex_ws_units_total,
                        2,
                    )
                    if m.codex_ws_units_total
                    else 0.0,
                    "max": round(m.codex_ws_unit_elapsed_ms_max, 2),
                },
                "unit_bytes_sum": m.codex_ws_unit_bytes_sum,
                "unit_tokens_before_sum": m.codex_ws_unit_tokens_before_sum,
                "unit_tokens_after_sum": m.codex_ws_unit_tokens_after_sum,
                "unit_tokens_saved_sum": m.codex_ws_unit_tokens_saved_sum,
                "frames_attempted_total": m.codex_ws_frames_attempted_total,
                "frames_compressed_total": m.codex_ws_frames_compressed_total,
                "frames_failed_total": m.codex_ws_frames_failed_total,
                "frames_to_kompress_total": m.codex_ws_frames_to_kompress_total,
                "frames_kompress_attempted_total": (m.codex_ws_frames_kompress_attempted_total),
                "frames_to_kompress_percent": _pct(
                    m.codex_ws_frames_to_kompress_total,
                    m.codex_ws_frames_attempted_total,
                ),
                "frames_kompress_attempted_percent": _pct(
                    m.codex_ws_frames_kompress_attempted_total,
                    m.codex_ws_frames_attempted_total,
                ),
                "frame_elapsed_ms": {
                    "average": round(
                        m.codex_ws_frame_elapsed_ms_sum / m.codex_ws_frames_attempted_total,
                        2,
                    )
                    if m.codex_ws_frames_attempted_total
                    else 0.0,
                    "max": round(m.codex_ws_frame_elapsed_ms_max, 2),
                },
                "frame_bytes_before_sum": m.codex_ws_frame_bytes_before_sum,
                "frame_bytes_after_sum": m.codex_ws_frame_bytes_after_sum,
                "frame_attempted_tokens_sum": m.codex_ws_frame_attempted_tokens_sum,
                "frame_tokens_saved_sum": m.codex_ws_frame_tokens_saved_sum,
            },
            "waste_signals": dict(m.waste_signals_total) if m.waste_signals_total else {},
            # ContentRouter protection categories aggregated across the
            # session. Lets operators see, e.g., that 80% of messages
            # were `user_msg` (protected) and only 5% reached the
            # compressor — explains why compression rate is low and
            # whether `--compress-user-messages` would help (#454).
            "router": {
                "route_counts": dict(m.router_route_counts) if m.router_route_counts else {},
            },
            "savings_history": m.savings_history[-100:],  # Last 100 data points
            "display_session": display_session,
            # Whether LiteLLM is importable. Pricing (the "$ Saved" tile) is
            # derived entirely from LiteLLM's cost tables, so when this is False
            # (LiteLLM missing from the environment) clients can tell "pricing
            # unavailable" apart from a genuine $0.00.
            "litellm_available": LITELLM_AVAILABLE,
            "persistent_savings": persistent_savings,
            "prefix_cache": prefix_cache_stats,
            "cost": merge_cost_stats(
                proxy.cost_tracker.stats() if proxy.cost_tracker else None,
                prefix_cache_stats,
            ),
            "compression": {
                "ccr_entries": compression_stats.get("entry_count", 0),
                "ccr_max_entries": compression_stats.get("max_entries", 0),
                "original_tokens_cached": compression_stats.get("total_original_tokens", 0),
                "compressed_tokens_cached": compression_stats.get("total_compressed_tokens", 0),
                "ccr_retrievals": compression_stats.get("total_retrievals", 0),
                # "this_replica" with a shared store: the token and retrieval
                # counts are this process's since it started, not the store's.
                "totals_scope": compression_stats.get("totals_scope", "store"),
            },
            "compression_cache": compression_cache_stats,
            # Per-language AST compression pauses. Empty on a healthy install;
            # non-empty is the explanation for a savings drop in one language.
            "code_syntax_breaker": _code_syntax_breaker_status(),
            # Reflects the actual live state of the anonymous upload beacon
            # (HEADROOM_BEACON, on by default — see telemetry/beacon.py).
            # This field previously hardcoded False on the incorrect premise
            # that the beacon had been removed from the codebase; it had not,
            # so an operator polling /stats to confirm nothing ships
            # externally was given a false assurance regardless of their
            # actual HEADROOM_BEACON setting.
            "anon_telemetry_shipping": is_beacon_enabled(),
            "telemetry": {
                "enabled": telemetry_stats.get("enabled", False),
                "total_compressions": telemetry_stats.get("total_compressions", 0),
                "total_retrievals": telemetry_stats.get("total_retrievals", 0),
                "global_retrieval_rate": round(telemetry_stats.get("global_retrieval_rate", 0), 4),
                "tool_signatures_tracked": telemetry_stats.get("tool_signatures_tracked", 0),
                "avg_compression_ratio": round(telemetry_stats.get("avg_compression_ratio", 0), 4),
                "avg_token_reduction": round(telemetry_stats.get("avg_token_reduction", 0), 4),
            },
            "otel": get_otel_metrics_status(),
            "langfuse": get_langfuse_tracing_status(),
            "feedback_loop": {
                "tools_tracked": feedback_stats.get("tools_tracked", 0),
                "total_compressions": feedback_stats.get("total_compressions", 0),
                "total_retrievals": feedback_stats.get("total_retrievals", 0),
                "global_retrieval_rate": round(feedback_stats.get("global_retrieval_rate", 0), 4),
                "tools_with_high_retrieval": sum(
                    1
                    for p in feedback_stats.get("tool_patterns", {}).values()
                    if p.get("retrieval_rate", 0) > 0.3
                ),
            },
            "toin": get_toin().get_stats(),
            # Auto-learning progress. `pending_patterns` counts sub-threshold
            # evidence so dashboards can show the learner is alive before the
            # first pattern crosses `min_evidence` (users otherwise read the
            # silence as "learning is broken").
            "traffic_learner": (
                proxy.traffic_learner.get_stats() if proxy.traffic_learner else None
            ),
            "proxy_inbound": proxy.metrics.inbound_snapshot(),
            "cache": await proxy.cache.stats() if proxy.cache else None,
            "rate_limiter": await proxy.rate_limiter.stats() if proxy.rate_limiter else None,
            **recent_request_payload,
            "log_full_messages": proxy.config.log_full_messages if proxy else False,
            **get_quota_registry().get_all_stats(),
            "throughput": throughput,
            # Effective state from the running process. This is the supported
            # black-box provenance surface for benchmark/qualification tools.
            "rollout": proxy.config.rollout.to_dict() if proxy.config.rollout else None,
            "read_maturation": _read_maturation_status(proxy.config),
        }

    def _read_maturation_status(cfg: ProxyConfig) -> dict[str, Any]:
        # The rollout snapshot says whether the feature is enabled, not whether
        # it can act; cache mode leaves it enabled but unable to fire.
        inert = (
            read_maturation_inert_reason(
                cfg.mode,
                quiesce_turns=cfg.read_maturation_quiesce_turns,
                max_hold_turns=cfg.read_maturation_max_hold_turns,
            )
            if cfg.read_maturation
            else None
        )
        return {
            "enabled": cfg.read_maturation,
            "effective": cfg.read_maturation and inert is None,
            "inert_reason": inert,
        }

    def _dashboard_config_payload() -> dict[str, Any]:
        profile_kwargs = proxy_pipeline_kwargs(config)
        target_ratio = profile_kwargs.get("target_ratio", config.target_ratio)
        target_savings_percent = None
        if isinstance(target_ratio, int | float):
            target_savings_percent = round(max(0.0, min(1.0, 1.0 - float(target_ratio))) * 100, 1)
        return {
            "savings_profile": config.savings_profile,
            "target_ratio": target_ratio,
            "target_savings_percent": target_savings_percent,
            "compress_user_messages": bool(
                profile_kwargs.get("compress_user_messages", config.compress_user_messages)
            ),
            "compress_system_messages": bool(
                profile_kwargs.get("compress_system_messages", config.compress_system_messages)
            ),
            "protect_recent": profile_kwargs.get("read_protection_window", config.protect_recent),
            "protect_analysis_context": config.protect_analysis_context,
            "min_tokens_to_crush": profile_kwargs.get(
                "min_tokens_to_compress", config.min_tokens_to_crush
            ),
            "max_items_after_crush": profile_kwargs.get(
                "max_items_after_crush", config.max_items_after_crush
            ),
            "smart_crusher_with_compaction": profile_kwargs.get(
                "smart_crusher_with_compaction",
                config.smart_crusher_with_compaction,
            ),
            "force_kompress": bool(profile_kwargs.get("force_kompress", False)),
            "accuracy_guard": config.accuracy_guard,
        }

    async def _get_cached_stats_payload() -> dict[str, Any]:
        """Return a short-TTL cached `/stats` snapshot for dashboard polling."""
        now = time.monotonic()
        cached_payload = cast(dict[str, Any] | None, _stats_snapshot.get("value"))
        if cached_payload is not None and now < float(_stats_snapshot["expires_at"]):
            return cached_payload

        async with _stats_snapshot_lock:
            now = time.monotonic()
            cached_payload = cast(dict[str, Any] | None, _stats_snapshot.get("value"))
            if cached_payload is not None and now < float(_stats_snapshot["expires_at"]):
                return cached_payload

            payload = await _build_stats_payload()
            _stats_snapshot["value"] = payload
            _stats_snapshot["expires_at"] = time.monotonic() + DASHBOARD_STATS_CACHE_TTL_SECONDS
            return payload

    @app.get("/stats")
    async def stats(request: Request, cached: bool = False):
        """Get comprehensive proxy statistics.

        This is the main stats endpoint - it aggregates data from all subsystems:
        - Request metrics (total, cached, failed, by model/provider)
        - Token usage and savings
        - Cost tracking
        - Canonical persisted display_session metrics for downstream dashboards
        - Compression (CCR) statistics
        - Telemetry/TOIN (data flywheel) statistics
        - Cache and rate limiter stats

        Use ``?cached=1`` for the dashboard fast path. That returns a short-TTL
        snapshot to avoid rebuilding the full payload on every UI poll.

        ``recent_requests`` / ``request_logs`` (per-request ids, providers,
        models, errors), ``config`` (backend + savings profile), per-project
        savings and the provider quota sections are embedded only for callers
        :func:`_request_can_view_stats_metadata` admits: loopback (the local
        dashboard), a trusted dashboard CIDR peer, or a caller that passed the
        proxy token check. Other network callers still get the aggregate
        counters but never the per-request metadata.
        """
        include_sensitive = _request_can_view_stats_metadata(
            request,
            trusted_dashboard_client_cidrs,
        )
        if cached:
            payload = dict(await _get_cached_stats_payload())
            if include_sensitive:
                # Refresh the per-request tail on top of the cached snapshot.
                payload.update(_build_recent_request_payload())
                payload["config"] = _dashboard_config_payload()
        else:
            payload = await _build_stats_payload()
            if include_sensitive:
                payload["config"] = _dashboard_config_payload()
        if not include_sensitive:
            # _build_stats_payload bakes these in; strip for network callers.
            payload.pop("recent_requests", None)
            payload.pop("request_logs", None)
            # Per-miss rows name the model and the changed tool, the same
            # class of metadata as recent_requests.
            prefix_cache = payload.get("prefix_cache")
            if isinstance(prefix_cache, dict) and isinstance(
                prefix_cache.get("miss_attribution"), dict
            ):
                miss_attribution = dict(prefix_cache["miss_attribution"])
                miss_attribution.pop("recent", None)
                payload["prefix_cache"] = {**prefix_cache, "miss_attribution": miss_attribution}
            # Same fields /stats-lifetime and /quota withhold from this caller.
            # Rebuild the nested dicts: the cached snapshot is shared.
            for tracker in get_quota_registry().trackers:
                payload.pop(tracker.key, None)
            for section, key in (("savings", "per_project"), ("persistent_savings", "projects")):
                nested = payload.get(section)
                if isinstance(nested, dict):
                    payload[section] = {k: v for k, v in nested.items() if k != key}
        return payload

    @app.get("/stats-lifetime")
    async def stats_lifetime(request: Request):
        """Return persisted lifetime aggregates with sensitive fields gated."""
        payload = dict(proxy.metrics.savings_tracker.lifetime_response())
        include_sensitive = _request_can_view_stats_metadata(
            request,
            trusted_dashboard_client_cidrs,
        )
        if not include_sensitive:
            payload.pop("projects", None)
            persistence = payload.get("persistence")
            if isinstance(persistence, dict):
                payload["persistence"] = {**persistence, "error": None}
        return payload

    _savings_at_start = proxy.metrics.savings_tracker.lifetime_totals()

    @app.get("/stats/savings")
    async def stats_savings():
        """Requests, input tokens before/after, tokens and estimated dollars
        saved, since this process started and over the persisted lifetime."""
        from headroom.proxy.condense_outcomes import get_condense_outcomes
        from headroom.proxy.savings_summary import savings_summary

        tracker = proxy.metrics.savings_tracker
        return savings_summary(
            tracker.lifetime_totals(),
            _savings_at_start,
            persisted=tracker.persisted,
            condense=get_condense_outcomes().snapshot(),
        )

    @app.post(
        "/stats/reset",
        dependencies=[Depends(_require_loopback), Depends(_require_same_origin)],
    )
    async def stats_reset():
        """Reset in-memory proxy stats for local test/debug isolation."""
        await proxy.metrics.reset_runtime()
        from headroom.proxy.condense_outcomes import get_condense_outcomes

        get_condense_outcomes().reset()
        if proxy.cost_tracker:
            proxy.cost_tracker.reset_runtime()
        async with _stats_snapshot_lock:
            _stats_snapshot["value"] = None
            _stats_snapshot["expires_at"] = 0.0
        return JSONResponse(status_code=200, content={"status": "reset"})

    @app.get("/stats-history", dependencies=_dashboard_gate)
    async def stats_history(
        format: Literal["json", "csv"] = "json",
        series: Literal["history", "hourly", "daily", "weekly", "monthly"] = "history",
        history_mode: Literal["compact", "full", "none"] = "compact",
    ):
        """Get durable proxy compression history plus display-session state."""
        if format == "csv":
            filename = f"headroom-stats-history-{series}.csv"
            return Response(
                content=proxy.metrics.savings_tracker.export_csv(series=series),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

        return proxy.metrics.savings_tracker.history_response(history_mode=history_mode)

    @app.get("/transformations/feed", dependencies=[Depends(_require_loopback)])
    async def transformations_feed(limit: int = 20, include_messages: bool = True):
        """Get recent message transformations for the live feed.

        ``?include_messages=0`` omits the three message-body fields, and skips
        copying them server-side, for pollers that only read the per-request
        numbers. A ``limit=100`` pull with bodies is ~44 MB and its
        serialization blocks the event loop; the dashboard's live feed keeps
        the default.

        Loopback-only: when ``log_full_messages`` is enabled this returns the
        full request/response message bodies (prompt content and completions)
        via ``request_messages`` / ``compressed_messages`` / ``response_content``.
        With the default ``--host 0.0.0.0`` Docker bind, leaving it open would
        expose chat history to anyone able to reach the proxy port. The
        dashboard runs in the user's browser on loopback, so this gate does not
        break legitimate use.

        Returns empty list if log_full_messages is disabled (messages are not stored).
        """
        # Clamp both ends: limit<=0 would otherwise slice the whole log.
        limit = max(1, min(limit, 100))

        transformations = []
        log_full_messages = proxy.config.log_full_messages if proxy else False

        if proxy and proxy.logger:
            logs = proxy.logger.get_recent_with_messages(limit, include_messages=include_messages)
            for log in logs:
                item = {
                    "request_id": log.get("request_id"),
                    "timestamp": log.get("timestamp"),
                    "provider": resolve_display_provider(
                        log.get("provider"),
                        openai_api_url=proxy.config.openai_api_url,
                        provider_name=proxy.config.provider_name,
                    ),
                    "model": log.get("model"),
                    "input_tokens_original": log.get("input_tokens_original"),
                    "input_tokens_optimized": log.get("input_tokens_optimized"),
                    "tokens_saved": log.get("tokens_saved"),
                    "savings_percent": log.get("savings_percent"),
                    "transforms_applied": log.get("transforms_applied", []),
                    "turn_id": log.get("turn_id"),
                    # Per-request prefix-cache split, so a number-only poller can put
                    # tokens_saved on the new-input basis /stats reports as
                    # new_input_savings_percent (saved / (saved + uncached + cache_write))
                    # instead of the full-transcript basis of savings_percent.
                    "uncached_input_tokens": log.get("uncached_input_tokens", 0),
                    "cache_write_tokens": log.get("cache_write_tokens", 0),
                    "cache_read_tokens": log.get("cache_read_tokens", 0),
                }
                if include_messages:
                    item["request_messages"] = log.get("request_messages")
                    item["compressed_messages"] = log.get("compressed_messages")
                    item["response_content"] = log.get("response_content")
                transformations.append(item)

        return {"transformations": transformations, "log_full_messages": log_full_messages}

    @app.get("/subscription-window", dependencies=_dashboard_gate)
    async def subscription_window():
        """Current Anthropic subscription window utilisation and Headroom contribution.

        Issue #281: the Anthropic OAuth usage API is polled every 5 minutes
        (aggressive polling risks 429s / OAuth-token flagging), so the cached
        ``utilization_pct`` lags reality by up to one poll interval. When the
        user's 5-hour window rolls over between two polls the dashboard would
        otherwise render the OLD window's percentage. We:

        1. Optionally trigger a 60s-floored singleton poll on dashboard load
           (bounded across users, well within Anthropic tolerance).
        2. Render via :meth:`SubscriptionTracker.render_state`, which
           synthesizes post-reset windows from local transcript-derived
           token counts when ``now >= window.resets_at``.
        """
        tracker = get_subscription_tracker()
        if tracker is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Subscription tracking is not enabled"},
            )
        await tracker.maybe_poll_on_demand()
        return JSONResponse(content=tracker.render_state())

    @app.get("/quota", dependencies=_dashboard_gate)
    async def quota():
        """Unified quota/rate-limit stats for all registered providers (Anthropic, Codex, Copilot)."""
        return JSONResponse(content=get_quota_registry().get_all_stats())

    @app.get("/metrics", dependencies=[Depends(_require_metrics_scrape_client)])
    async def metrics():
        """Prometheus metrics endpoint (loopback, trusted CIDR, or token-authenticated)."""
        return PlainTextResponse(
            await proxy.metrics.export(),
            media_type="text/plain; version=0.0.4",
        )

    # Debug endpoints
    @app.get("/debug/memory", dependencies=[Depends(_require_loopback_or_container_gateway)])
    async def debug_memory():
        """Get detailed memory usage statistics.

        Returns memory usage for all tracked components including:
        - Process-level memory (RSS, VMS, percent)
        - Per-component memory usage and budgets
        - Cache hit/miss statistics
        - Total tracked vs target budget

        This endpoint is useful for debugging memory issues and
        monitoring memory budgets.
        """
        from ..memory.tracker import MemoryTracker

        tracker = MemoryTracker.get()

        # Register components if not already registered
        _register_memory_components(proxy, tracker)

        report = tracker.get_report()
        return report.to_dict()

    @app.post(
        "/cache/clear",
        dependencies=[Depends(_require_loopback), Depends(_require_same_origin)],
    )
    async def clear_cache():
        """Clear the response cache.

        Loopback-only: this mutates server state. With the default
        ``--host 0.0.0.0`` Docker bind, an unauthenticated POST from any
        network-reachable client would otherwise let them forcibly evict the
        proxy's cached completions — a denial-of-service / cost-amplification
        lever (every cleared entry forces a fresh upstream call).
        """
        if proxy.cache:
            await proxy.cache.clear()
            return {"status": "cleared"}
        return {"status": "cache disabled"}

    # CCR (Compress-Cache-Retrieve) endpoints
    @app.post(
        "/v1/retrieve",
        dependencies=[Depends(_require_loopback), Depends(_require_same_origin)],
    )
    async def ccr_retrieve(request: Request):
        """Retrieve original content from CCR compression cache.

        This is the "Retrieve" part of CCR (Compress-Cache-Retrieve).
        When SmartCrusher compresses tool outputs, the original data is cached.
        LLMs can call this endpoint to get more data if needed.

        Request body:
            hash (str): Hash key from compression marker (required)

        Response:
            {"hash": "...", "original_content": "...", ...}
        """
        data = await request.json()
        hash_key = data.get("hash")

        if not hash_key:
            raise HTTPException(status_code=400, detail="hash required")

        store = get_compression_store()

        entry_status = store.get_entry_status(hash_key, clean_expired=True)
        if entry_status["status"] != "available":
            raise HTTPException(
                status_code=404,
                detail=format_retrieval_miss_detail(entry_status),
            )

        # Retrieval is by hash: always return the full original content.
        entry = store.retrieve(hash_key)
        if entry:
            return {
                "hash": hash_key,
                "original_content": entry.original_content,
                "original_tokens": entry.original_tokens,
                "original_item_count": entry.original_item_count,
                "compressed_item_count": entry.compressed_item_count,
                "tool_name": entry.tool_name,
                "retrieval_count": entry.retrieval_count,
            }
        raise HTTPException(
            status_code=404,
            detail=format_retrieval_miss_detail(
                store.get_entry_status(hash_key, clean_expired=True)
            ),
        )

    @app.get("/v1/retrieve/stats", dependencies=[Depends(_require_loopback)])
    async def ccr_stats():
        """Get CCR compression store statistics."""
        store = get_compression_store()
        stats = store.get_stats()
        events = store.get_retrieval_events(limit=20)
        return {
            "store": stats,
            "recent_retrievals": [
                {
                    "hash": e.hash,
                    "query": e.query,
                    "items_retrieved": e.items_retrieved,
                    "total_items": e.total_items,
                    "tool_name": e.tool_name,
                    "retrieval_type": e.retrieval_type,
                }
                for e in events
            ],
        }

    @app.get("/v1/feedback", dependencies=[Depends(_require_loopback)])
    async def ccr_feedback():
        """Get CCR feedback loop statistics and learned patterns.

        This endpoint exposes the feedback loop's learned patterns for monitoring
        and debugging. It shows:
        - Per-tool retrieval rates (high = compress less aggressively)
        - Aggregate compression/retrieval counters per tool

        Use this to understand how well compression is working and whether
        the feedback loop is adjusting appropriately.

        Loopback-guarded and query-text free for the same reason as the
        telemetry and TOIN endpoints (#2926/#2927): ``common_queries`` and
        ``queried_fields`` are built verbatim from agent search queries, so
        they stay out of the response even on the guarded path.
        """
        feedback = get_compression_feedback()
        stats = _feedback_stats_without_query_text(feedback.get_stats())
        return {
            "feedback": stats,
            "hints_example": {
                tool_name: {
                    "hints": {
                        "max_items": hints.max_items
                        if (hints := feedback.get_compression_hints(tool_name))
                        else 15,
                        "suggested_items": hints.suggested_items if hints else None,
                        "skip_compression": hints.skip_compression if hints else False,
                        "preserve_fields": hints.preserve_fields if hints else [],
                        "reason": hints.reason if hints else "",
                    }
                }
                for tool_name in list(stats.get("tool_patterns", {}).keys())[:5]
            },
        }

    @app.get("/v1/feedback/{tool_name}", dependencies=[Depends(_require_loopback)])
    async def ccr_feedback_for_tool(tool_name: str):
        """Get compression hints for a specific tool.

        Returns feedback-based hints that would be used for compressing
        this tool's output.

        Loopback-guarded, and the pattern block excludes ``common_queries``
        and ``queried_fields`` — both are raw agent query text (#2926/#2927).
        """
        feedback = get_compression_feedback()
        hints = feedback.get_compression_hints(tool_name)
        patterns = feedback.get_all_patterns().get(tool_name)

        return {
            "tool_name": tool_name,
            "hints": {
                "max_items": hints.max_items,
                "min_items": hints.min_items,
                "suggested_items": hints.suggested_items,
                "aggressiveness": hints.aggressiveness,
                "skip_compression": hints.skip_compression,
                "preserve_fields": hints.preserve_fields,
                "reason": hints.reason,
            },
            "pattern": {
                "total_compressions": patterns.total_compressions if patterns else 0,
                "total_retrievals": patterns.total_retrievals if patterns else 0,
                "retrieval_rate": patterns.retrieval_rate if patterns else 0.0,
                "full_retrieval_rate": patterns.full_retrieval_rate if patterns else 0.0,
                "search_rate": patterns.search_rate if patterns else 0.0,
            }
            if patterns
            else None,
        }

    # Telemetry endpoints (Data Flywheel)
    @app.get("/v1/telemetry", dependencies=[Depends(_require_loopback)])
    async def telemetry_stats():
        """Get telemetry statistics for the data flywheel.

        This endpoint exposes privacy-preserving telemetry data that powers
        the data flywheel - learning optimal compression strategies across
        tool types based on usage patterns.

        What's collected (anonymized):
        - Tool output structure patterns (field types, not values)
        - Compression decisions and ratios
        - Retrieval patterns (rate, type, not content)
        - Strategy effectiveness

        What's NOT collected:
        - Actual data values
        - User identifiers
        - Queries or search terms
        - File paths or tool names (hashed by default)
        """
        telemetry = get_telemetry_collector()
        return telemetry.get_stats()

    @app.get("/v1/telemetry/export", dependencies=[Depends(_require_loopback)])
    async def telemetry_export():
        """Export full telemetry data for aggregation.

        This endpoint exports all telemetry data in a format suitable for
        cross-user aggregation. The data is privacy-preserving - no actual
        values are included, only structural patterns and statistics.

        Use this for:
        - Building a central learning service
        - Sharing learned patterns across instances
        - Analysis and debugging
        """
        telemetry = get_telemetry_collector()
        return telemetry.export_stats()

    @app.post(
        "/v1/telemetry/import",
        dependencies=[Depends(_require_loopback), Depends(_require_same_origin)],
    )
    async def telemetry_import(request: Request):
        """Import telemetry data from another source.

        This allows merging telemetry from multiple sources for cross-user
        learning. The imported data is merged with existing statistics.

        Request body: Telemetry export data from /v1/telemetry/export
        """
        telemetry = get_telemetry_collector()
        data = await request.json()
        telemetry.import_stats(data)
        return {"status": "imported", "current_stats": telemetry.get_stats()}

    @app.get("/v1/telemetry/tools", dependencies=[Depends(_require_loopback)])
    async def telemetry_tools():
        """Get telemetry statistics for all tracked tool signatures.

        Returns statistics per tool signature (anonymized), including:
        - Compression ratios and strategy usage
        - Retrieval rates (high = compression too aggressive)
        - Learned recommendations
        """
        telemetry = get_telemetry_collector()
        all_stats = telemetry.get_all_tool_stats()
        return {
            "tool_count": len(all_stats),
            "tools": {sig_hash: stats.to_dict() for sig_hash, stats in all_stats.items()},
        }

    @app.get("/v1/telemetry/tools/{signature_hash}", dependencies=[Depends(_require_loopback)])
    async def telemetry_tool_detail(signature_hash: str):
        """Get detailed telemetry for a specific tool signature.

        Includes learned recommendations if enough data has been collected.
        """
        telemetry = get_telemetry_collector()
        stats = telemetry.get_tool_stats(signature_hash)
        recommendations = telemetry.get_recommendations(signature_hash)

        if stats is None:
            raise HTTPException(
                status_code=404, detail=f"No telemetry found for signature: {signature_hash}"
            )

        return {
            "signature_hash": signature_hash,
            "stats": stats.to_dict(),
            "recommendations": recommendations,
        }

    # TOIN (Tool Output Intelligence Network) endpoints
    @app.get("/v1/toin/stats", dependencies=[Depends(_require_loopback)])
    async def toin_stats():
        """Get overall TOIN statistics.

        Returns aggregated statistics from the Tool Output Intelligence Network,
        which learns optimal compression strategies across all tool types.

        Response includes:
        - enabled: Whether TOIN is enabled
        - patterns_tracked: Number of unique tool patterns being tracked
        - total_compressions: Total compression events recorded
        - total_retrievals: Total retrieval events recorded
        - global_retrieval_rate: Overall retrieval rate (high = compression too aggressive)
        - patterns_with_recommendations: Patterns with enough data for recommendations
        """
        toin = get_toin()
        return toin.get_stats()

    @app.get("/v1/toin/patterns", dependencies=[Depends(_require_loopback)])
    async def toin_patterns(limit: int = 20):
        """List TOIN patterns with most samples.

        Returns patterns sorted by sample_size descending. Use this to see
        which tool types have the most data and their learned behaviors.

        Query params:
            limit: Maximum number of patterns to return (default 20)

        Response includes for each pattern:
        - hash: Full aggregation key identifying one scoped tool pattern
        - compressions: Total compression events
        - retrievals: Total retrieval events
        - retrieval_rate: Percentage of compressions that triggered retrieval
        - confidence: Confidence level in recommendations (0.0-1.0)
        - skip_recommended: Whether TOIN recommends skipping compression
        - optimal_max_items: Learned optimal max_items setting
        """
        toin = get_toin()
        exported = toin.export_patterns()
        patterns_data = exported.get("patterns", {})

        # Convert to list and sort by sample_size
        patterns_list = []
        for sig_hash, pattern_dict in patterns_data.items():
            sample_size = pattern_dict.get("sample_size", 0)
            total_compressions = pattern_dict.get("total_compressions", 0)
            total_retrievals = pattern_dict.get("total_retrievals", 0)
            retrieval_rate = (
                total_retrievals / total_compressions if total_compressions > 0 else 0.0
            )

            patterns_list.append(
                {
                    "hash": sig_hash,
                    "compressions": total_compressions,
                    "retrievals": total_retrievals,
                    "retrieval_rate": f"{retrieval_rate:.1%}",
                    "confidence": round(pattern_dict.get("confidence", 0.0), 3),
                    "skip_recommended": pattern_dict.get("skip_compression_recommended", False),
                    "optimal_max_items": pattern_dict.get("optimal_max_items", 20),
                    "sample_size": sample_size,
                }
            )

        # Sort by sample_size descending
        patterns_list.sort(key=lambda p: p["sample_size"], reverse=True)

        # Remove sample_size from output (used only for sorting)
        for p in patterns_list:
            del p["sample_size"]

        return patterns_list[:limit]

    @app.get("/v1/toin/pattern/{hash_prefix:path}", dependencies=[Depends(_require_loopback)])
    async def toin_pattern_detail(hash_prefix: str):
        """Get detailed TOIN pattern info by the listed identifier or a unique prefix.

        Pass the ``hash`` returned by ``/v1/toin/patterns`` for an exact
        lookup. A shorter aggregation-key prefix is accepted only when it
        identifies one pattern; ambiguous prefixes return 409.

        Response: Learned statistics without query text or field semantics.
        """
        toin = get_toin()
        exported = toin.export_patterns()
        patterns_data = exported.get("patterns", {})

        pattern_dict = patterns_data.get(hash_prefix)
        if pattern_dict is None:
            matches = (
                pattern for key, pattern in patterns_data.items() if key.startswith(hash_prefix)
            )
            pattern_dict = next(matches, None)
            if next(matches, None) is not None:
                raise HTTPException(
                    status_code=409,
                    detail="Ambiguous TOIN pattern prefix; use a full hash from /v1/toin/patterns",
                )
        if pattern_dict is not None:
            # Keep query text, field semantics, and internal learning state private.
            return {
                "compressions": pattern_dict.get("total_compressions", 0),
                "retrievals": pattern_dict.get("total_retrievals", 0),
                "retrieval_rate": pattern_dict.get("retrieval_rate", 0.0),
                "confidence": pattern_dict.get("confidence", 0.0),
                "skip_recommended": pattern_dict.get("skip_compression_recommended", False),
                "optimal_max_items": pattern_dict.get("optimal_max_items", 20),
            }

        raise HTTPException(
            status_code=404, detail=f"No TOIN pattern found with hash starting with: {hash_prefix}"
        )

    @app.get("/v1/retrieve/{hash_key}", dependencies=[Depends(_require_loopback)])
    async def ccr_retrieve_get(hash_key: str):
        """GET version of CCR retrieve for easier testing."""
        store = get_compression_store()
        entry_status = store.get_entry_status(hash_key, clean_expired=True)

        if entry_status["status"] != "available":
            raise HTTPException(
                status_code=404,
                detail=format_retrieval_miss_detail(entry_status),
            )

        # Retrieval is by hash: always return the full original content.
        entry = store.retrieve(hash_key)
        if entry:
            return {
                "hash": hash_key,
                "original_content": entry.original_content,
                "original_tokens": entry.original_tokens,
                "original_item_count": entry.original_item_count,
                "compressed_item_count": entry.compressed_item_count,
                "tool_name": entry.tool_name,
                "retrieval_count": entry.retrieval_count,
            }
        raise HTTPException(
            status_code=404,
            detail=format_retrieval_miss_detail(
                store.get_entry_status(hash_key, clean_expired=True)
            ),
        )

    # CCR Tool Call Handler - for agent frameworks to call when LLM uses headroom_retrieve
    @app.post(
        "/v1/retrieve/tool_call",
        dependencies=[Depends(_require_loopback), Depends(_require_same_origin)],
    )
    async def ccr_handle_tool_call(request: Request):
        """Handle a CCR tool call from an LLM response.

        This endpoint accepts tool call formats from various providers and returns
        a properly formatted tool result. Agent frameworks can use this to handle
        CCR tool calls without implementing the retrieval logic themselves.

        Request body (Anthropic format):
            {
                "tool_call": {
                    "id": "toolu_123",
                    "name": "headroom_retrieve",
                    "input": {"hash": "abc123"}
                },
                "provider": "anthropic"
            }

        Request body (OpenAI format):
            {
                "tool_call": {
                    "id": "call_123",
                    "function": {
                        "name": "headroom_retrieve",
                        "arguments": "{\"hash\": \"abc123\"}"
                    }
                },
                "provider": "openai"
            }

        Response:
            {
                "tool_result": {...},  # Formatted for the provider
                "success": true,
                "data": {...}  # Raw retrieval data
            }
        """
        data = await request.json()
        tool_call = data.get("tool_call", {})
        provider = data.get("provider", "anthropic")

        # Parse the tool call
        hash_key = parse_tool_call(tool_call, provider)

        if hash_key is None:
            raise HTTPException(
                status_code=400, detail=f"Invalid tool call or not a {CCR_TOOL_NAME} call"
            )

        # Perform retrieval
        store = get_compression_store()
        entry_status = store.get_entry_status(hash_key, clean_expired=True)

        if entry_status["status"] != "available":
            retrieval_data = {
                "error": format_retrieval_miss_detail(entry_status),
                "hash": hash_key,
                "status": entry_status["status"],
                "ttl_seconds": entry_status.get("ttl_seconds", entry_status["default_ttl_seconds"]),
            }
        else:
            # Retrieval is by hash: always return the full original content.
            entry = store.retrieve(hash_key)
            if entry:
                retrieval_data = retrieval_payload(
                    hash_key,
                    entry.original_content,
                    parse_tool_arguments(tool_call, provider),
                    original_item_count=entry.original_item_count,
                    compressed_item_count=entry.compressed_item_count,
                )
            else:
                miss_status = store.get_entry_status(hash_key, clean_expired=True)
                retrieval_data = {
                    "error": format_retrieval_miss_detail(miss_status),
                    "hash": hash_key,
                    "status": miss_status["status"],
                    "ttl_seconds": miss_status.get(
                        "ttl_seconds", miss_status["default_ttl_seconds"]
                    ),
                }

        # Format tool result for provider
        tool_call_id = tool_call.get("id", "")
        result_content = json.dumps(retrieval_data, indent=2)

        if provider == "anthropic":
            tool_result = {
                "type": "tool_result",
                "tool_use_id": tool_call_id,
                "content": result_content,
            }
        elif provider == "openai":
            tool_result = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result_content,
            }
        else:
            tool_result = {
                "tool_call_id": tool_call_id,
                "content": result_content,
            }

        return {
            "tool_result": tool_result,
            "success": "error" not in retrieval_data,
            "data": retrieval_data,
        }

    # Compression-only endpoint (for TypeScript SDK and other HTTP clients).
    # Loopback-only by default (guard added in #1537). An operator can opt in to
    # network access for an authorized in-network sidecar/gateway (e.g. Kong,
    # LiteLLM) on a trusted network by setting HEADROOM_COMPRESS_ALLOW_REMOTE=1,
    # which drops ONLY this route's loopback dependency. Inbound auth
    # (HEADROOM_PROXY_TOKEN via _security_gate) and network scoping still apply;
    # all other _require_loopback routes are unaffected. Unset/false preserves
    # today's loopback-only behavior.
    _compress_dependencies = (
        []
        if _get_env_bool("HEADROOM_COMPRESS_ALLOW_REMOTE", False)
        else [Depends(_require_loopback_or_container_gateway)]
    )

    gateway_store = proxy.gateway_retrieval

    def _gateway_owner(request: Request) -> str:
        from headroom.ccr_http import request_owner

        owner = request_owner(request)
        if not getattr(request.state, "proxy_authenticated", False) or owner is None:
            raise HTTPException(status_code=403, detail="Authenticated gateway user required")
        return owner

    if gateway_store is not None:
        from fastapi import Query

        @app.get("/v1/ccr/{handle}", dependencies=_compress_dependencies)
        async def gateway_read(
            request: Request,
            handle: str,
            offset: int = Query(0, ge=0),
            limit: int | None = Query(None, ge=1, le=16777216),
        ):
            owner = _gateway_owner(request)
            data = await asyncio.to_thread(gateway_store.read, owner, handle, offset, limit)
            headers = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
            if data is None:
                return Response(status_code=404, headers=headers)
            return Response(data, media_type="application/octet-stream", headers=headers)

    @app.post("/v1/compress", dependencies=_compress_dependencies)
    async def compress_messages(request: Request):
        if gateway_store is not None:
            with gateway_store.bind_owner(_gateway_owner(request)):
                return await proxy.handle_compress(request)
        return await proxy.handle_compress(request)

    # Sidecar-mode usage relay: same exposure policy as /v1/compress — the two
    # form one contract (compress returns the bytes, usage reports what the
    # provider said about them), so they must be reachable from the same place.
    @app.post("/v1/usage", dependencies=_compress_dependencies)
    async def compress_usage(request: Request):
        if gateway_store is not None:
            with gateway_store.bind_owner(_gateway_owner(request)):
                return await proxy.handle_compress_usage(request)
        return await proxy.handle_compress_usage(request)

    # Contracts layered on /v1/compress install through the compress-turn seam
    # (headroom/proxy/compress_turn.py). The gateway turn contract is built in
    # and on by default; it adds /v1/compress/response under the same exposure
    # policy as /v1/compress. A third-party contract's install(app, config)
    # can read the policy from app.state.compress_route_dependencies.
    app.state.compress_route_dependencies = list(_compress_dependencies)
    from headroom.proxy.gateway_extension import install_builtin as _install_gateway_contract

    _install_gateway_contract(app, config, route_dependencies=_compress_dependencies)

    from headroom.ccr.context_mode import ContextMiddleware

    app.add_middleware(ContextMiddleware)  # passes through outside context mode
    register_provider_routes(app, proxy)
    # Register last so this raw ASGI middleware is outermost and covers the
    # complete response body, including responses produced by other middleware.
    app.add_middleware(ActivityMiddleware, proxy=proxy)

    return app


def _json_ready(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_ready(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_json_ready(item) for item in value]
    return value


def _proxy_config_payload(config: ProxyConfig) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for field in fields(config):
        if field.name == "rollout":
            assert config.rollout is not None
            payload["_rollout_snapshot"] = config.rollout.to_internal_dict()
            continue
        value = _json_ready(getattr(config, field.name))
        try:
            json.dumps(value)
        except TypeError:
            continue
        payload[field.name] = value
    return payload


_SETTINGS_CONFIG_ALIASES: dict[str, str] = {
    "workers": "worker_processes",
    "rpm": "rate_limit_requests_per_minute",
    "tpm": "rate_limit_tokens_per_minute",
    "budget": "budget_limit_usd",
    "log_messages": "log_full_messages",
    "ccr_inline_resolve": "ccr_resolve_markers_inline",
    "subscription_poll_interval": "subscription_poll_interval_s",
    "request_timeout": "request_timeout_seconds",
    "min_evidence": "traffic_learning_min_evidence",
    "memory_project_root": "memory_project_root_override",
    "memory_project_key": "memory_project_key_strategy",
    "anthropic_base_url": "anthropic_api_url",
    "openai_base_url": "openai_api_url",
    "region": "bedrock_region",
}


def _settings_runtime_values(config: ProxyConfig) -> dict[str, Any]:
    """Project the live proxy config onto the curated settings registry."""
    from headroom import settings_store

    values: dict[str, Any] = {}
    for setting in settings_store.SETTINGS:
        attribute = _SETTINGS_CONFIG_ALIASES.get(setting.key, setting.key)
        if not hasattr(config, attribute):
            continue
        value = getattr(config, attribute)
        if setting.secret and value in (None, ""):
            continue
        if isinstance(value, set | frozenset):
            value = ",".join(sorted(value))
        values[setting.key] = value

    values.update(
        {
            "no_ccr": not (
                config.ccr_inject_tool or config.ccr_inject_marker or config.ccr_handle_responses
            ),
            "no_ccr_proactive_expansion": not config.ccr_proactive_expansion,
            "no_subscription_tracking": not config.subscription_tracking_enabled,
            "no_memory_tools": not config.memory_inject_tools,
            "no_memory_context": not config.memory_inject_context,
        }
    )
    return values


def _write_worker_secrets(payload: dict[str, Any]) -> Path | None:
    """Move the credential fields out of ``payload`` into an owner-only file.

    Returns the file's path, or None when the config holds no credential.
    """
    secrets = {name: payload.pop(name) for name in PROXY_CONFIG_SECRET_FIELDS if payload.get(name)}
    if not secrets:
        return None
    # mkstemp creates the file with mode 0600.
    fd, raw_path = tempfile.mkstemp(prefix="headroom-proxy-config-", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(secrets, fh)
    return Path(raw_path)


def _read_worker_secrets() -> dict[str, Any]:
    """Read the credentials the parent wrote for this worker.

    Raises instead of returning nothing when the file is named but unreadable:
    a worker that fell back to env defaults would come up without the proxy
    token while still bound to the parent's host.
    """
    path = os.environ.get(_MULTI_WORKER_SECRETS_ENV)
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            values = json.load(fh)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(
            f"Worker cannot read its credentials file {path!r} ({type(exc).__name__}). "
            "The parent proxy writes it at startup and removes it on exit; restart the proxy."
        ) from exc
    if not isinstance(values, dict):
        raise ConfigurationError(
            f"Worker credentials file {path!r} does not hold a JSON object; restart the proxy."
        )
    return values


def _proxy_config_from_env() -> ProxyConfig:
    raw_config = os.environ.get(_MULTI_WORKER_CONFIG_ENV)
    if raw_config:
        worker_secrets = _read_worker_secrets()
        try:
            values = json.loads(raw_config)
            if not isinstance(values, dict):
                raise TypeError("proxy config JSON must be an object")
            values.update(worker_secrets)
            if "_rollout_snapshot" in values:
                rollout_value = values.pop("_rollout_snapshot")
                from headroom.rollout import RolloutSnapshot

                values["rollout"] = RolloutSnapshot.from_internal_dict(rollout_value)
            # _json_ready serializes sets as arrays. Restore the field types
            # before the worker merges tool names with the router's defaults.
            for key in ("profile_seeded_env_keys", "protect_tool_results"):
                if key in values:
                    values[key] = frozenset(values[key])
            for key in ("exclude_tools", "compressors"):
                if values.get(key) is not None:
                    values[key] = set(values[key])
            return ProxyConfig(**values)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            logger.warning(
                "Invalid %s; falling back to HEADROOM_* env vars", _MULTI_WORKER_CONFIG_ENV
            )

    from headroom.rollout import resolve_rollout

    rollout = resolve_rollout()
    return ProxyConfig(
        rollout=rollout,
        host=_get_env_str("HEADROOM_HOST", "127.0.0.1"),
        port=_get_env_int("HEADROOM_PORT", 8787),
        uds=os.environ.get("HEADROOM_UDS") or None,
        openai_api_url=os.environ.get("OPENAI_TARGET_API_URL"),
        anthropic_api_url=os.environ.get("ANTHROPIC_TARGET_API_URL"),
        anthropic_buffered_request_timeout_seconds=_get_env_int(
            "HEADROOM_ANTHROPIC_BUFFERED_REQUEST_TIMEOUT_SECONDS",
            600,
            min_value=1,
        ),
        write_timeout_seconds=_get_env_int(
            "HEADROOM_WRITE_TIMEOUT_SECONDS",
            150,
            min_value=1,
        ),
        upstream_tcp_keepalive_seconds=_get_env_int(
            "HEADROOM_UPSTREAM_TCP_KEEPALIVE_SECONDS",
            30,
            min_value=0,
        ),
        upstream_watchdog_seconds=_get_env_int(
            "HEADROOM_UPSTREAM_WATCHDOG_SECONDS",
            DEFAULT_UPSTREAM_WATCHDOG_SECONDS,
            min_value=0,
        ),
        buffered_ccr_grace_seconds=_get_env_float(
            "HEADROOM_BUFFERED_CCR_GRACE_SECONDS",
            DEFAULT_BUFFERED_CCR_GRACE_SECONDS,
        ),
        ccr_buffered_chat_streaming=_get_env_bool("HEADROOM_CCR_BUFFERED_CHAT_STREAMING", False),
        ccr_inject_system_instructions=(
            False
            if (
                _get_env_bool("HEADROOM_NO_CCR", False) or _get_env_bool("HEADROOM_LOSSLESS", False)
            )
            else _get_env_bool("HEADROOM_CCR_INJECT_SYSTEM_INSTRUCTIONS", False)
        ),
        vertex_api_url=os.environ.get("VERTEX_TARGET_API_URL"),
        omlx_target_api_url=resolve_omlx_target_api_url(environ=os.environ),
        backend=_get_env_str("HEADROOM_BACKEND", "anthropic"),
        bedrock_region=_get_env_str("HEADROOM_BEDROCK_REGION", "us-west-2"),
        bedrock_profile=os.environ.get("AWS_PROFILE"),
        bedrock_api_url=os.environ.get("BEDROCK_TARGET_API_URL"),
        factory_api_url=os.environ.get("FACTORY_TARGET_API_URL"),
        anyllm_provider=_get_env_str("HEADROOM_ANYLLM_PROVIDER", "openai"),
        disable_kompress=_get_env_bool("HEADROOM_DISABLE_KOMPRESS", False),
        disable_kompress_fallback=_get_env_bool("HEADROOM_DISABLE_KOMPRESS_FALLBACK", False),
        disable_kompress_anthropic=_get_env_optional_bool("HEADROOM_DISABLE_KOMPRESS_ANTHROPIC"),
        disable_kompress_openai=_get_env_optional_bool("HEADROOM_DISABLE_KOMPRESS_OPENAI"),
        force_kompress_all=_get_env_bool("HEADROOM_FORCE_KOMPRESS_ALL", False),
        lossless=_get_env_bool("HEADROOM_LOSSLESS", False),
        compress_passthrough=_get_env_bool("HEADROOM_COMPRESS_PASSTHROUGH", False),
        max_connections=_get_env_int("HEADROOM_MAX_CONNECTIONS", 500),
        max_keepalive_connections=_get_env_int("HEADROOM_MAX_KEEPALIVE", 100),
        keepalive_expiry=_get_env_float("HEADROOM_KEEPALIVE_EXPIRY", 90.0),
        http2=_get_env_bool("HEADROOM_HTTP2", True),
        http_proxy=os.environ.get("HEADROOM_HTTP_PROXY") or None,
        periodic_toin_stats_enabled=_get_env_bool("HEADROOM_PERIODIC_TOIN_STATS", True),
        periodic_malloc_trim_enabled=_get_env_bool(
            "HEADROOM_MALLOC_TRIM", default_periodic_malloc_trim()
        ),
        malloc_trim_interval_seconds=_get_env_int("HEADROOM_MALLOC_TRIM_INTERVAL_SECONDS", 60),
        proxy_token=os.environ.get("HEADROOM_PROXY_TOKEN") or None,
        offline=_get_env_bool("HEADROOM_OFFLINE", False),
        # Default mode is CACHE (Headroom's coding posture): delta-only compression
        # at ~0 prefix-cache busts. HEADROOM_MODE overrides.
        mode=normalize_proxy_mode(_get_env_str("HEADROOM_MODE", PROXY_MODE_CACHE)),
        # Default savings profile is "coding" so proxy_pipeline_kwargs applies its
        # posture (compress_user, protect_recent, min_tokens). HEADROOM_SAVINGS_PROFILE
        # overrides.
        savings_profile=os.environ.get("HEADROOM_SAVINGS_PROFILE") or "coding",
        compress_user_messages=_get_env_optional_bool("HEADROOM_COMPRESS_USER_MESSAGES"),
        read_maturation=rollout.is_enabled("read_maturation"),
        read_maturation_quiesce_turns=_get_env_int("HEADROOM_READ_MATURATION_QUIESCE_TURNS", 5),
        read_maturation_max_hold_turns=_get_env_int("HEADROOM_READ_MATURATION_MAX_HOLD_TURNS", 25),
        read_maturation_min_size_bytes=_get_env_int(
            "HEADROOM_READ_MATURATION_MIN_SIZE_BYTES", 2048
        ),
        model_router=ModelRouterConfig.from_env(
            os.environ.get("HEADROOM_MODEL_ROUTER_ENABLED"),
            os.environ.get("HEADROOM_MODEL_ROUTES"),
            os.environ.get("HEADROOM_MODEL_ROUTER_LOG_ONLY"),
        ),
    )


def create_app_from_env() -> FastAPI:
    # Seed the coding-profile defaults into the process env BEFORE reading config,
    # so the uvicorn factory launch gets Headroom's out-of-box posture (cache mode,
    # tool-search, dedupe, read protection, …). setdefault → explicit env wins.
    from headroom import presets
    from headroom.agent_savings import seed_proxy_env_defaults

    # A uvicorn worker inherits the parent's preset; a factory launched
    # directly (uvicorn --factory) applies HEADROOM_PRESET here.
    presets.apply_preset()
    presets.log_active_preset()
    seeded_env_keys = seed_proxy_env_defaults()
    config = _proxy_config_from_env()
    # HEADROOM_STATELESS (or a stateless preset) must also stop file logging.
    from headroom.paths import process_is_stateless

    config.stateless = config.stateless or process_is_stateless()
    config.profile_seeded_env_keys = frozenset(
        set(config.profile_seeded_env_keys) | set(seeded_env_keys)
    )
    return create_app(config)


def _get_code_aware_banner_status(config: ProxyConfig) -> str:
    """Get code-aware compression status line for banner."""
    if config.code_aware_enabled:
        if is_tree_sitter_available():
            return "ENABLED  (AST-based)"
        else:
            return "NOT INSTALLED (pip install headroom-ai[code])"
    else:
        if is_tree_sitter_available():
            return "DISABLED (--code-aware or HEADROOM_CODE_AWARE_ENABLED=1 to enable)"
        return "DISABLED  (install headroom-ai[code] to enable)"


def _configure_windows_uvicorn_loop(uvicorn_kwargs: dict[str, Any]) -> None:
    """Select a Windows-safe asyncio loop for uvicorn across versions.

    ProactorEventLoop can close the listening socket on transient AcceptEx
    failures (for example WinError 64 from keep-alive RSTs). SelectorEventLoop
    keeps accept errors scoped to the connection.

    uvicorn >= 0.36 resolves ``asyncio:SelectorEventLoop`` as a custom loop
    factory import path. Older uvicorn only accepts built-in loop names and
    raises KeyError for that value, so we set the selector policy instead.
    """
    import uvicorn as _uvicorn

    if hasattr(_uvicorn.config.Config, "get_loop_factory"):
        uvicorn_kwargs["loop"] = "asyncio:SelectorEventLoop"
    else:
        policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy_cls is not None:
            asyncio.set_event_loop_policy(policy_cls())


def run_server(
    config: ProxyConfig | None = None,
    workers: int = 1,
    limit_concurrency: int = 1000,
    print_banner: bool = True,
):
    """Run the proxy server.

    Args:
        config: Proxy configuration
        workers: Number of worker processes (use N for multi-core scaling)
        limit_concurrency: Max concurrent connections before 503 response
        print_banner: When False, skip the legacy ASCII banner. The
            Click CLI (`headroom proxy`) prints its own startup banner
            before calling this — printing a second banner here is the
            "dual banner" UX issue. Direct `python -m headroom.proxy.server`
            still gets the banner since it has no other startup output.
    """
    if not FASTAPI_AVAILABLE:
        print("ERROR: FastAPI required. Install: pip install fastapi uvicorn httpx")
        sys.exit(1)

    # Seed the request-time coding-profile toggles (tool-search, dedupe, read
    # protection, lossless→lossy, block-char floor) into the
    # process env before serving, so downstream per-request readers pick them up.
    # Done here (not in the CLI command) so unit tests that mock run_server never
    # mutate os.environ. setdefault → explicit env still wins. MODE / profile are
    # already resolved into `config` above via their inline defaults.
    from headroom.agent_savings import seed_proxy_env_defaults

    seeded_env_keys = seed_proxy_env_defaults()

    config = config or ProxyConfig()
    config.profile_seeded_env_keys = frozenset(
        set(config.profile_seeded_env_keys) | set(seeded_env_keys)
    )

    # A shared retrieval/session store with --stateless stops the parent
    # here; a worker that raised in create_app would be respawned forever.
    from headroom import paths as _hr_paths
    from headroom.cache.compression_store import refuse_shared_store_when_stateless

    try:
        refuse_shared_store_when_stateless(config.stateless or _hr_paths.process_is_stateless())
    except ConfigurationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)

    # Refuse an unacknowledged open bind here, before uvicorn forks, so the
    # operator gets one error and an exit code instead of N workers crashing
    # in create_app. create_app enforces the same policy for embedders.
    from headroom.proxy.bind_policy import evaluate_bind_policy

    _bind = evaluate_bind_policy(config.host, config.proxy_token)
    if _bind.refused:
        print(f"ERROR: {_bind.message()}", file=sys.stderr)
        sys.exit(2)
    # Same for HEADROOM_STATE: uvicorn respawns a worker that fails in
    # create_app, so a bad combination must stop the parent instead.
    from headroom import paths as _hr_paths

    try:
        _state = _hr_paths.state_level()
        if _state != "full":
            _check_state_level(config, _state)
    except ConfigurationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    # Refuse cc-switch + --uds before binding the socket or spawning workers, otherwise uvicorn forks workers that each fail in create_app.
    from headroom.proxy.cc_switch_reconciler import refuse_unix_socket_listener

    refuse_unix_socket_listener(config.uds)
    if workers < 1:
        raise ValueError("workers must be >= 1")
    config.worker_processes = workers
    code_aware_status = _get_code_aware_banner_status(config)

    # Format connection pool info
    pool_info = f"max={config.max_connections}, keepalive={config.max_keepalive_connections}"
    http2_status = "ENABLED" if (config.http2 and not config.http_proxy) else "DISABLED"

    backend_status = format_backend_status(
        backend=config.backend,
        anyllm_provider=config.anyllm_provider,
        bedrock_region=config.bedrock_region,
    )

    # Resolve upstream API targets for display in the banner (#583).
    api_targets = resolve_api_targets(config.provider_api_overrides)

    # Validate the socket path read-only before the banner, so a bad path is a
    # one-line error rather than a traceback under a banner announcing a listener.
    if config.uds:
        from headroom.proxy.uds import validate_uds_path

        uds_display = validate_uds_path(config.uds)
        # No per-agent recipe on a socket bind; see uds.socket_usage_lines().
        listen_display = f"unix:{uds_display}"
        usage_label = "Client:     "
        usage_display = "must support HTTP over a Unix socket natively"
    else:
        listen_display = f"http://{config.host}:{config.port}"
        usage_label = "Claude Code:"
        usage_display = f"ANTHROPIC_BASE_URL=http://{config.host}:{config.port} claude"

    if print_banner:
        print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                      HEADROOM PROXY SERVER                           ║
╠══════════════════════════════════════════════════════════════════════╣
║  Version: 1.0.0                                                      ║
║  Listening: {listen_display:<57}║
║  Workers: {workers:<3}  Concurrency Limit: {limit_concurrency:<5}                          ║
║  Backend: {backend_status:<59}║
╠══════════════════════════════════════════════════════════════════════╣
║  UPSTREAM TARGETS:                                                   ║
║    Anthropic:  {api_targets.anthropic:<57}║
║    OpenAI:     {api_targets.openai:<57}║
║    Gemini:     {api_targets.gemini:<57}║
║    Cloud Code: {api_targets.cloudcode:<57}║
║    Vertex AI:  {api_targets.vertex:<57}║
╠══════════════════════════════════════════════════════════════════════╣
║  FEATURES:                                                           ║
║    Optimization:    {"ENABLED " if config.optimize else "DISABLED"}                                       ║
║    Caching:         {"ENABLED " if config.cache_enabled else "DISABLED"}   (TTL: {config.cache_ttl_seconds}s)                          ║
║    Rate Limiting:   {"ENABLED " if config.rate_limit_enabled else "DISABLED"}   ({config.rate_limit_requests_per_minute} req/min, {f"{config.rate_limit_tokens_per_minute:,}" if config.rate_limit_tokens_per_minute else "unlimited"} tok/min)       ║
║    Retry:           {"ENABLED " if config.retry_enabled else "DISABLED"}   (max {config.retry_max_attempts} attempts)                       ║
║    Cost Tracking:   {"ENABLED " if config.cost_tracking_enabled else "DISABLED"}   (budget: {"$" + str(config.budget_limit_usd) + "/" + config.budget_period if config.budget_limit_usd else "unlimited"})          ║
║    Code-Aware:      {code_aware_status:<52}║
║    HTTP/2:          {http2_status:<52}║
║    Conn Pool:       {pool_info:<52}║
╠══════════════════════════════════════════════════════════════════════╣
║  USAGE:                                                              ║
║    {usage_label}   {usage_display:<51}║
║    Cursor:        Set base URL in settings                           ║
╠══════════════════════════════════════════════════════════════════════╣
║  ENDPOINTS:                                                          ║
║    /livez                   Process liveness                         ║
║    /readyz                  Traffic readiness                        ║
║    /health                  Aggregate health                         ║
║    /stats                   Detailed statistics                      ║
║    /metrics                 Prometheus metrics                       ║
║    /cache/clear             Clear response cache                     ║
║    /v1/retrieve             CCR: Retrieve compressed content         ║
║    /v1/retrieve/stats       CCR: Compression store stats             ║
║    /v1/retrieve/tool_call   CCR: Handle LLM tool calls               ║
║    /v1/feedback             CCR: Feedback loop stats & patterns      ║
║    /v1/feedback/{{tool}}    CCR: Compression hints for a tool        ║
║    /v1/telemetry            Data flywheel: Telemetry stats           ║
║    /v1/telemetry/export     Data flywheel: Export for aggregation    ║
║    /v1/telemetry/tools      Data flywheel: Per-tool stats            ║
║    /v1/toin/stats           TOIN: Overall intelligence stats         ║
║    /v1/toin/patterns        TOIN: List learned patterns              ║
║    /v1/toin/pattern/{{hash}} TOIN: Pattern details by hash            ║
╚══════════════════════════════════════════════════════════════════════╝
""")

    uvicorn_error_logger = logging.getLogger("uvicorn.error")
    if not any(
        isinstance(item, _SuppressCancelledErrorFilter) for item in uvicorn_error_logger.filters
    ):
        uvicorn_error_logger.addFilter(_SuppressCancelledErrorFilter())

    app_target: Any
    uvicorn_kwargs: dict[str, Any] = {}
    worker_secrets_path: Path | None = None
    # Worker hand-off variables as they were before this run, restored on exit
    # so a later run in the same process starts from the same state.
    prior_worker_env = {
        name: os.environ.get(name) for name in (_MULTI_WORKER_CONFIG_ENV, _MULTI_WORKER_SECRETS_ENV)
    }
    if sys.platform == "win32":
        _configure_windows_uvicorn_loop(uvicorn_kwargs)
    uds_path: Path | None = None
    # Everything from here runs under the cleanup below: once the worker
    # secrets file exists, any startup failure (a bad --uds path, for
    # example) must still delete it and restore the hand-off variables.
    from contextlib import ExitStack

    try:
        with ExitStack() as stack:
            # Bind and listen before constructing the app or handing off to
            # uvicorn, so overlapping startups cannot probe ECONNREFUSED and
            # unlink this listener's socket while it is starting.
            bind_kwargs: dict[str, Any]
            if config.uds:
                from headroom.proxy.uds import prepare_uds_path, serving_uds

                uds_path = prepare_uds_path(config.uds)
                listener = stack.enter_context(serving_uds(uds_path))
                bind_kwargs = {"fd": listener.sock.fileno()}
            else:
                bind_kwargs = {"host": config.host, "port": config.port}

            if workers > 1:
                # CompressionCache and PrefixTracker are always per-worker instance vars.
                # Python CompressionStore defaults to InMemoryBackend (per-process), so
                # CCR markers written on worker A are invisible to worker B unless a
                # cross-worker backend is configured via HEADROOM_CCR_BACKEND.
                # See RUST_DEV.md -> "Multi-worker deployment -- CCR fragmentation".
                if os.environ.get("HEADROOM_CCR_BACKEND", "").strip():
                    logger.warning(
                        "Headroom is running with workers=%d. Compression cache, "
                        "prefix tracker, TOIN state, and CostTracker are all per-process; "
                        "multi-worker deployments produce avoidable cache busts and an "
                        "unstable dashboard 'Proxy $ Saved' hero tile (each /stats poll "
                        "hits a different worker's partial total) when sessions land on "
                        "different workers. Run --workers 1 or place a sticky-session load "
                        "balancer in front of multiple --workers 1 processes. "
                        "See RUST_DEV.md -> 'Multi-worker deployment -- CCR fragmentation'.",
                        workers,
                    )
                else:
                    logger.warning(
                        "Headroom is running with workers=%d. The in-memory CCR store, "
                        "compression cache (incl. off-path background compression), prefix "
                        "tracker, TOIN state, and CostTracker are all "
                        "per-process; multi-worker deployments produce silent CCR retrieval "
                        "failures, avoidable cache busts, and an unstable dashboard 'Proxy $ Saved' "
                        "hero tile (each /stats poll hits a different worker's partial total) when "
                        "sessions land on different workers. Set HEADROOM_CCR_BACKEND=sqlite for a "
                        "persistent cross-worker CCR store, run --workers 1, or place a "
                        "sticky-session load balancer in front of multiple --workers 1 processes. "
                        "See RUST_DEV.md -> 'Multi-worker deployment -- CCR fragmentation'.",
                        workers,
                    )
                worker_config = _proxy_config_payload(config)
                worker_secrets_path = _write_worker_secrets(worker_config)
                # A path left by an earlier run in this process names a deleted file.
                os.environ.pop(_MULTI_WORKER_SECRETS_ENV, None)
                if worker_secrets_path is not None:
                    os.environ[_MULTI_WORKER_SECRETS_ENV] = str(worker_secrets_path)
                os.environ[_MULTI_WORKER_CONFIG_ENV] = json.dumps(worker_config)
                app_target = "headroom.proxy.server:create_app_from_env"
                uvicorn_kwargs["factory"] = True
            else:
                app_target = create_app(config)

            # "warning" keeps the default terminal quiet (uvicorn's access log is one line
            # per request). It was previously hardcoded, which left deployed proxies with
            # no way to turn request logging on: operators diagnosing a production
            # incident could not see uvicorn's view of the traffic at all, with no env var
            # and no CLI flag to change it. Overridable now; the default is unchanged.
            uvicorn_log_level = _resolve_uvicorn_log_level()

            _run_uvicorn(
                app_target,
                bind_kwargs,
                workers,
                limit_concurrency,
                uvicorn_log_level,
                uvicorn_kwargs,
            )
    finally:
        if worker_secrets_path is not None:
            worker_secrets_path.unlink(missing_ok=True)
        if workers > 1:
            for name, value in prior_worker_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _run_uvicorn(
    app_target: Any,
    bind_kwargs: dict[str, Any],
    workers: int,
    limit_concurrency: int,
    log_level: str,
    uvicorn_kwargs: dict[str, Any],
) -> None:
    """Hand off to uvicorn. Split out so the bind target stays testable."""
    from headroom.proxy.uvicorn_logging import uvicorn_log_config

    uvicorn.run(
        app_target,
        **bind_kwargs,
        log_level=log_level,
        # uvicorn's own loggers do not propagate to the proxy's handlers, so
        # they get the same one-record-per-line formatting here.
        log_config=uvicorn_log_config(),
        workers=workers if workers > 1 else None,  # None = single process (default)
        limit_concurrency=limit_concurrency,
        # Defense-in-depth: the loopback guard for /debug/* endpoints trusts
        # request.client.host. uvicorn's ProxyHeadersMiddleware rewrites that
        # from X-Forwarded-For when FORWARDED_ALLOW_IPS is broader than the
        # default. Disabling proxy_headers here guarantees the guard sees the
        # real peer address regardless of env.
        proxy_headers=False,
        timeout_graceful_shutdown=10,
        **uvicorn_kwargs,
    )


def _get_env_bool(name: str, default: bool) -> bool:
    """Get boolean from environment variable."""
    val = os.environ.get(name)
    if val is None:
        return default
    return val.lower() in ("true", "1", "yes", "on")


def _get_env_optional_bool(name: str) -> bool | None:
    """Tristate boolean env var: unset/empty -> None, truthy -> True, falsy -> False."""
    val = os.environ.get(name)
    if val is None or val == "":
        return None
    return val.lower() in ("true", "1", "yes", "on")


def _get_env_int(name: str, default: int, *, min_value: int | None = None) -> int:
    """Get integer from environment variable."""
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        parsed = int(val)
    except ValueError:
        return default
    if min_value is not None and parsed < min_value:
        return default
    return parsed


def _positive_int_arg(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _get_env_float(name: str, default: float) -> float:
    """Get float from environment variable."""
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _get_env_str(name: str, default: str) -> str:
    """Get string from environment variable."""
    return os.environ.get(name, default)


# uvicorn rejects anything outside this set with a KeyError during startup, so an
# operator typo in HEADROOM_LOG_LEVEL must not be able to stop the proxy booting.
_UVICORN_LOG_LEVELS = frozenset({"critical", "error", "warning", "info", "debug", "trace"})
_UVICORN_LOG_LEVEL_DEFAULT = "warning"


def _resolve_uvicorn_log_level() -> str:
    """Resolve uvicorn's log level from ``HEADROOM_LOG_LEVEL``.

    Falls back to the previous hardcoded default on an unset or unrecognized
    value, warning loudly rather than failing the boot.
    """
    raw = _get_env_str("HEADROOM_LOG_LEVEL", _UVICORN_LOG_LEVEL_DEFAULT).strip().lower()
    if raw in _UVICORN_LOG_LEVELS:
        return raw
    logger.warning(
        "Ignoring unrecognized HEADROOM_LOG_LEVEL=%r; using %r. Valid values: %s",
        raw,
        _UVICORN_LOG_LEVEL_DEFAULT,
        ", ".join(sorted(_UVICORN_LOG_LEVELS)),
    )
    return _UVICORN_LOG_LEVEL_DEFAULT


def _parse_exclude_tools(cli_excludes: str | None) -> set[str]:
    """Parse extra never-compress tool names from CLI args and env var.

    Both --exclude-tools and HEADROOM_EXCLUDE_TOOLS are comma-separated
    (e.g. "WebSearch,WebFetch"). Each name is added in both original and
    lowercase form for case-insensitive matching, mirroring
    DEFAULT_EXCLUDE_TOOLS. Unset/empty -> empty set (DEFAULT_EXCLUDE_TOOLS
    used unchanged). Entries may contain glob patterns (e.g. "mcp__*"); see
    config.is_tool_excluded for the matching semantics.
    """
    raw = ",".join(s for s in (cli_excludes, os.environ.get("HEADROOM_EXCLUDE_TOOLS")) if s)
    names: set[str] = set()
    for entry in raw.split(","):
        name = entry.strip()
        if name:
            names.add(name)
            names.add(name.lower())
    return names


def _parse_csv_tools(raw: str | None) -> set[str]:
    """Parse a bare CSV tool-name string without merging HEADROOM_EXCLUDE_TOOLS."""
    names: set[str] = set()
    if not raw:
        return names
    for entry in raw.split(","):
        name = entry.strip()
        if name:
            names.add(name)
            names.add(name.lower())
    return names


def _parse_tool_profiles(cli_profiles: list[str]) -> dict[str, Any]:
    """Parse tool profiles from CLI args and HEADROOM_TOOL_PROFILES env var.

    Format: ToolName:level (e.g., Grep:conservative, Bash:moderate)
    Env var format: comma-separated (e.g., "Grep:conservative,Bash:moderate")

    Returns:
        Dict mapping tool names to CompressionProfile instances.
    """
    from headroom.config import PROFILE_PRESETS, CompressionProfile

    profiles: dict[str, CompressionProfile] = {}
    raw_entries: list[str] = list(cli_profiles)

    # Also check env var
    env_val = os.environ.get("HEADROOM_TOOL_PROFILES", "")
    if env_val:
        raw_entries.extend(e.strip() for e in env_val.split(",") if e.strip())

    for entry in raw_entries:
        if ":" not in entry:
            logger.warning("Invalid tool profile format (expected ToolName:level): %s", entry)
            continue
        tool_name, level = entry.split(":", 1)
        tool_name = tool_name.strip()
        level = level.strip().lower()

        if level in PROFILE_PRESETS:
            profiles[tool_name] = PROFILE_PRESETS[level]
        else:
            logger.warning(
                "Unknown profile level '%s' for tool '%s'. Use: conservative, moderate, aggressive",
                level,
                tool_name,
            )

    return profiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Headroom Proxy Server")

    # Server
    # No argparse defaults for the TCP address, so an explicit value can be told
    # apart from the default and refused alongside --uds; ProxyConfig owns them.
    parser.add_argument("--host", default=None, help="Host to bind to (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Port to bind to (default: 8787)")
    parser.add_argument(
        "--uds",
        default=None,
        metavar="PATH",
        help=(
            "Serve on a Unix domain socket at PATH instead of a TCP host and port. "
            "POSIX only. Cannot be combined with --host/--port or HEADROOM_HOST/HEADROOM_PORT."
        ),
    )
    parser.add_argument(
        "--openai-api-url", help=f"Custom OpenAI API URL (default: {DEFAULT_OPENAI_API_URL})"
    )
    parser.add_argument(
        "--anthropic-api-url",
        help=f"Custom Anthropic API URL (default: {DEFAULT_ANTHROPIC_API_URL})",
    )
    parser.add_argument(
        "--anthropic-buffered-request-timeout-seconds",
        type=_positive_int_arg,
        default=600,
        help=(
            "Anthropic buffered read timeout in seconds for non-streaming "
            "message and batch paths (default: 600)"
        ),
    )
    parser.add_argument(
        "--vertex-api-url",
        help=f"Custom Vertex AI regional API URL (default: {DEFAULT_VERTEX_API_URL})",
    )
    parser.add_argument(
        "--omlx-api-url",
        help="Custom local oMLX API URL (env: HEADROOM_OMLX_BASE_URL or OMLX_TARGET_API_URL)",
    )

    # Backend (anthropic direct, bedrock, openrouter, anyllm, or litellm-<provider>)
    parser.add_argument(
        "--backend",
        default="anthropic",
        help=(
            "Backend: 'anthropic' (direct), 'bedrock' (AWS), 'openrouter', "
            "'anyllm' (any-llm), or 'litellm-<provider>' (e.g., litellm-hosted_vllm, litellm-vertex)"
        ),
    )
    parser.add_argument(
        "--bedrock-region",
        default="us-west-2",
        help="AWS region for Bedrock backend (default: us-west-2)",
    )
    parser.add_argument(
        "--bedrock-profile",
        help="AWS profile for Bedrock backend (default: use default credentials)",
    )
    parser.add_argument(
        "--bedrock-api-url",
        help=(
            "Custom Bedrock InvokeModel upstream for the /model/{id}/invoke "
            "passthrough routes — point at a re-signing gateway, not raw AWS "
            "(env: BEDROCK_TARGET_API_URL)"
        ),
    )
    parser.add_argument(
        "--factory-api-url",
        help=(
            "Factory Droid upstream for /api/* — /api/llm/a/v1/messages is "
            "compressed, other /api/* paths pass through "
            "(env: FACTORY_TARGET_API_URL)"
        ),
    )
    parser.add_argument(
        "--openrouter-api-key",
        help="OpenRouter API key (or set OPENROUTER_API_KEY env var)",
    )
    parser.add_argument(
        "--anyllm-provider",
        default="openai",
        help="any-llm provider: openai, anthropic, mistral, groq, ollama, bedrock, etc. (default: openai)",
    )

    # Connection pool (scalability)
    parser.add_argument(
        "--max-connections",
        type=int,
        default=500,
        help="Max connections to upstream APIs (default: 500)",
    )
    parser.add_argument(
        "--max-keepalive", type=int, default=100, help="Max keepalive connections (default: 100)"
    )
    parser.add_argument(
        "--keepalive-expiry",
        type=float,
        default=90.0,
        help="Seconds an idle upstream keep-alive connection is kept open (default: 90)",
    )
    parser.add_argument(
        "--no-http2",
        action="store_true",
        help="Disable HTTP/2 (enabled by default for better throughput)",
    )
    parser.add_argument(
        "--http-proxy",
        help=("HTTP proxy URL for upstream provider requests only (env: HEADROOM_HTTP_PROXY)"),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1, use N for multi-core)",
    )
    parser.add_argument(
        "--limit-concurrency",
        type=int,
        default=1000,
        help="Max concurrent connections before 503 (default: 1000)",
    )

    # Optimization
    parser.add_argument("--no-optimize", action="store_true", help="Disable optimization")
    parser.add_argument("--min-tokens", type=int, default=500, help="Min tokens to crush")
    parser.add_argument("--max-items", type=int, default=50, help="Max items after crush")
    parser.add_argument(
        "--tool-profile",
        action="append",
        default=[],
        help="Per-tool compression profile: ToolName:level (e.g., Grep:conservative, Bash:moderate, WebFetch:aggressive). "
        "Can be specified multiple times. Also settable via HEADROOM_TOOL_PROFILES env var.",
    )
    parser.add_argument(
        "--compress-user-messages",
        action="store_true",
        help=(
            "Opt in to compressing `user` role messages. Default is off because "
            "user content is typically the subject of the request and is part of "
            "the prefix-cache zone. Enable this for OpenAI/Azure chat workloads "
            "where the bulk of input lives in user messages (pasted content, "
            "RAG context, etc.) and you want the router to consider it eligible. "
            "Also settable via HEADROOM_COMPRESS_USER_MESSAGES=1."
        ),
    )
    parser.add_argument(
        "--disable-kompress",
        action="store_true",
        help=(
            "Disable Kompress ML compression while keeping structural compression enabled. "
            "Also settable via HEADROOM_DISABLE_KOMPRESS=1."
        ),
    )
    parser.add_argument(
        "--disable-kompress-fallback",
        action="store_true",
        help=(
            "With --disable-kompress, route fall-through content to PASSTHROUGH instead of "
            "the default KOMPRESS fallback (restores legacy --disable-kompress behaviour). "
            "Also settable via HEADROOM_DISABLE_KOMPRESS_FALLBACK=1."
        ),
    )
    parser.add_argument(
        "--disable-kompress-anthropic",
        dest="disable_kompress_anthropic",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Disable Kompress for the Anthropic pipeline only, overriding --disable-kompress. "
            "Also settable via HEADROOM_DISABLE_KOMPRESS_ANTHROPIC=1."
        ),
    )
    parser.add_argument(
        "--enable-kompress-anthropic",
        dest="disable_kompress_anthropic",
        action="store_const",
        const=False,
        help="Force-enable Kompress for the Anthropic pipeline, overriding --disable-kompress.",
    )
    parser.add_argument(
        "--disable-kompress-openai",
        dest="disable_kompress_openai",
        action="store_const",
        const=True,
        default=None,
        help=(
            "Disable Kompress for the OpenAI/Codex pipeline only, overriding --disable-kompress. "
            "Also settable via HEADROOM_DISABLE_KOMPRESS_OPENAI=1."
        ),
    )
    parser.add_argument(
        "--enable-kompress-openai",
        dest="disable_kompress_openai",
        action="store_const",
        const=False,
        help="Force-enable Kompress for the OpenAI/Codex pipeline, overriding --disable-kompress.",
    )
    parser.add_argument(
        "--force-kompress-all",
        action="store_true",
        help=(
            "Route ALL compressible content through Kompress (kompress-v2-base), "
            "bypassing per-type compressor selection. Tool ground truth "
            "(Read/Glob/... and reversibility-gated output) is still never touched. "
            "Also settable via HEADROOM_FORCE_KOMPRESS_ALL=1."
        ),
    )
    parser.add_argument(
        "--lossless",
        action="store_true",
        help=(
            "No-CCR lossless mode: compress LOG/SEARCH/DIFF tool outputs with "
            "format-native lossless compaction (and marker-free SmartCrusher) "
            "without emitting any CCR retrieval marker, so no MCP retrieve tool "
            "is needed. Also settable via HEADROOM_LOSSLESS=1."
        ),
    )
    parser.add_argument(
        "--compress-passthrough",
        action="store_true",
        help=(
            "Also compress requests that fall through to the catch-all "
            "passthrough handler (custom proxy paths not matched by a built-in "
            "API route, e.g. `/api/codex-proxy/<key>/v1/responses` behind "
            "another proxy). Applies to OpenAI Responses-shaped bodies (paths "
            "ending in `/responses`). Off by default; also settable via "
            "HEADROOM_COMPRESS_PASSTHROUGH=1."
        ),
    )
    parser.add_argument(
        "--exclude-tools",
        default=None,
        help="Comma-separated tool names whose output is never compressed, "
        "merged with the built-in defaults (e.g., WebSearch,WebFetch). "
        "Entries may use glob patterns, e.g. 'mcp__*' to exclude every MCP tool. "
        "Also settable via HEADROOM_EXCLUDE_TOOLS env var.",
    )
    parser.add_argument(
        "--protect-tool-results",
        default=None,
        help="Comma-separated tool names whose results are never lossy-compressed, "
        "merged with the built-in defaults (e.g. Bash,WebFetch). "
        "Also settable via HEADROOM_PROTECT_TOOL_RESULTS env var.",
    )

    # Caching
    parser.add_argument("--no-cache", action="store_true", help="Disable caching")
    parser.add_argument("--cache-ttl", type=int, default=3600, help="Cache TTL seconds")

    # Rate limiting
    parser.add_argument("--no-rate-limit", action="store_true", help="Disable rate limiting")
    parser.add_argument("--rpm", type=int, default=60, help="Requests per minute")
    parser.add_argument(
        "--tpm", type=int, default=None, help="Tokens per minute (default: unlimited)"
    )

    # Cost
    parser.add_argument("--budget", type=float, help="Budget limit in USD")
    parser.add_argument("--budget-period", choices=["hourly", "daily", "monthly"], default="daily")
    parser.add_argument(
        "--budget-estimated-basis",
        choices=["count", "ignore", "block"],
        default=None,
        help=(
            "What spend booked from Headroom's own token estimate (provider returned no "
            "usage breakdown) does to the budget: count it (default), ignore it, or block "
            "requests rather than enforce the limit on an estimate. "
            "Env: HEADROOM_BUDGET_ESTIMATED_BASIS."
        ),
    )

    # Logging
    parser.add_argument("--log-file", help="Log file path")
    parser.add_argument("--log-messages", action="store_true", help="Log full messages")

    # Code-aware compression
    parser.add_argument(
        "--code-aware",
        action="store_true",
        help="Enable AST-based code compression (requires: pip install headroom-ai[code])",
    )
    parser.add_argument(
        "--no-code-aware",
        action="store_true",
        help="Disable code-aware compression",
    )

    args = parser.parse_args()

    from headroom import presets

    try:
        presets.apply_preset()  # before the env reads below; explicit env wins
        presets.refuse_loosening(
            {**os.environ, **({"HEADROOM_LOG_MESSAGES": "1"} if args.log_messages else {})}
        )
    except ConfigurationError as exc:
        parser.error(str(exc))
    presets.log_active_preset()

    # Environment variable defaults (HEADROOM_* prefix)
    # CLI args override env vars, env vars override ProxyConfig defaults
    env_code_aware = _get_env_bool("HEADROOM_CODE_AWARE_ENABLED", True)
    env_optimize = _get_env_bool("HEADROOM_OPTIMIZE", True)
    env_cache = _get_env_bool("HEADROOM_CACHE_ENABLED", True)
    env_rate_limit = _get_env_bool("HEADROOM_RATE_LIMIT_ENABLED", True)

    # Determine settings: CLI flags override env vars
    # --no-X explicitly disables, --X explicitly enables, neither uses env var
    code_aware_enabled = (
        env_code_aware
        if not (args.code_aware or args.no_code_aware)
        else (args.code_aware or not args.no_code_aware)
    )
    optimize = env_optimize if not args.no_optimize else False
    cache_enabled = env_cache if not args.no_cache else False
    rate_limit_enabled = env_rate_limit if not args.no_rate_limit else False
    disable_kompress = args.disable_kompress or _get_env_bool("HEADROOM_DISABLE_KOMPRESS", False)
    disable_kompress_fallback = args.disable_kompress_fallback or _get_env_bool(
        "HEADROOM_DISABLE_KOMPRESS_FALLBACK", False
    )
    disable_kompress_anthropic = (
        args.disable_kompress_anthropic
        if args.disable_kompress_anthropic is not None
        else _get_env_optional_bool("HEADROOM_DISABLE_KOMPRESS_ANTHROPIC")
    )
    disable_kompress_openai = (
        args.disable_kompress_openai
        if args.disable_kompress_openai is not None
        else _get_env_optional_bool("HEADROOM_DISABLE_KOMPRESS_OPENAI")
    )
    force_kompress_all = args.force_kompress_all or _get_env_bool(
        "HEADROOM_FORCE_KOMPRESS_ALL", False
    )
    lossless = getattr(args, "lossless", False) or _get_env_bool("HEADROOM_LOSSLESS", False)
    compress_passthrough = args.compress_passthrough or _get_env_bool(
        "HEADROOM_COMPRESS_PASSTHROUGH", False
    )

    # Set OpenRouter API key from CLI if provided
    if hasattr(args, "openrouter_api_key") and args.openrouter_api_key:
        os.environ["OPENROUTER_API_KEY"] = args.openrouter_api_key

    # Parse per-tool compression profiles from CLI and env var
    tool_profiles = _parse_tool_profiles(args.tool_profile)
    # Parse extra never-compress tools from CLI and env var
    exclude_tools = _parse_exclude_tools(args.exclude_tools)
    protect_tool_results = _parse_csv_tools(
        args.protect_tool_results or os.environ.get("HEADROOM_PROTECT_TOOL_RESULTS")
    )

    from headroom.rollout import resolve_rollout

    rollout = resolve_rollout()
    # `headroom proxy` reads HEADROOM_UDS through Click; read it here too, so the
    # setting does not silently fall back to TCP when the module is run directly.
    if args.uds is not None:
        if not args.uds.strip():
            parser.error("--uds requires a non-empty socket path.")
        uds: str | None = args.uds
    else:
        env_uds = os.environ.get("HEADROOM_UDS")
        uds = env_uds if env_uds and env_uds.strip() else None
    tcp_address_sources = [
        source
        for source, given in (
            ("--host", args.host is not None),
            ("--port", args.port is not None),
            ("HEADROOM_HOST", "HEADROOM_HOST" in os.environ),
            ("HEADROOM_PORT", "HEADROOM_PORT" in os.environ),
        )
        if given
    ]
    if uds is not None and tcp_address_sources:
        uds_source = "--uds" if args.uds is not None else "HEADROOM_UDS"
        parser.error(f"{uds_source} cannot be combined with {', '.join(tcp_address_sources)}")
    config = ProxyConfig(
        rollout=rollout,
        uds=uds,
        host=_get_env_str("HEADROOM_HOST", ProxyConfig.host if args.host is None else args.host),
        port=_get_env_int("HEADROOM_PORT", ProxyConfig.port if args.port is None else args.port),
        openai_api_url=_get_env_str("OPENAI_TARGET_API_URL", args.openai_api_url),
        anthropic_api_url=_get_env_str("ANTHROPIC_TARGET_API_URL", args.anthropic_api_url),
        anthropic_buffered_request_timeout_seconds=_get_env_int(
            "HEADROOM_ANTHROPIC_BUFFERED_REQUEST_TIMEOUT_SECONDS",
            args.anthropic_buffered_request_timeout_seconds,
            min_value=1,
        ),
        # Env-only here, like connect/request: this parser exposes no timeout
        # flag but the buffered one.
        write_timeout_seconds=_get_env_int(
            "HEADROOM_WRITE_TIMEOUT_SECONDS",
            150,
            min_value=1,
        ),
        upstream_tcp_keepalive_seconds=_get_env_int(
            "HEADROOM_UPSTREAM_TCP_KEEPALIVE_SECONDS",
            30,
            min_value=0,
        ),
        upstream_watchdog_seconds=_get_env_int(
            "HEADROOM_UPSTREAM_WATCHDOG_SECONDS",
            DEFAULT_UPSTREAM_WATCHDOG_SECONDS,
            min_value=0,
        ),
        vertex_api_url=_get_env_str("VERTEX_TARGET_API_URL", args.vertex_api_url),
        omlx_target_api_url=resolve_omlx_target_api_url(
            getattr(args, "omlx_api_url", None), os.environ
        ),
        # Backend settings
        backend=_get_env_str("HEADROOM_BACKEND", args.backend),  # type: ignore[arg-type]
        bedrock_region=_get_env_str("HEADROOM_BEDROCK_REGION", args.bedrock_region),
        bedrock_profile=args.bedrock_profile or os.environ.get("AWS_PROFILE"),
        bedrock_api_url=_get_env_str("BEDROCK_TARGET_API_URL", args.bedrock_api_url),
        factory_api_url=_get_env_str("FACTORY_TARGET_API_URL", args.factory_api_url),
        anyllm_provider=_get_env_str("HEADROOM_ANYLLM_PROVIDER", args.anyllm_provider),
        optimize=optimize,
        min_tokens_to_crush=_get_env_int("HEADROOM_MIN_TOKENS", args.min_tokens),
        max_items_after_crush=_get_env_int("HEADROOM_MAX_ITEMS", args.max_items),
        smart_crusher_with_compaction=(
            _get_env_bool("HEADROOM_SMART_CRUSHER_COMPACTION", False)
            if "HEADROOM_SMART_CRUSHER_COMPACTION" in os.environ
            else None
        ),
        cache_enabled=cache_enabled,
        cache_ttl_seconds=_get_env_int("HEADROOM_CACHE_TTL", args.cache_ttl),
        rate_limit_enabled=rate_limit_enabled,
        rate_limit_requests_per_minute=_get_env_int("HEADROOM_RPM", args.rpm),
        rate_limit_tokens_per_minute=_get_env_int("HEADROOM_TPM", args.tpm),
        budget_limit_usd=args.budget,
        budget_period=args.budget_period,
        budget_estimated_basis=cast(
            Literal["count", "ignore", "block"],
            resolve_estimated_basis_policy(args.budget_estimated_basis, os.environ),
        ),
        log_file=_get_env_str("HEADROOM_LOG_FILE", args.log_file)
        if args.log_file
        else os.environ.get("HEADROOM_LOG_FILE"),
        log_full_messages=args.log_messages or _get_env_bool("HEADROOM_LOG_MESSAGES", False),
        code_aware_enabled=code_aware_enabled,
        disable_kompress=disable_kompress,
        disable_kompress_fallback=disable_kompress_fallback,
        disable_kompress_anthropic=disable_kompress_anthropic,
        disable_kompress_openai=disable_kompress_openai,
        force_kompress_all=force_kompress_all,
        lossless=lossless,
        compress_passthrough=compress_passthrough,
        # Connection pool settings
        max_connections=_get_env_int("HEADROOM_MAX_CONNECTIONS", args.max_connections),
        max_keepalive_connections=_get_env_int("HEADROOM_MAX_KEEPALIVE", args.max_keepalive),
        keepalive_expiry=_get_env_float("HEADROOM_KEEPALIVE_EXPIRY", args.keepalive_expiry),
        http2=not args.no_http2 and _get_env_bool("HEADROOM_HTTP2", True),
        http_proxy=_get_env_str("HEADROOM_HTTP_PROXY", args.http_proxy or "") or None,
        read_maturation=rollout.is_enabled("read_maturation"),
        read_maturation_quiesce_turns=_get_env_int("HEADROOM_READ_MATURATION_QUIESCE_TURNS", 5),
        read_maturation_max_hold_turns=_get_env_int("HEADROOM_READ_MATURATION_MAX_HOLD_TURNS", 25),
        read_maturation_min_size_bytes=_get_env_int(
            "HEADROOM_READ_MATURATION_MIN_SIZE_BYTES", 2048
        ),
        tool_profiles=tool_profiles if tool_profiles else None,
        exclude_tools=exclude_tools if exclude_tools else None,
        protect_tool_results=frozenset(protect_tool_results)
        if protect_tool_results
        else frozenset(),
        mode=normalize_proxy_mode(_get_env_str("HEADROOM_MODE", PROXY_MODE_CACHE)),
        compress_user_messages=(
            True
            if args.compress_user_messages
            else _get_env_optional_bool("HEADROOM_COMPRESS_USER_MESSAGES")
        ),
        savings_profile=os.environ.get("HEADROOM_SAVINGS_PROFILE") or "coding",
        # Default 0.4 keep-ratio so the Kompress text (prose/code) path compresses
        # meaningfully out of the box; HEADROOM_TARGET_RATIO overrides.
        target_ratio=(
            float(os.environ["HEADROOM_TARGET_RATIO"])
            if os.environ.get("HEADROOM_TARGET_RATIO")
            else 0.4
        ),
        compress_system_messages=(
            _get_env_bool("HEADROOM_COMPRESS_SYSTEM_MESSAGES", False)
            if "HEADROOM_COMPRESS_SYSTEM_MESSAGES" in os.environ
            else None
        ),
        protect_recent=(
            int(os.environ["HEADROOM_PROTECT_RECENT"])
            if os.environ.get("HEADROOM_PROTECT_RECENT")
            else None
        ),
        protect_analysis_context=(
            _get_env_bool("HEADROOM_PROTECT_ANALYSIS_CONTEXT", False)
            if "HEADROOM_PROTECT_ANALYSIS_CONTEXT" in os.environ
            else None
        ),
        accuracy_guard=os.environ.get("HEADROOM_ACCURACY_GUARD") or None,
    )

    # Get worker and concurrency settings
    workers = _get_env_int("HEADROOM_WORKERS", args.workers)
    limit_concurrency = _get_env_int("HEADROOM_LIMIT_CONCURRENCY", args.limit_concurrency)

    from headroom.paths import process_is_stateless

    config.stateless = config.stateless or process_is_stateless()
    from headroom.proxy.cc_switch_reconciler import refuse_unix_socket_listener
    from headroom.proxy.uds import UdsError

    try:
        refuse_unix_socket_listener(config.uds)
    except ValueError as exc:
        parser.exit(1, f"error: {exc}\n")
    try:
        run_server(config, workers=workers, limit_concurrency=limit_concurrency)
    except UdsError as exc:
        parser.exit(1, f"error: {exc}\n")
