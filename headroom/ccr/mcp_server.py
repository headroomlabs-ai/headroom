"""Headroom MCP Server — Context engineering toolkit for AI coding tools.

Exposes Headroom's compression, retrieval, and observability as MCP tools
that any MCP-compatible host (Claude Code, Cursor, Codex, etc.) can use.

Tools:
    headroom_compress   — Compress content on demand (no proxy needed)
    headroom_retrieve   — Retrieve original uncompressed content by hash
    headroom_stats      — Session compression statistics

Usage:
    # As standalone server (stdio transport, called by AI coding tools)
    headroom mcp serve

    # Add to Claude Code
    headroom mcp install

When running standalone (no proxy), compression and retrieval happen locally
in this process. When a proxy is running, retrieval can also fetch from the
proxy's compression store.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import errno
import json
import logging
import os
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from headroom import paths as _paths
from headroom import savings_ledger
from headroom.cache.compression_store import format_retrieval_miss_detail
from headroom.exceptions import StorageError
from headroom.log_safety import describe_exception, redact_url, safe_id
from headroom.telemetry import session as telemetry_session

if TYPE_CHECKING:
    from headroom.tokenizers.estimator import EstimatingTokenCounter

# fcntl is Unix-only; on Windows we skip file locking (stats are best-effort).
# Keep the module typed as Any so Windows mypy runs don't try to resolve Unix-only attrs.
fcntl: Any = None
try:
    import fcntl as _fcntl

    fcntl = _fcntl
    _HAS_FCNTL = True
except ImportError:
    _HAS_FCNTL = False

# Try to import MCP SDK (2.x: handlers are constructor callbacks, results are
# typed ``*Result`` models rather than bare lists).
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    Server = None  # type: ignore[assignment,misc]
    stdio_server = None  # type: ignore[assignment]

# Try to import httpx for proxy communication
try:
    import httpx

    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False
    httpx = None  # type: ignore[assignment]

CCR_TOOL_NAME = "headroom_retrieve"
COMPRESS_TOOL_NAME = "headroom_compress"
STATS_TOOL_NAME = "headroom_stats"
READ_TOOL_NAME = "headroom_read"

logger = logging.getLogger("headroom.ccr.mcp")

# Feature flag: enable headroom_read tool (file read caching via CCR)
# Set HEADROOM_MCP_READ=on to enable. Reads are confined to the server's working
# directory, or to the os.pathsep-separated directories in HEADROOM_MCP_READ_ROOTS.
_READ_ENABLED = os.environ.get("HEADROOM_MCP_READ", "off").lower().strip() in (
    "on",
    "true",
    "1",
    "yes",
    "enabled",
)

# Set HEADROOM_MCP_STATS=off to hide headroom_stats, for hosts that already show
# savings in their own UI and don't want a second, differently scoped figure.
_STATS_ENABLED = os.environ.get("HEADROOM_MCP_STATS", "on").lower().strip() not in (
    "off",
    "false",
    "0",
    "no",
    "disabled",
)

DEFAULT_PROXY_URL = os.environ.get("HEADROOM_PROXY_URL", "http://127.0.0.1:8787")

# MCP 2.x removed ``Server.request_context``; the per-request context is now only
# handed to the handler as an argument. ``_current_client()`` needs it three frames
# below the handler, so we stash it here instead of threading it through every
# ``_handle_*`` signature. A ContextVar rather than an instance attribute because
# concurrent tool calls on one server would race on ``self`` — this is the same
# mechanism 1.x used internally to back ``request_context``.
_request_ctx: contextvars.ContextVar[Any] = contextvars.ContextVar("headroom_mcp_request_ctx")

# How often the parent-death watchdog polls os.getppid() (seconds). When the
# launching MCP client is SIGKILLed, stdin EOF may never arrive and the SDK's
# blocking stdin-reader thread wedges server.run() forever, orphaning this
# process under init/launchd. The watchdog reaps us once we are reparented.
PARENT_DEATH_POLL_INTERVAL = 5.0


def _format_session_summary(
    summary: dict[str, Any],
    local_stats: dict[str, Any],
    persistent_lifetime: dict[str, Any] | None = None,
) -> str:
    """Format the proxy summary + local MCP stats into clean readable text."""
    lines: list[str] = []
    lines.append("Headroom Window-Scoped Session Summary")
    lines.append("=" * 40)

    mode = summary.get("mode", "token")
    api_reqs = summary.get("api_requests", 0)
    model = summary.get("primary_model", "unknown")
    lines.append(f"Mode: {mode} | {api_reqs} API requests | {model}")
    lines.append("")

    # Compression section
    comp = summary.get("compression", {})
    n_compressed = comp.get("requests_compressed", 0)
    if n_compressed > 0:
        lines.append(f"Compression ({n_compressed} requests compressed):")
        lines.append(f"  Avg compression:  {comp.get('avg_compression_pct', 0)}%")
        best = comp.get("best_compression_pct", 0)
        detail = comp.get("best_detail", "")
        if best > 0:
            lines.append(f"  Best compression: {best}% ({detail})")
        removed = comp.get("total_tokens_removed", 0)
        lines.append(f"  Tokens removed:   {removed:,}")
    else:
        lines.append("Compression: no requests compressed yet")
    lines.append("")

    # Uncompressed reasons
    uncomp = summary.get("uncompressed_requests", {})
    if uncomp:
        total_uncomp = sum(uncomp.values())
        lines.append(f"Uncompressed requests ({total_uncomp}):")
        reason_labels = {
            "prefix_frozen": "Prefix-frozen (cached by provider)",
            "too_small": "Too small (< 500 tokens)",
            "passthrough": "Passthrough (token counting)",
            "no_compressible_content": "No compressible content (user/assistant only)",
            "unknown_token_accounting": "Unknown token accounting",
        }
        for key, count in uncomp.items():
            label = reason_labels.get(key, key)
            lines.append(f"  {label}: {count}")
        lines.append("")

    # Cost section
    cost = summary.get("cost", {})
    without = cost.get("without_headroom_usd", 0)
    with_hr = cost.get("with_headroom_usd", 0)
    saved = cost.get("total_saved_usd", 0)
    pct = cost.get("savings_pct", 0)
    pct_text = f"{pct}%" if cost.get("savings_pct_available", True) else "rate unavailable"
    if without > 0:
        lines.append("Cost Impact:")
        lines.append(f"  Without Headroom:  ${without:.2f}")
        lines.append(f"  With Headroom:     ${with_hr:.2f}")
        lines.append(f"  You saved:         ${saved:.2f} ({pct_text})")
        breakdown = cost.get("breakdown", {})
        cache_s = breakdown.get("cache_savings_usd", 0)
        comp_s = breakdown.get("compression_savings_usd", 0)
        if cache_s > 0 or comp_s > 0:
            lines.append(f"    Cache savings:       ${cache_s:.2f}")
            lines.append(f"    Compression savings: ${comp_s:.2f}")
        lines.append("")

    # MCP-local stats (compressions done by MCP tool directly)
    local_compressions = local_stats.get("compressions", 0)
    local_saved = local_stats.get("total_tokens_saved", 0)
    if local_compressions > 0:
        lines.append(f"MCP Tool: {local_compressions} compressions, {local_saved:,} tokens saved")
        lines.append("")

    # Lifetime proxy savings (cross-session)
    if isinstance(persistent_lifetime, dict):
        lifetime_tokens = persistent_lifetime.get("tokens_saved", 0) or 0
        lifetime_usd = persistent_lifetime.get("compression_savings_usd", 0.0) or 0.0
        lifetime_cache_reads = persistent_lifetime.get("cache_read_tokens", 0) or 0
        lifetime_cache_usd = persistent_lifetime.get("cache_savings_usd", 0.0) or 0.0
        lines.append("Lifetime Savings:")
        lines.append(f"  Tokens saved: {lifetime_tokens:,}")
        lines.append(f"  Compression savings: ${lifetime_usd:.2f}")
        if lifetime_cache_reads:
            lines.append(f"  Cache-read tokens: {lifetime_cache_reads:,}")
            lines.append(f"  Cache savings: ${lifetime_cache_usd:.2f}")
        lines.append("")

    # Tip
    tip = summary.get("tip")
    if tip:
        lines.append(f"Tip: {tip}")

    return "\n".join(lines)


# Session-scoped TTL: content persists for the session (1 hour), not 5 minutes.
# The MCP server process lives as long as the coding session.
MCP_SESSION_TTL = 3600

# Shared stats file: all MCP instances (main + sub-agents) append here.
# headroom_stats aggregates across all instances within the session window.
# Respects HEADROOM_WORKSPACE_DIR.
SHARED_STATS_DIR = _paths.workspace_dir()
SHARED_STATS_FILE = _paths.session_stats_path()
SESSION_WINDOW_SECONDS = 7200  # 2 hours — events older than this are pruned


def _append_shared_event(event: dict[str, Any]) -> None:
    """Append an event to the shared stats file (cross-process, file-locked).

    No-op in stateless mode (``HEADROOM_STATELESS``): the aggregate then covers
    only this process, which is the documented stateless trade-off.
    """
    if not _paths.persistence_allowed("MCP session stats"):
        return
    try:
        SHARED_STATS_DIR.mkdir(parents=True, exist_ok=True)
        event["pid"] = os.getpid()
        line = json.dumps(event, separators=(",", ":")) + "\n"
        with open(SHARED_STATS_FILE, "a") as f:
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line)
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_UN)
    except Exception as exc:
        # Never break compression because of stats
        logger.debug(
            "MCP session stats: append to %s failed: %s",
            SHARED_STATS_FILE,
            describe_exception(exc),
        )


def _read_shared_events(window_seconds: int = SESSION_WINDOW_SECONDS) -> list[dict[str, Any]]:
    """Read shared events within the session time window, pruning old entries."""
    if not SHARED_STATS_FILE.exists():
        return []
    cutoff = time.time() - window_seconds
    events: list[dict[str, Any]] = []
    keep_lines: list[str] = []
    try:
        with open(SHARED_STATS_FILE) as f:
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_SH)
            lines = f.readlines()
            if _HAS_FCNTL:
                fcntl.flock(f, fcntl.LOCK_UN)
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
                if evt.get("timestamp", 0) >= cutoff:
                    events.append(evt)
                    keep_lines.append(line + "\n")
            except json.JSONDecodeError:
                continue
        # Prune old entries (only if we dropped some). Never rewrite the file in
        # stateless mode — reading is fine, writing is not.
        if len(keep_lines) < len(lines) and _paths.persistence_allowed("MCP session stats"):
            try:
                with open(SHARED_STATS_FILE, "w") as f:
                    if _HAS_FCNTL:
                        fcntl.flock(f, fcntl.LOCK_EX)
                    f.writelines(keep_lines)
                    if _HAS_FCNTL:
                        fcntl.flock(f, fcntl.LOCK_UN)
            except Exception as exc:
                logger.debug(
                    "MCP session stats: pruning %s failed: %s",
                    SHARED_STATS_FILE,
                    describe_exception(exc),
                )
    except Exception as exc:
        logger.debug(
            "MCP session stats: reading %s failed: %s",
            SHARED_STATS_FILE,
            describe_exception(exc),
        )
    return events


def _build_proxy_unreachable_payload(
    *,
    proxy_url: str,
    error: str,
    http_status: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "url": proxy_url,
        "status": "unreachable",
        "error": error,
        "warning": f"Configured proxy {proxy_url} is unreachable ({error}).",
    }
    if http_status is not None:
        payload["http_status"] = http_status
    return payload


@dataclass
class SessionStats:
    """Track compression statistics for the current MCP session."""

    compressions: int = 0
    retrievals: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens_saved: int = 0
    tokens_retrieved: int = 0
    started_at: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_compression(
        self,
        input_tokens: int,
        output_tokens: int,
        strategy: str,
    ) -> None:
        self.compressions += 1
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_tokens_saved += max(0, input_tokens - output_tokens)
        event = {
            "type": "compress",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "savings_percent": round((1 - output_tokens / input_tokens) * 100, 1)
            if input_tokens > 0
            else 0,
            "strategy": strategy,
            "timestamp": time.time(),
        }
        self.events.append(event)
        _append_shared_event(event)
        # Keep last 50 events
        if len(self.events) > 50:
            self.events = self.events[-50:]

    def record_retrieval(self, hash_key: str, retrieved_tokens: int = 0) -> None:
        self.retrievals += 1
        self.tokens_retrieved += int(retrieved_tokens or 0)
        event = {
            "type": "retrieve",
            "hash": hash_key[:12],
            "tokens": int(retrieved_tokens or 0),
            "timestamp": time.time(),
        }
        self.events.append(event)
        _append_shared_event(event)
        if len(self.events) > 50:
            self.events = self.events[-50:]

    def to_dict(self) -> dict[str, Any]:
        savings_pct = (
            round((self.total_tokens_saved / self.total_input_tokens) * 100, 1)
            if self.total_input_tokens > 0
            else 0
        )
        # Rough cost estimate (blended rate ~$3/1M input tokens)
        cost_saved = round(self.total_tokens_saved * 3.0 / 1_000_000, 4)

        # Net = gross savings minus what retrievals re-injected (payload + a
        # fixed per-retrieval overhead). Never clamped; negative is honest.
        from headroom.ccr import CCR_RETRIEVAL_OVERHEAD_TOKENS

        net_tokens_saved = (
            self.total_tokens_saved
            - self.tokens_retrieved
            - self.retrievals * CCR_RETRIEVAL_OVERHEAD_TOKENS
        )

        return {
            "session_duration_seconds": round(time.time() - self.started_at),
            "compressions": self.compressions,
            "retrievals": self.retrievals,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens_saved": self.total_tokens_saved,
            "tokens_retrieved": self.tokens_retrieved,
            "net_tokens_saved": net_tokens_saved,
            "savings_percent": savings_pct,
            "estimated_cost_saved_usd": cost_saved,
            "recent_events": self.events[-10:],
        }


def _read_roots() -> list[Path]:
    """Directories ``headroom_read`` may read under, resolved like the paths checked against them.

    Without HEADROOM_MCP_READ_ROOTS the root is the working directory, unless
    that is the filesystem root or the home directory (GUI hosts such as
    Claude Desktop launch MCP servers from ``/``): then nothing is readable
    until roots are configured.
    """
    configured = os.environ.get("HEADROOM_MCP_READ_ROOTS", "")
    entries = [entry.strip() for entry in configured.split(os.pathsep) if entry.strip()]
    if entries:
        return [Path(entry).expanduser().resolve() for entry in entries]
    cwd = Path.cwd().resolve()
    if cwd == Path(cwd.anchor) or cwd == Path.home().resolve():
        return []
    return [cwd]


_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _open_nofollow(path: Path) -> int:
    """Open the resolved ``path`` for reading without following any symlink.

    The boundary check and the open are separate steps. ``path`` had no
    symlinks when it was resolved, but any component -- the file, a directory
    on the way, the permitted root itself or one of its parents -- can have
    been replaced by a symlink since, and a plain ``open()`` would follow it
    wherever it points. So walk the whole path from its anchor one component
    at a time with O_NOFOLLOW: a component that has become a symlink is
    refused (ELOOP) rather than followed. Opens are non-blocking so a FIFO
    put in the way cannot stall the event loop; the caller's S_ISREG check
    rejects it, and a regular file reads the same either way.

    Without openat semantics (Windows) open directly and confirm the path
    still resolves to what was checked; best effort there.
    """
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | _O_CLOEXEC)
        if path.resolve() != path:
            os.close(fd)
            raise OSError(errno.ELOOP, "path changed between check and open", str(path))
        return fd
    import fcntl

    flags = os.O_RDONLY | os.O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC
    parts = path.parts
    fd = os.open(parts[0], os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC)
    try:
        for part in parts[1:-1]:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
            # S_ISDIR here rather than O_DIRECTORY on the open: with both
            # flags macOS reports a symlink as ENOTDIR, which would make a
            # swapped component look like a missing file instead of a refusal.
            if not stat.S_ISDIR(os.fstat(fd).st_mode):
                raise NotADirectoryError(errno.ENOTDIR, "Not a directory", str(path))
        file_fd = os.open(parts[-1] if len(parts) > 1 else ".", flags, dir_fd=fd)
    finally:
        os.close(fd)
    if _O_NONBLOCK:
        fcntl.fcntl(file_fd, fcntl.F_SETFL, fcntl.fcntl(file_fd, fcntl.F_GETFL) & ~_O_NONBLOCK)
    return file_fd


class HeadroomMCPServer:
    """MCP Server exposing Headroom's context engineering toolkit.

    Tools:
        headroom_compress — Compress content on demand. Stores original for
                           retrieval. Works without a proxy.
        headroom_retrieve — Retrieve original uncompressed content by hash.
                           Checks local store first, then proxy if configured.
        headroom_stats    — Session statistics: compressions, savings, cost.

    Modes:
        Standalone: Compression + retrieval happen locally. No proxy needed.
        With proxy: Retrieval also checks the proxy's compression store
                   (for content compressed by the proxy's automatic pipeline).
    """

    def __init__(
        self,
        proxy_url: str = DEFAULT_PROXY_URL,
        check_proxy: bool = True,
    ):
        self.proxy_url = proxy_url
        self.check_proxy = check_proxy
        self._http_client: httpx.AsyncClient | None = None  # type: ignore[assignment]
        self._stats = SessionStats()
        self._local_store: Any = None  # Lazy-initialized CompressionStore
        self._token_estimator: EstimatingTokenCounter | None = None
        # File read cache: path → (content_hash, ccr_hash, line_count, token_count)
        self._file_cache: dict[str, tuple[str, str, int, int]] = {}

        if not MCP_AVAILABLE or Server is None:
            raise ImportError("MCP SDK not installed. Install with: pip install mcp")

        # MCP 2.x registers handlers as constructor callbacks. Bound methods are
        # resolved at call time, so passing them here does not require the rest of
        # ``__init__`` to have run.
        self.server: Server = Server(
            "headroom",
            on_list_tools=self._on_list_tools,
            on_call_tool=self._on_call_tool,
        )

    def _get_local_store(self) -> Any:
        """Get the shared compression store singleton (lazy init).

        Returns the same instance the proxy and response_handler use so
        retrieval can see content either side compressed in-process.
        Called with no args to keep one shared config; the compress path
        passes its own per-entry ``ttl`` at store time.
        """
        if self._local_store is None:
            from headroom.cache.compression_store import get_compression_store

            self._local_store = get_compression_store()
        return self._local_store

    def _estimate_tokens(self, text: str) -> int:
        """Price file content in tokens, the way the rest of the pipeline does.

        Whitespace splitting is a word count, not a token count. Measured on
        real files it under-reports by 1.43x on prose, 1.30x on source, and
        691x for the 2.2 KB single-line JSON array in the regression test -- a
        compact document has no spaces, so the whole file is one "word". That
        figure is stored as ``original_tokens`` (which the savings totals sum
        over) and echoed back to the agent as ``~N tokens`` in the
        already-in-context note it uses to decide whether to re-read the file.
        """
        if self._token_estimator is None:
            from headroom.tokenizers.estimator import EstimatingTokenCounter

            self._token_estimator = EstimatingTokenCounter()
        return max(1, self._token_estimator.count_text(text))

    def _compress_content(self, content: str) -> dict[str, Any]:
        """Compress content using Headroom's pipeline.

        Returns dict with compressed text, token counts, hash, etc.
        """
        from headroom.compress import compress

        # Wrap content as a tool message (most common compression target)
        messages = [{"role": "tool", "content": content}]

        result = compress(messages, model="claude-sonnet-4-5-20250929")

        compressed_content = result.messages[0].get("content", content)
        input_tokens = result.tokens_before
        output_tokens = result.tokens_after

        # Store original in local store for later retrieval
        store = self._get_local_store()
        try:
            hash_key = store.store(
                original=content,
                compressed=compressed_content
                if isinstance(compressed_content, str)
                else json.dumps(compressed_content),
                original_tokens=input_tokens,
                compressed_tokens=output_tokens,
                compression_strategy="mcp_compress",
                ttl=MCP_SESSION_TTL,
            )
        except StorageError as e:
            # No stored original: hand back the content itself, which also
            # keeps out any marker the pipeline put in the compressed text.
            logger.warning("headroom_compress: returning the original, CCR store refused it: %s", e)
            return {
                "compressed": content,
                "hash": None,
                "original_tokens": input_tokens,
                "compressed_tokens": input_tokens,
                "tokens_saved": 0,
                "savings_percent": 0,
                "transforms": [],
                "note": "Not compressed: the CCR store could not keep the original.",
            }

        # Track stats
        strategy = (
            ", ".join(result.transforms_applied) if result.transforms_applied else "passthrough"
        )
        self._stats.record_compression(input_tokens, output_tokens, strategy)

        # Percentage of tokens removed. Derive from the same token counts used
        # for ``tokens_saved`` so all three fields agree — this mirrors the
        # convention in ``_Stats.record_compression`` above. The previous
        # ``(1 - result.compression_ratio)`` inverted the value: since
        # ``compression_ratio`` is already the *saved* fraction (see
        # ``CompressResult`` in headroom/compress.py — "0.0 = no savings, 1.0 =
        # 100% removed"), the old expression reported the *retained* percentage,
        # e.g. a no-op (0% saved) was reported as 100%.
        savings_pct = round((1 - output_tokens / input_tokens) * 100, 1) if input_tokens > 0 else 0

        return {
            "compressed": compressed_content,
            "hash": hash_key,
            "original_tokens": input_tokens,
            "compressed_tokens": output_tokens,
            "tokens_saved": max(0, input_tokens - output_tokens),
            "savings_percent": savings_pct,
            "transforms": result.transforms_applied,
            "note": f"Original stored with hash={hash_key}. Use mcp__headroom__{CCR_TOOL_NAME} to get full content later.",
        }

    async def _retrieve_content(
        self,
        hash_key: str,
    ) -> dict[str, Any]:
        """Retrieve content by hash. Checks local store first, then proxy.

        Retrieval is by hash and always returns the full original content.
        """
        # Check local store first
        store = self._get_local_store()
        entry_status = store.get_entry_status(hash_key, clean_expired=False)
        entry = store.retrieve(hash_key)
        expired_entry_status = None
        if entry:
            retrieved_tokens = (
                getattr(entry, "original_tokens", 0) or len(entry.original_content) // 4
            )
            self._stats.record_retrieval(hash_key, retrieved_tokens)
            self._record_retrieval_savings(retrieved_tokens)
            return {
                "hash": hash_key,
                "source": "local",
                "original_content": entry.original_content,
                "original_item_count": entry.original_item_count,
                "compressed_item_count": entry.compressed_item_count,
                "retrieval_count": entry.retrieval_count,
            }
        if entry_status.get("status") == "expired":
            expired_entry_status = entry_status
        elif entry_status.get("status") == "available":
            created_at = entry_status.get("created_at")
            ttl_seconds = entry_status.get("ttl_seconds")
            if isinstance(created_at, (int, float)) and isinstance(ttl_seconds, (int, float)):
                age_seconds = time.time() - created_at
                if age_seconds > ttl_seconds:
                    expired_entry_status = {
                        **entry_status,
                        "status": "expired",
                        "age_seconds": age_seconds,
                    }

        # Fall back to proxy if available
        if self.check_proxy and HTTPX_AVAILABLE:
            try:
                result = await self._retrieve_via_proxy(hash_key)
                if "error" not in result:
                    result["source"] = "proxy"
                    retrieved_tokens = int(
                        result.get("original_tokens", 0)
                        or len(result.get("original_content", "")) // 4
                    )
                    self._stats.record_retrieval(hash_key, retrieved_tokens)
                    self._record_retrieval_savings(retrieved_tokens)
                    return result
            except Exception as exc:
                # Proxy unavailable is expected; log so a bug here is not silent.
                logger.debug(
                    "MCP retrieve: proxy fallback failed for hash=%s via %s: %s",
                    safe_id(hash_key),
                    redact_url(self.proxy_url),
                    describe_exception(exc),
                )

        if expired_entry_status:
            ttl_seconds = expired_entry_status.get(
                "ttl_seconds",
                expired_entry_status["default_ttl_seconds"],
            )
            return {
                "error": (
                    f"{format_retrieval_miss_detail(expired_entry_status)}. "
                    "Do not retry the same hash. Re-run the source command or re-read the source file."
                ),
                "hash": hash_key,
                "status": "expired",
                "ttl_seconds": ttl_seconds,
                "age_seconds": expired_entry_status.get("age_seconds"),
                "hint": (
                    "Use the source of truth to regenerate fresh content. "
                    "Re-run the command or re-read the file."
                ),
            }

        return {
            "error": "Content not found. It may have expired or the hash may be incorrect.",
            "hash": hash_key,
            "hint": "To recover: if the compression marker references a file Read, "
            "re-read that file (the path is in the marker; disk is the source of "
            "truth). If it was command output, re-run the command. Content "
            "compressed via headroom_compress is stored for the session; content "
            "compressed by the proxy uses the configured CCR TTL.",
        }

    async def _retrieve_via_proxy(
        self,
        hash_key: str,
    ) -> dict[str, Any]:
        """Retrieve full content by hash via proxy's HTTP endpoint."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=15.0)

        url = f"{self.proxy_url}/v1/retrieve"
        payload: dict[str, str] = {"hash": hash_key}

        response = await self._http_client.post(url, json=payload)

        if response.status_code == 404:
            return {"error": "Not found in proxy store", "hash": hash_key}

        response.raise_for_status()
        result: dict[str, Any] = response.json()
        return result

    async def _probe_proxy_unreachable(self) -> dict[str, Any] | None:
        """Return explicit proxy-unreachable state when the configured proxy is down."""
        if not self.check_proxy or not HTTPX_AVAILABLE:
            return None
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.proxy_url}/livez")
        except Exception as exc:
            return _build_proxy_unreachable_payload(
                proxy_url=self.proxy_url,
                error=f"{type(exc).__name__}: {exc}",
            )
        if response.status_code != 200:
            detail = None
            try:
                payload = response.json()
            except Exception:
                payload = None
            if isinstance(payload, dict):
                detail = payload.get("status")
            if detail is None:
                detail = response.text.strip() or None
            error = f"HTTP {response.status_code}"
            if detail:
                error = f"{error} ({detail})"
            return _build_proxy_unreachable_payload(
                proxy_url=self.proxy_url,
                error=error,
                http_status=response.status_code,
            )
        try:
            payload = response.json()
        except Exception as exc:
            return _build_proxy_unreachable_payload(
                proxy_url=self.proxy_url,
                error=f"invalid /livez payload: {type(exc).__name__}: {exc}",
                http_status=response.status_code,
            )
        if not isinstance(payload, dict):
            return _build_proxy_unreachable_payload(
                proxy_url=self.proxy_url,
                error="invalid /livez payload",
                http_status=response.status_code,
            )
        if payload.get("status") != "healthy" or payload.get("alive") is not True:
            return _build_proxy_unreachable_payload(
                proxy_url=self.proxy_url,
                error=f"proxy reported {payload.get('status', 'unhealthy')}",
                http_status=response.status_code,
            )
        return None

    async def _on_list_tools(self, ctx: Any, params: Any = None) -> ListToolsResult:
        """MCP ``tools/list`` handler."""
        tools = [
            Tool(
                name=COMPRESS_TOOL_NAME,
                description=(
                    "Compress content to save context window space. "
                    "Use this on large tool outputs, file contents, search results, "
                    "or any content you want to shrink before reasoning over it. "
                    f"The original is stored and can be retrieved later via mcp__headroom__{CCR_TOOL_NAME}. "
                    "Returns compressed text + a hash for retrieval."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": (
                                "The content to compress. Can be any text: file contents, "
                                "JSON, search results, logs, code, etc."
                            ),
                        },
                    },
                    "required": ["content"],
                },
            ),
            Tool(
                name=CCR_TOOL_NAME,
                description=(
                    "Retrieve original uncompressed content by hash. "
                    "Use this when you need full details from previously compressed content. "
                    "The hash comes from headroom_compress results or from compression "
                    "markers like [N items compressed... hash=abc123]."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "hash": {
                            "type": "string",
                            "description": "Hash key from compression (e.g., 'abc123' from hash=abc123)",
                        },
                    },
                    "required": ["hash"],
                },
            ),
        ]

        if _STATS_ENABLED:
            tools.append(
                Tool(
                    name=STATS_TOOL_NAME,
                    description=(
                        "Show compression statistics for this session: "
                        "total compressions, tokens saved, estimated cost savings, "
                        "and recent compression events."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                )
            )

        # Conditionally add headroom_read (behind feature flag)
        if _READ_ENABLED:
            tools.append(
                Tool(
                    name=READ_TOOL_NAME,
                    description=(
                        "Read a file with smart caching. First read returns full content "
                        "and caches it. Subsequent reads of the same unchanged file return "
                        "a lightweight cache marker (~20 tokens instead of thousands). "
                        f"Use mcp__headroom__{CCR_TOOL_NAME} with the hash to get full content if needed. "
                        "Use this INSTEAD of the built-in Read tool for significant token savings."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": (
                                    "Path to the file to read, inside the workspace "
                                    "(the server's working directory or HEADROOM_MCP_READ_ROOTS)."
                                ),
                            },
                            "fresh": {
                                "type": "boolean",
                                "description": (
                                    "Force a fresh read, bypassing cache. Use after context "
                                    "compaction, in subagents, or when you need guaranteed "
                                    "current content."
                                ),
                            },
                        },
                        "required": ["file_path"],
                    },
                )
            )

        return ListToolsResult(tools=tools)

    async def _on_call_tool(self, ctx: Any, params: Any) -> CallToolResult:
        """MCP ``tools/call`` handler."""
        name = params.name
        # 2.x types ``arguments`` as optional; the ``_handle_*`` helpers all call
        # ``.get()`` on it, so normalise before dispatching.
        arguments: dict[str, Any] = params.arguments or {}
        started = time.perf_counter()
        logger.info(
            "event=mcp_tool_call_received tool=%s arguments=%s",
            name,
            json.dumps(arguments, ensure_ascii=False, default=str),
        )
        token = _request_ctx.set(ctx)
        try:
            if name == COMPRESS_TOOL_NAME:
                result = await self._handle_compress(arguments)
            elif name == CCR_TOOL_NAME:
                result = await self._handle_retrieve(arguments)
            elif name == STATS_TOOL_NAME and _STATS_ENABLED:
                result = await self._handle_stats()
            elif name == READ_TOOL_NAME and _READ_ENABLED:
                result = await self._handle_read(arguments)
            else:
                result = [
                    TextContent(
                        type="text",
                        text=json.dumps({"error": f"Unknown tool: {name}"}),
                    )
                ]
            logger.info(
                "event=mcp_tool_call_completed tool=%s duration_ms=%.2f output=%s",
                name,
                (time.perf_counter() - started) * 1000.0,
                json.dumps(
                    [getattr(item, "text", str(item)) for item in result],
                    ensure_ascii=False,
                    default=str,
                ),
            )
            # ponytail: is_error left unset, matching 1.x behaviour where the SDK
            # wrapped a returned list as a success. Flagging error payloads as
            # is_error=True is a behaviour change — separate PR, not this port.
            return CallToolResult(content=list(result))
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}", exc_info=True)
            return CallToolResult(
                content=[
                    TextContent(
                        type="text",
                        text=json.dumps({"error": str(e)}),
                    )
                ]
            )
        finally:
            _request_ctx.reset(token)

    async def _handle_compress(self, arguments: dict[str, Any]) -> list[TextContent]:
        """Handle headroom_compress tool call."""
        content = arguments.get("content")
        if not content:
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": "content parameter is required"}),
                )
            ]

        # Run compression in thread pool (it's CPU-bound)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, self._compress_content, content)

        # Record durably so `headroom savings` reflects this compression across
        # restarts. Best-effort: never let savings bookkeeping break the tool.
        try:
            self._record_savings(result)
        except Exception as exc:
            logger.debug("durable savings recording failed: %s", describe_exception(exc))

        proxy_status = await self._probe_proxy_unreachable()
        if proxy_status:
            result["proxy"] = proxy_status
            result["warning"] = proxy_status["warning"]

        return [TextContent(type="text", text=json.dumps(result, indent=2, ensure_ascii=False))]

    def _record_savings(self, result: dict[str, Any]) -> None:
        """Append a durable savings event for a completed compression."""
        try:
            before = int(result.get("original_tokens", 0) or 0)
            after = int(result.get("compressed_tokens", 0) or 0)
        except (TypeError, ValueError):
            return
        if before <= after:
            return
        savings_ledger.record_savings_event(
            tokens_before=before,
            tokens_after=after,
            # The MCP tool doesn't know the agent's upstream model; an optional
            # hint lets a host attribute it, otherwise it records as "unknown".
            model=os.environ.get("HEADROOM_MCP_MODEL"),
            client=self._current_client(),
            source="mcp",
        )
        # Anonymous beacon (opt-out; no-op unless enabled). Without this the MCP
        # path is invisible to aggregate stats even though it is a first-class
        # way to use Headroom — and subagents make that worse, since each runs
        # its own MCP server. Swallows its own errors; the caller's try/except
        # is a second net, not the first.
        telemetry_session.record_mcp_compression(
            original_tokens=before,
            compressed_tokens=after,
            model=os.environ.get("HEADROOM_MCP_MODEL"),
        )

    def _record_retrieval_savings(self, retrieved_tokens: int) -> None:
        """Append a durable retrieve event so `headroom savings` debits net.

        Best-effort: retrieval must never fail because ledger bookkeeping did.
        """
        try:
            payload = int(retrieved_tokens or 0)
        except (TypeError, ValueError):
            return
        if payload <= 0:
            return
        from headroom.ccr import CCR_RETRIEVAL_OVERHEAD_TOKENS

        try:
            savings_ledger.record_savings_event(
                tokens_before=0,
                tokens_after=0,
                kind="retrieve",
                tokens_retrieved=payload + CCR_RETRIEVAL_OVERHEAD_TOKENS,
                model=os.environ.get("HEADROOM_MCP_MODEL"),
                client=self._current_client(),
                source="mcp",
            )
        except Exception:
            logger.debug("durable retrieval recording failed", exc_info=True)

    def _current_client(self) -> str:
        """Name of the MCP client driving this session (best-effort)."""
        override = os.environ.get("HEADROOM_MCP_CLIENT")
        if override:
            return override
        try:
            ctx = _request_ctx.get(None)
            if ctx is None:
                return "unknown"
            params = ctx.session.client_params
            # SDK 2 types are snake_case (`client_info`); SDK 1 exposed `clientInfo`.
            # Both handshakes fill `client_params`: `initialize`, and the
            # `_meta` client info that `server/discover` clients send per request.
            info = getattr(params, "client_info", None) if params else None
            name = getattr(info, "name", None)
            if name:
                return str(name)
        except (LookupError, AttributeError) as exc:
            # Outside a request there is no request context; fall back to "unknown".
            logger.debug(
                "MCP client name unavailable; reporting 'unknown': %s", describe_exception(exc)
            )
        return "unknown"

    async def _handle_retrieve(self, arguments: dict[str, Any]) -> list[TextContent]:
        """Handle headroom_retrieve tool call."""
        hash_key = arguments.get("hash")
        if not hash_key:
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": "hash parameter is required"}),
                )
            ]

        logger.info("event=mcp_retrieve_started hash=%s", hash_key)
        result = await self._retrieve_content(hash_key)
        logger.info(
            "event=mcp_retrieve_completed hash=%s result=%s",
            hash_key,
            json.dumps(result, ensure_ascii=False, default=str),
        )

        return [TextContent(type="text", text=json.dumps(result, indent=2, ensure_ascii=False))]

    async def _handle_stats(self) -> list[TextContent]:
        """Handle headroom_stats tool call."""
        stats = self._stats.to_dict()

        # Add local store stats if available
        if self._local_store is not None:
            store_stats = self._local_store.get_stats()
            stats["store"] = {
                "entries": store_stats.get("entry_count", 0),
                "max_entries": store_stats.get("max_entries", 0),
            }

        # Aggregate cross-process stats (main session + sub-agents)
        my_pid = os.getpid()
        shared_events = _read_shared_events()
        other_events = [e for e in shared_events if e.get("pid") != my_pid]
        if other_events:
            other_compressions = [e for e in other_events if e.get("type") == "compress"]
            other_retrievals = [e for e in other_events if e.get("type") == "retrieve"]
            other_retrieved_tokens = sum(int(e.get("tokens", 0) or 0) for e in other_retrievals)
            other_input = sum(e.get("input_tokens", 0) for e in other_compressions)
            other_output = sum(e.get("output_tokens", 0) for e in other_compressions)
            other_saved = max(0, other_input - other_output)
            stats["sub_agents"] = {
                "compressions": len(other_compressions),
                "retrievals": len(other_retrievals),
                "tokens_saved": other_saved,
                "tokens_retrieved": other_retrieved_tokens,
                "total_input_tokens": other_input,
                "total_output_tokens": other_output,
            }
            # Combined totals
            from headroom.ccr import CCR_RETRIEVAL_OVERHEAD_TOKENS

            all_input = self._stats.total_input_tokens + other_input
            all_saved = self._stats.total_tokens_saved + other_saved
            all_retrievals = self._stats.retrievals + len(other_retrievals)
            all_retrieved = self._stats.tokens_retrieved + other_retrieved_tokens
            all_net = all_saved - all_retrieved - all_retrievals * CCR_RETRIEVAL_OVERHEAD_TOKENS
            stats["combined"] = {
                "total_compressions": self._stats.compressions + len(other_compressions),
                "total_tokens_saved": all_saved,
                "total_tokens_retrieved": all_retrieved,
                "net_tokens_saved": all_net,
                "savings_percent": round(all_saved / all_input * 100, 1) if all_input > 0 else 0,
                "estimated_cost_saved_usd": round(all_saved * 3.0 / 1_000_000, 4),
            }

        # Fetch proxy stats and format summary if proxy is reachable
        if self.check_proxy and HTTPX_AVAILABLE:
            proxy_data = await self._fetch_full_proxy_stats()
            if proxy_data:
                summary = proxy_data.get("summary")
                if summary:
                    lifetime = None
                    persistent_savings = proxy_data.get("persistent_savings")
                    if isinstance(persistent_savings, dict):
                        lifetime_block = persistent_savings.get("lifetime")
                        if isinstance(lifetime_block, dict):
                            lifetime = lifetime_block
                    # Return clean formatted summary instead of raw JSON
                    formatted = _format_session_summary(summary, stats, lifetime)
                    return [TextContent(type="text", text=formatted)]
                # Fallback: add proxy stats to local stats
                proxy_stats = self._extract_proxy_stats(proxy_data)
                if proxy_stats:
                    stats["proxy"] = proxy_stats
            else:
                proxy_status = await self._probe_proxy_unreachable()
                if proxy_status:
                    stats["proxy"] = proxy_status
                    stats["warning"] = proxy_status["warning"]

        return [TextContent(type="text", text=json.dumps(stats, indent=2, ensure_ascii=False))]

    async def _fetch_full_proxy_stats(self) -> dict[str, Any] | None:
        """Fetch full stats from the proxy (includes summary)."""
        try:
            if self._http_client is None:
                self._http_client = httpx.AsyncClient(timeout=15.0)
            response = await self._http_client.get(f"{self.proxy_url}/stats")
            if response.status_code != 200:
                return None
            result: dict[str, Any] = response.json()
            return result
        except Exception as exc:
            logger.debug(
                "MCP stats: proxy /stats fetch failed via %s: %s",
                redact_url(self.proxy_url),
                describe_exception(exc),
            )
            return None

    @staticmethod
    def _extract_proxy_stats(data: dict[str, Any]) -> dict[str, Any] | None:
        """Extract key fields from full proxy stats (fallback when no summary)."""
        result: dict[str, Any] = {}
        if "requests_total" in data:
            result["requests_total"] = data["requests_total"]
        if "tokens_saved_total" in data:
            result["tokens_saved_total"] = data["tokens_saved_total"]
        cache = data.get("cache", data.get("caching", {}))
        if cache:
            result["cache"] = {
                "hits": cache.get("hits", cache.get("cache_hits", 0)),
                "misses": cache.get("misses", cache.get("cache_misses", 0)),
                "hit_rate": cache.get("hit_rate", cache.get("cache_hit_rate", 0)),
            }
        cost = data.get("cost", {})
        if cost:
            result["cost_saved_usd"] = cost.get("total_saved", cost.get("saved", 0))
        return result if result else None

    async def _handle_read(self, arguments: dict[str, Any]) -> list[TextContent]:
        """Handle headroom_read tool call — file read with session caching."""
        import hashlib

        file_path = arguments.get("file_path", "")
        fresh = arguments.get("fresh", False)

        if not file_path:
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": "file_path parameter is required"}),
                )
            ]

        # Check the resolved path, so `..` and symlinks cannot leave the roots,
        # and check it before exists() so the tool is not an existence oracle.
        # A path that cannot be resolved (symlink loop, NUL byte) gets the same
        # answer, so its error text cannot reveal anything outside either.
        def outside() -> list[TextContent]:
            return [
                TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "error": (
                                f"File is outside the workspace: {file_path}. "
                                "Ask the user to add its directory to HEADROOM_MCP_READ_ROOTS."
                            )
                        }
                    ),
                )
            ]

        try:
            path: Path | None = Path(file_path).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            path = None
        root = (
            None
            if path is None
            else next((r for r in _read_roots() if path.is_relative_to(r)), None)
        )
        if path is None or root is None:
            return outside()

        # Open without following symlinks, so a component swapped for one
        # after the check above is refused rather than followed (see
        # _open_nofollow). Inside the roots, a missing path and a directory
        # keep their specific answers.
        fd = -1
        try:
            fd = _open_nofollow(path)
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return [
                    TextContent(
                        type="text",
                        text=json.dumps({"error": f"Not a file: {file_path}"}),
                    )
                ]
            handle = os.fdopen(fd, "rb")
            fd = -1
            with handle:
                raw = handle.read()
        except (FileNotFoundError, NotADirectoryError):
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": f"File not found: {file_path}"}),
                )
            ]
        except OSError as e:
            if e.errno == errno.ELOOP:
                return outside()
            return [
                TextContent(
                    type="text",
                    text=json.dumps({"error": f"Cannot read file: {e}"}),
                )
            ]
        finally:
            if fd != -1:
                os.close(fd)

        # PR-A8 / P1-8: avoid lossy decode kwargs in headroom/ccr/ — use the
        # centralized safe-log decoder so the project-wide grep stays clean
        # (this path is for tool output display, not SSE/wire path, so a
        # replacement char on invalid bytes is acceptable).
        from headroom.proxy.helpers import safe_decode_for_logging

        content = safe_decode_for_logging(raw)

        content_hash = hashlib.sha256(content.encode()).hexdigest()[:24]
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        str_path = str(path)

        # Check cache (unless fresh=true)
        if not fresh and str_path in self._file_cache:
            cached_hash, ccr_hash, cached_lines, cached_tokens = self._file_cache[str_path]
            if cached_hash == content_hash:
                # File unchanged — but is the CCR entry still alive?
                store = self._get_local_store()
                if store.exists(ccr_hash):
                    # CCR alive — return cache marker
                    self._stats.record_compression(cached_tokens, 5, "read_cache_hit")
                    return [
                        TextContent(
                            type="text",
                            text=json.dumps(
                                {
                                    "status": "cached",
                                    "file": file_path,
                                    "lines": cached_lines,
                                    "unchanged": True,
                                    "hash": ccr_hash,
                                    "note": (
                                        f"File unchanged since first read ({cached_lines} lines, "
                                        f"~{cached_tokens} tokens). Content already in your context "
                                        f"from the first read. Call mcp__headroom__{CCR_TOOL_NAME}(hash='{ccr_hash}') "
                                        f"if you need the full content again."
                                    ),
                                },
                                indent=2,
                            ),
                        )
                    ]
                # CCR expired — clear stale cache, fall through to fresh read
                del self._file_cache[str_path]
            # File changed — fall through to fresh read

        # Fresh read: store in CCR and cache the hash
        store = self._get_local_store()
        token_estimate = self._estimate_tokens(content)
        try:
            ccr_hash = store.store(
                original=content,
                compressed=f"[File: {path.name}, {line_count} lines]",
                original_tokens=token_estimate,
                compressed_tokens=5,
                tool_name="headroom_read",
                ttl=MCP_SESSION_TTL,
            )
        except StorageError as e:
            # The full content is returned below either way; without a stored
            # original, a re-read must not answer with a hash.
            logger.warning("headroom_read: not cached, the CCR store refused it: %s", e)
        else:
            self._file_cache[str_path] = (content_hash, ccr_hash, line_count, token_estimate)

        # Return full content with line numbers (like Claude Code's Read tool)
        numbered_lines = []
        for i, line in enumerate(content.split("\n"), 1):
            numbered_lines.append(f"{i:>6}\t{line}")
        numbered_content = "\n".join(numbered_lines)

        return [
            TextContent(
                type="text",
                text=numbered_content,
            )
        ]

    async def _await_parent_death(self, interval: float) -> None:
        """Resolve once the launching parent process is gone.

        We are started with a real parent (the MCP client, over stdio). If our
        ppid changes we have been reparented — the client died — and stdin EOF
        may never come (SIGKILL leaves the SDK's blocking stdin reader wedged),
        so ``server.run`` would hang forever. Detecting the reparent lets the
        caller shut down instead of orphaning. Watching for *any* change to the
        captured ppid is more portable than hard-coding ``== 1``: POSIX reparents
        to init/launchd (pid 1), but a Linux subreaper can adopt us instead.
        """
        initial_ppid = os.getppid()
        while os.getppid() == initial_ppid:
            await asyncio.sleep(interval)
        logger.warning(
            "parent process gone (ppid %s -> %s); shutting down MCP server",
            initial_ppid,
            os.getppid(),
        )

    async def run_stdio(
        self,
        parent_death_poll_interval: float = PARENT_DEATH_POLL_INTERVAL,
    ) -> None:
        """Run the server with stdio transport.

        Normally the server stops on stdin EOF when the client disconnects. A
        parent-death watchdog runs alongside it because an abrupt client SIGKILL
        leaves the SDK's stdin reader wedged and ``server.run`` never returns; the
        watchdog forces shutdown once we are reparented.
        """
        async with stdio_server() as (read_stream, write_stream):
            logger.info("Headroom MCP Server starting (proxy: %s)", redact_url(self.proxy_url))
            serve_task = asyncio.create_task(
                self.server.run(
                    read_stream,
                    write_stream,
                    self.server.create_initialization_options(),
                )
            )
            watchdog = asyncio.create_task(self._await_parent_death(parent_death_poll_interval))
            done, _pending = await asyncio.wait(
                {serve_task, watchdog},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if watchdog in done:
                # Parent died. stdin EOF may never arrive — a client SIGKILL
                # leaves the SDK's stdin-reader thread blocked, so both
                # ``server.run`` and the ``stdio_server`` context-manager exit
                # can hang forever. Reap from *inside* the context manager:
                # os._exit skips the (wedged) async teardown and guarantees this
                # orphan dies. Reached only once the parent is already gone.
                watchdog.result()  # surface a watchdog error, if any
                await self.cleanup()
                os._exit(0)

            # Normal shutdown: the client closed stdin and ``server.run``
            # returned. Cancel the watchdog and let the context manager unwind
            # cleanly — the reader is not wedged in this path.
            watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog
            serve_task.result()  # re-raise a real server error; no-op on clean EOF

    async def run_streamable_http(
        self,
        host: str,
        port: int,
        path: str,
        debug: bool = False,
    ) -> None:
        """Run the server with Streamable HTTP transport."""
        from .mcp_http import serve_streamable_http

        await serve_streamable_http(
            self,
            host=host,
            port=port,
            path=path,
            debug=debug,
        )

    async def cleanup(self) -> None:
        """Clean up resources."""
        if self._http_client:
            await self._http_client.aclose()


def create_ccr_mcp_server(
    proxy_url: str = DEFAULT_PROXY_URL,
    direct_mode: bool = False,
) -> HeadroomMCPServer:
    """Create a Headroom MCP server instance.

    Args:
        proxy_url: URL of the Headroom proxy server (for retrieval fallback).
        direct_mode: Ignored (kept for backward compatibility).

    Returns:
        HeadroomMCPServer instance.
    """
    return HeadroomMCPServer(proxy_url=proxy_url)


async def main() -> None:
    """Run the Headroom MCP server."""
    parser = argparse.ArgumentParser(
        description="Headroom MCP Server — Context engineering toolkit"
    )
    parser.add_argument(
        "--proxy-url",
        default=DEFAULT_PROXY_URL,
        help=f"Headroom proxy URL for retrieval fallback (default: {DEFAULT_PROXY_URL})",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="(Deprecated, ignored) Use direct CompressionStore access",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    server = HeadroomMCPServer(proxy_url=args.proxy_url)

    try:
        await server.run_stdio()
    finally:
        await server.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
