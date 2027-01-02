"""Analyze headroom proxy logs for performance insights.

Parses PERF log lines from ~/.headroom/logs/proxy-*.log* (per-worker and
per-port) and the legacy ~/.headroom/logs/proxy.log* fallback, and produces
actionable reports on token savings, cache efficiency, and transform impact.

Cost accounting is **cache-aware**: saved tokens that would have been served
from the provider's prompt cache are valued at cache_read price (~10% for
Anthropic), not the full input price.  This prevents overstating dollar savings.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from headroom import paths as _paths
from headroom.offline import pin_litellm_cost_map_local
from headroom.pricing.litellm_pricing import resolve_litellm_model

log = logging.getLogger(__name__)

LOG_DIR = _paths.log_dir()
DEFAULT_SLOW_OPTIMIZATION_MS = 500.0

# Runtime-log filenames that carry PERF records: the legacy shared
# ``proxy.log``, per-instance ``proxy-<key>.log``, and worker-specific
# ``proxy-<key>-<pid>.log``, each with optional rotation suffix ``.1``..``.5``.
# ``<key>`` is ``ProxyConfig.instance_key``: the port (digits) for a TCP proxy,
# ``uds-<sha256 hex>`` for a Unix socket proxy; the PID is digits. A positive
# match (not a ``proxy-stdio`` blacklist) so unrelated files like
# ``proxy-stdio-8787.log`` or a hypothetical ``proxy-errors.log`` are never
# ingested as PERF input.
_PERF_LOG_FILE_RE = re.compile(r"proxy(?:-(?:\d+|uds-[0-9a-f]+)(?:-\d+)?)?\.log(?:\.\d+)?$")

# Matches: 2026-03-07 13:38:31,009 - headroom.proxy - INFO - [hr_...] PERF model=... ...
# Anchored on the record header so "PERF" must open the message: a record whose
# message merely quotes "[id] PERF ..." (a client value, an upstream error) is
# not a PERF record and must not book savings.
_PERF_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) - [\w.]+ - [A-Z]+ - "
    r"\[(?P<rid>[^\]]+)\] PERF (?P<kv>.+)$"
)

# Matches: content_router: 51 msgs — ...
_ROUTER_RE = re.compile(r"content_router: (?P<msgs>\d+) msgs — (?P<detail>.+)$")

# Matches: Transform content_router: 52503 -> 26006 tokens (saved 26497)
_TRANSFORM_RE = re.compile(
    r"Transform (?P<name>\w+): (?P<before>\d+) -> (?P<after>\d+) tokens \(saved (?P<saved>\d+)\)"
)

# Matches: Pipeline complete: 52503 -> 26006 tokens (saved 26497, 50.5% reduction)
_PIPELINE_RE = re.compile(
    r"Pipeline complete: (?P<before>\d+) -> (?P<after>\d+) tokens "
    r"\(saved (?P<saved>\d+), (?P<pct>[\d.]+)% reduction\)"
)

# Matches: TOIN: 105 patterns, 3837 compressions, 0 retrievals, 0.0% retrieval rate
_TOIN_RE = re.compile(
    r"TOIN: (?P<patterns>\d+) patterns, (?P<compressions>\d+) compressions, "
    r"(?P<retrievals>\d+) retrievals, (?P<rate>[\d.]+)% retrieval rate"
)

# Matches structured stage timing logs: [hr_...] STAGE_TIMINGS {"event": "stage_timings", ...}
_STAGE_TIMINGS_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) .* \[(?P<rid>[^\]]+)\] STAGE_TIMINGS (?P<payload>.+)$"
)


# ---------------------------------------------------------------------------
# List pricing via LiteLLM
# ---------------------------------------------------------------------------

# LiteLLM already knows per-token costs for 100+ models.  We read it
# directly instead of maintaining our own pricing tables.

try:
    pin_litellm_cost_map_local()
    import litellm as _litellm

    _LITELLM_AVAILABLE = True
except ImportError:
    _LITELLM_AVAILABLE = False


def _get_list_price(model: str) -> float | None:
    """Get list input price per 1M tokens."""
    if not _LITELLM_AVAILABLE:
        return None
    resolved = resolve_litellm_model(model)
    info = _litellm.model_cost.get(resolved, {})
    cost_per_token = info.get("input_cost_per_token")
    return cost_per_token * 1_000_000 if cost_per_token else None


def _parse_kv(kv_str: str) -> dict[str, str]:
    """Parse key=value pairs from a PERF log line.

    The ``transforms=`` field is always last and its value may contain spaces
    (e.g. ``transforms=router:excluded:tool*32 read_lifecycle:stale*17``).
    Everything after ``transforms=`` is captured as a single value.
    """
    result: dict[str, str] = {}
    # Handle transforms= specially since its value contains spaces. Match it
    # only as a field of its own (after a space), never inside another value:
    # "model=transforms=x" must not shift every later field.
    padded = f" {kv_str}"
    if " transforms=" in padded:
        before, transforms_val = padded.split(" transforms=", 1)
        transform_parts: list[str] = []
        for part in transforms_val.split():
            if "=" in part:
                k, v = part.split("=", 1)
                result[k] = v
            else:
                transform_parts.append(part)
        result["transforms"] = " ".join(transform_parts).strip()
        kv_str = before
    for part in kv_str.split():
        if "=" in part:
            k, v = part.split("=", 1)
            result[k] = v
    return result


def _decode_perf_savings(value: str) -> list[dict[str, object]]:
    # Local import keeps the analyzer usable against old logs/install layouts.
    try:
        from headroom.proxy.savings_attribution import decode

        return decode(value)
    except Exception:
        return []


@dataclass
class PerfRecord:
    """A single parsed PERF log entry."""

    timestamp: str
    request_id: str
    model: str = ""
    client: str = ""
    num_messages: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_saved: int = 0
    # Tokens the forwarded request GREW by (PERF ``tok_inflated``). Both
    # endpoints are clamped — ``tok_saved`` at zero and ``tok_inflated`` at zero
    # — so a turn that left the proxy bigger reports ``tok_saved=0`` and hides
    # its growth in a field nothing downstream read. Carrying it here is what
    # lets the report state net alongside gross instead of implying they agree.
    tokens_inflated: int = 0
    tool_saved: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cache_hit_pct: int = 0
    optimization_ms: float = 0
    transforms: list[str] = field(default_factory=list)
    total_ms: float = 0.0
    tokens_out: int = 0
    ttfb_ms: float = 0.0
    stages: dict[str, float] = field(default_factory=dict)
    savings_breakdown: list[dict[str, object]] = field(default_factory=list)
    # True when the proxy answered from its own response cache and never
    # contacted the upstream. Such a turn has all-zero token counters and no
    # upstream stage timings, so without this flag it reads as a turn that
    # did nothing (#3019). Absent from pre-#3019 logs, hence the default.
    from_response_cache: bool = False


@dataclass
class RouterRecord:
    """A parsed content_router summary line."""

    timestamp: str
    num_messages: int = 0
    compressed: int = 0
    excluded: int = 0
    skipped: int = 0
    unchanged: int = 0
    content_blocks: int = 0


@dataclass
class TransformRecord:
    """A parsed per-transform line."""

    timestamp: str
    name: str = ""
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_saved: int = 0


@dataclass
class ToinRecord:
    """A parsed TOIN status line."""

    timestamp: str
    patterns: int = 0
    compressions: int = 0
    retrievals: int = 0
    retrieval_rate: float = 0.0


@dataclass
class PerfReport:
    """Aggregated performance report."""

    perf_records: list[PerfRecord] = field(default_factory=list)
    router_records: list[RouterRecord] = field(default_factory=list)
    transform_records: list[TransformRecord] = field(default_factory=list)
    toin_records: list[ToinRecord] = field(default_factory=list)
    log_files_read: int = 0
    # Rotated files skipped unopened because they were last written before the
    # requested window. Reported so coverage stays honest: `log_files_read` on
    # its own would silently understate how much log exists on disk.
    log_files_skipped: int = 0
    total_lines_parsed: int = 0
    # Window covered by the report. `requested_hours` is what the caller
    # asked for; `oldest_kept_ts` / `newest_kept_ts` are the actual
    # timestamps of the oldest and newest records that survived the
    # filter (may be narrower if the log doesn't go back that far).
    # All optional so existing callers keep working.
    requested_hours: float | None = None
    oldest_kept_ts: str | None = None
    newest_kept_ts: str | None = None
    records_filtered_out: int = 0
    records_malformed: int = 0
    # True when no time cutoff was applied (--hours 0, or a value so large it
    # overflows datetime arithmetic). The header says "all data" instead of a
    # misleading "last 0h".
    window_all_data: bool = False


# Log timestamps are emitted by Python's `logging` formatter as
# `YYYY-MM-DD HH:MM:SS,fff`. We keep the parser permissive so the perf
# CLI never throws on a stray malformed line — unparsable records are
# just kept (better to over-report than to silently drop data).
_LOG_TS_FMT = "%Y-%m-%d %H:%M:%S,%f"


def _parse_log_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts, _LOG_TS_FMT)
    except ValueError:
        return None


@contextmanager
def _open_log_tail(log_file: Path, max_tail_bytes: int | None) -> Iterator[Iterable[str]]:
    """Yield log lines, optionally only those inside the last N bytes.

    Without a cap this is a plain full-file text read.

    With a cap, one bounded window is read, ending at the size observed on
    entry. Reading the window up front rather than seeking and then streaming
    to EOF is what keeps the promise the cap makes: a single log line can be
    arbitrarily long (the proxy log carries untruncated wire previews), so a
    seek followed by an unbounded ``readline`` can pull in far more than the
    cap, and streaming to EOF would also keep following a file that is being
    appended to while the report is built.

    Seeking happens on the raw binary stream because a byte offset is not a
    valid ``TextIOWrapper.seek`` cookie. One byte before the window is read
    too, so an offset that already sits on a line start is distinguishable
    from one that landed inside a line; only the latter discards a partial
    record. Without that extra byte an aligned offset silently drops the
    first complete record in the window.
    """
    if not max_tail_bytes or max_tail_bytes <= 0:
        with open(log_file, encoding="utf-8", errors="replace") as text:
            yield text
        return

    with open(log_file, "rb", buffering=0) as raw:
        size = os.fstat(raw.fileno()).st_size
        offset = max(0, size - max_tail_bytes)
        start = max(0, offset - 1)
        raw.seek(start)
        window = raw.read(size - start)

    if offset == 0:
        yield io.StringIO(window.decode("utf-8", errors="replace"), newline=None)
        return

    if window[:1] == b"\n":
        window = window[1:]
    else:
        _, newline, window = window.partition(b"\n")
        if not newline:
            # The window is one unterminated line, so it holds no complete
            # record. Parsing its tail would invent a truncated one.
            window = b""
    yield io.StringIO(window.decode("utf-8", errors="replace"))


def parse_log_files(
    last_n_hours: float = 168.0,
    *,
    max_tail_bytes_per_file: int | None = None,
) -> PerfReport:
    """Parse all proxy log files and return structured records.

    Args:
        last_n_hours: Only include records from the last N hours (default 7 days).
            Records with un-parseable timestamps are kept (fail-open) — the
            window in the report header reflects the actual timestamps that
            survived the filter, so the user can see whether the log went
            back far enough.
        max_tail_bytes_per_file: Optional per-file cap on how many trailing
            bytes are read. ``None`` (the default, used by the CLI reports)
            reads every file in full. Callers that need a bounded latency
            more than a complete history — the live dashboard /stats
            throughput probe — pass a cap so one multi-hundred-megabyte
            proxy log cannot stall the request.

    Returns:
        PerfReport with all parsed records.
    """
    report = PerfReport()
    report.requested_hours = last_n_hours
    stages_by_rid: dict[str, dict[str, float]] = {}

    log_dir = _paths.log_dir() if os.environ.get("HEADROOM_WORKSPACE_DIR") else LOG_DIR
    if not log_dir.exists():
        return report

    # A huge --hours value (e.g. 1e9) overflows datetime arithmetic. Since
    # "look back a billion hours" is effectively "all data", treat overflow as
    # no cutoff rather than crashing with a raw OverflowError traceback.
    if last_n_hours > 0:
        try:
            cutoff: datetime | None = datetime.now() - timedelta(hours=last_n_hours)
        except OverflowError:
            cutoff = None
    else:
        cutoff = None
    report.window_all_data = cutoff is None

    def _within_window(ts_str: str | None) -> bool:
        # Fail-open: records without a parseable timestamp are kept. The
        # alternative (silent drop) makes `headroom perf` lie about coverage.
        if cutoff is None:
            return True
        ts = _parse_log_ts(ts_str)
        if ts is None:
            return True
        return ts >= cutoff

    def _track_window(ts_str: str | None) -> None:
        if not ts_str:
            return
        if report.oldest_kept_ts is None or ts_str < report.oldest_kept_ts:
            report.oldest_kept_ts = ts_str
        if report.newest_kept_ts is None or ts_str > report.newest_kept_ts:
            report.newest_kept_ts = ts_str

    # Collect log files across every proxy instance:
    #   - per-worker runtime logs: proxy-<key>-<pid>.log, rotations
    #   - standard per-instance runtime logs: proxy-<key>.log, rotations
    #   - legacy shared log (backward compat): proxy.log, proxy.log.1, ...
    # Selected by a positive filename match (``_PERF_LOG_FILE_RE``), so the
    # proxy-stdio-*.log captures (stdout/stderr, not PERF records) and any other
    # ``proxy-<word>.log`` are never fed to the parser.
    #
    # A rotated file last written before the cutoff cannot contain a record
    # inside the window, so skip it without opening it. Without this the cost
    # of a windowed query is O(total log history) rather than O(window):
    # `/stats` recomputes throughput over the last hour on a 10s cache TTL, so
    # a dashboard polling it re-read and re-regexed every byte of every
    # rotated log, forever, for an answer that lives in the tail of the newest
    # file. Measured on a developer machine with six rotations (54 MB).
    #
    # mtime is the safe discriminator: the logs are append-only, so a file
    # untouched since before the cutoff has no line written after it. Files
    # are stat'd once and the value reused for the sort.
    cutoff_epoch = cutoff.timestamp() if cutoff is not None else None
    dated_files: list[tuple[float, Path]] = []
    candidates = [p for p in log_dir.glob("proxy*.log*") if _PERF_LOG_FILE_RE.fullmatch(p.name)]
    for path in candidates:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            # Rotated away between glob and stat — nothing to read.
            continue
        if cutoff_epoch is not None and mtime < cutoff_epoch:
            report.log_files_skipped += 1
            continue
        dated_files.append((mtime, path))
    # Secondary key on the path keeps ordering deterministic when two files
    # share an mtime (glob order is not stable).
    log_files = [path for _, path in sorted(dated_files, key=lambda pair: (pair[0], str(pair[1])))]

    for log_file in log_files:
        report.log_files_read += 1
        try:
            with _open_log_tail(log_file, max_tail_bytes_per_file) as f:
                for line in f:
                    report.total_lines_parsed += 1
                    line = line.rstrip()

                    # STAGE_TIMINGS lines
                    m_stage = _STAGE_TIMINGS_RE.match(line)
                    if m_stage:
                        ts = m_stage.group("ts")
                        if not _within_window(ts):
                            report.records_filtered_out += 1
                            continue
                        _track_window(ts)
                        rid = m_stage.group("rid")
                        try:
                            import json

                            payload = json.loads(m_stage.group("payload"))
                            stages = payload.get("stages", {})
                            stages_by_rid[rid] = {
                                k: float(v) for k, v in stages.items() if v is not None
                            }
                        except Exception:
                            pass
                        continue

                    # PERF lines (richest data)
                    m = _PERF_RE.match(line)
                    if m:
                        kv = _parse_kv(m.group("kv"))
                        transforms_str = kv.get("transforms", "none")
                        # Handle both old comma-separated and new space-separated *N format
                        if transforms_str == "none":
                            transforms: list[str] = []
                        elif "*" in transforms_str or " " in transforms_str:
                            # New format: "router:excluded:tool*32 read_lifecycle:stale*17"
                            transforms = []
                            for part in transforms_str.split():
                                if "*" in part:
                                    name, _ = part.rsplit("*", 1)
                                else:
                                    name = part
                                transforms.append(name)
                        else:
                            # Old comma-separated format
                            transforms = transforms_str.split(",")
                        ts = m.group("ts")
                        if not _within_window(ts):
                            report.records_filtered_out += 1
                            continue
                        try:
                            record = PerfRecord(
                                timestamp=ts,
                                request_id=m.group("rid"),
                                model=kv.get("model", ""),
                                client=kv.get("client", ""),
                                num_messages=int(kv.get("msgs", 0)),
                                tokens_before=int(kv.get("tok_before", 0)),
                                tokens_after=int(kv.get("tok_after", 0)),
                                tokens_saved=int(kv.get("tok_saved", 0)),
                                tokens_inflated=int(kv.get("tok_inflated", 0)),
                                tool_saved=int(kv.get("tool_saved", 0)),
                                savings_breakdown=_decode_perf_savings(kv.get("savings", "none")),
                                cache_read=int(kv.get("cache_read", 0)),
                                cache_write=int(kv.get("cache_write", 0)),
                                cache_hit_pct=int(kv.get("cache_hit_pct", 0)),
                                optimization_ms=float(kv.get("opt_ms", 0)),
                                transforms=transforms,
                                total_ms=float(kv.get("total_ms", 0)),
                                tokens_out=int(kv.get("tok_out", 0)),
                                ttfb_ms=float(kv.get("ttfb_ms", 0)),
                                from_response_cache=kv.get("cached", "0") == "1",
                                stages=stages_by_rid.get(m.group("rid"), {}),
                            )
                        except ValueError:
                            # A non-numeric field is not a PERF line Headroom wrote
                            # (e.g. text a client put into a logged model id).
                            report.records_malformed += 1
                            continue
                        _track_window(ts)
                        report.perf_records.append(record)
                        continue

                    # content_router summary lines
                    if "content_router:" in line and "msgs" in line:
                        m2 = _ROUTER_RE.search(line)
                        if m2:
                            ts = line[:23]
                            if not _within_window(ts):
                                report.records_filtered_out += 1
                                continue
                            _track_window(ts)
                            detail = m2.group("detail")
                            rec = RouterRecord(
                                timestamp=ts,
                                num_messages=int(m2.group("msgs")),
                            )
                            # Parse counts from detail string
                            for part in detail.split(","):
                                part = part.strip()
                                num_match = re.match(r"(\d+)\s+(\w+)", part)
                                if num_match:
                                    count = int(num_match.group(1))
                                    kind = num_match.group(2)
                                    if kind == "compressed":
                                        rec.compressed = count
                                    elif kind == "excluded":
                                        rec.excluded = count
                                    elif kind == "skipped":
                                        rec.skipped = count
                                    elif kind == "unchanged":
                                        rec.unchanged = count
                                    elif kind == "content" and "block" in part:
                                        rec.content_blocks = count
                            report.router_records.append(rec)
                            continue

                    # Per-transform lines
                    m3 = _TRANSFORM_RE.search(line)
                    if m3:
                        ts = line[:23]
                        if not _within_window(ts):
                            report.records_filtered_out += 1
                            continue
                        _track_window(ts)
                        report.transform_records.append(
                            TransformRecord(
                                timestamp=ts,
                                name=m3.group("name"),
                                tokens_before=int(m3.group("before")),
                                tokens_after=int(m3.group("after")),
                                tokens_saved=int(m3.group("saved")),
                            )
                        )
                        continue

                    # TOIN status lines
                    m4 = _TOIN_RE.search(line)
                    if m4:
                        ts = line[:23]
                        if not _within_window(ts):
                            report.records_filtered_out += 1
                            continue
                        _track_window(ts)
                        report.toin_records.append(
                            ToinRecord(
                                timestamp=ts,
                                patterns=int(m4.group("patterns")),
                                compressions=int(m4.group("compressions")),
                                retrievals=int(m4.group("retrievals")),
                                retrieval_rate=float(m4.group("rate")),
                            )
                        )

        except OSError:
            continue

    return report


def _as_number(value: object, cast: type) -> int | float:
    """Coerce a self-reported savings figure, or 0 if it is not a number.

    `savings=` is base64 JSON written by whatever plugin recorded it, and
    `decode()` validates only that each item is a dict -- so a source can put a
    string like "lots" in `tokens`. An isinstance check does not save you here:
    `str` passes it and `int("lots")` then raises, which took down the WHOLE
    report rather than skipping one bad row. A report must not be crashable by
    the data it reports on.
    """
    try:
        out = cast(value)  # type: ignore[call-arg]
    except (TypeError, ValueError, OverflowError):
        return cast(0)  # type: ignore[call-arg,no-any-return]
    # Finiteness only, matching what the WRITE side enforces (see MAX_STAGE_MS in
    # savings_attribution): inf/nan survive a float() cast and render as "inf",
    # which is not a measurement. A merely large finite value is left alone --
    # capping it here would invent a limit the recording side does not have.
    if isinstance(out, float) and not math.isfinite(out):
        return cast(0)  # type: ignore[call-arg,no-any-return]
    return out  # type: ignore[no-any-return]


# Stage-level Transform lines must account for at least this share of the
# PERF message total before the human report shows Transform Effectiveness.
# Below it the table describes a sliver of the savings and its row percentages
# mislead more than the rows inform (#5348).
_MIN_TRANSFORM_TABLE_SHARE = 0.10


def format_report(report: PerfReport) -> str:
    """Format a PerfReport into a human-readable string."""
    lines: list[str] = []

    if not report.perf_records and not report.router_records:
        lines.append("No performance data found in ~/.headroom/logs/")
        lines.append("")
        lines.append("Start the proxy to begin collecting data:")
        lines.append("  headroom proxy")
        return "\n".join(lines)

    # Header
    lines.append("Headroom Performance Report")
    lines.append("=" * 60)
    if report.requested_hours is not None:
        window_label = "all data" if report.window_all_data else f"last {report.requested_hours:g}h"
        if report.oldest_kept_ts and report.newest_kept_ts:
            window_str = (
                f"Window: {window_label} "
                f"(actual data: {report.oldest_kept_ts[:19]} → "
                f"{report.newest_kept_ts[:19]})"
            )
        else:
            window_str = f"Window: {window_label} (no records found in window)"
        lines.append(window_str)
        if report.records_filtered_out > 0:
            lines.append(
                f"Records outside window:  {report.records_filtered_out:,} "
                "(filtered out — increase --hours to include them)"
            )
        if report.records_malformed > 0:
            lines.append(
                f"Malformed PERF lines:    {report.records_malformed:,} "
                "(skipped — a numeric field did not parse)"
            )
    lines.append("")

    records = report.perf_records

    if records:
        # Overview
        total_before = sum(r.tokens_before for r in records)
        total_after = sum(r.tokens_after for r in records)
        total_saved = sum(r.tokens_saved for r in records)
        total_tool_saved = sum(r.tool_saved for r in records)
        total_headline_saved = total_saved + total_tool_saved
        pct = (total_saved / total_before * 100) if total_before > 0 else 0
        # All-layers denominator: deferred tool schemas were never in tok_before (they
        # don't reach count_messages), so the pre-Headroom world is tok_before + them.
        # Same construction the proxy's /api/stats uses for total_before_compression —
        # the headline number and the headline percent must share a numerator, or the
        # tile reads "60,920 saved (0.1%)" off two different definitions of saved.
        headline_before = total_before + total_tool_saved
        headline_pct = (total_headline_saved / headline_before * 100) if headline_before > 0 else 0

        lines.append(f"Requests:     {len(records)}")
        lines.append(f"Tokens:       {total_before:,} -> {total_after:,} ({pct:.1f}% messages)")
        # ONE headline. Tool-schema deferral can't move tok_before/after (messages never
        # include tool bytes), so it used to render as a rival "Tool saved" line — which
        # read as a side metric and hid the win on tool-heavy turns where tok_saved=0.
        lines.append(f"Tokens saved: {total_headline_saved:,} ({headline_pct:.1f}% reduction)")
        # Gross vs net. ``tok_saved`` is clamped at zero per request, so turns
        # where Headroom made the body BIGGER (CCR proactive expansion, memory
        # injection) contribute nothing negative to the headline — their growth
        # lands in ``tok_inflated`` instead, which nothing here used to read.
        # Printing "321,239,562 -> 313,274,727" directly above "8,455,763 saved"
        # implies the two reconcile; they differ by exactly the inflation. Show
        # it whenever it is non-zero so the arithmetic closes on the page.
        total_inflated = sum(r.tokens_inflated for r in records)
        if total_inflated > 0:
            lines.append(
                f"  · inflated      {total_inflated:,} "
                f"(net message reduction {total_before - total_after:,})"
            )
        if total_tool_saved > 0:
            lines.append(f"  · messages       {max(0, total_saved):,}")
            lines.append(f"  · tool schemas   {total_tool_saved:,}")
        lines.append("")

        audit = build_savings_audit(report)
        lines.append("Savings Audit")
        lines.append("-" * 40)
        lines.append(
            "  Raw prompt reduction: "
            f"{audit['prompt_reduction_tokens']:,} tokens "
            f"({audit['prompt_reduction_pct']:.1f}%)"
        )
        lines.append(
            "  Logged savings:       "
            f"{audit['logged_tokens_saved']:,} tokens "
            f"({audit['logged_savings_pct']:.1f}%)"
        )
        lines.append(f"  Accounting delta:     {audit['accounting_delta_tokens']:+,} tokens")
        delta_count = audit["record_counts"]["with_accounting_delta"]
        if delta_count:
            lines.append(f"  Records with delta:   {delta_count}/{len(records)}")
        impossible_count = audit["record_counts"]["logged_saved_gt_tokens_before"]
        if impossible_count:
            lines.append(f"  Impossible records:   {impossible_count} saved more than before")
        lines.append("")

        # Per-model breakdown with list prices
        by_model: dict[str, list[PerfRecord]] = {}
        for r in records:
            by_model.setdefault(r.model, []).append(r)

        lines.append("Per-Model Breakdown")
        lines.append("-" * 40)
        for model, model_recs in sorted(by_model.items()):
            # Same all-layers construction as the headline above. This loop used to
            # sum ``tokens_saved`` alone, so every row reported message compression
            # only while the headline it sat under counted deferral too. The rows
            # then failed to add up to the total printed inches above them — in the
            # report that prompted this, four rows summing to 36,071 under a
            # headline of 625,277, because 589,206 tokens of tool-schema deferral
            # had no row to land in. A tool-heavy model read "0 tokens saved".
            m_saved = sum(r.tokens_saved for r in model_recs)
            m_tool_saved = sum(r.tool_saved for r in model_recs)
            m_headline_saved = m_saved + m_tool_saved
            m_before = sum(r.tokens_before for r in model_recs)
            m_headline_before = m_before + m_tool_saved
            m_pct = (m_headline_saved / m_headline_before * 100) if m_headline_before > 0 else 0
            list_price = _get_list_price(model)
            price_str = f"${list_price:.2f}/MTok" if list_price else "unknown"
            est_str = (
                f"  ~${m_headline_saved * list_price / 1_000_000:.2f} at list price"
                if list_price
                else ""
            )
            lines.append(
                f"  {model}: {len(model_recs)} reqs, "
                f"{m_headline_saved:,} tokens saved ({m_pct:.0f}%), "
                f"list price {price_str}{est_str}"
            )
            # Only split the row when there is a split to show; a compression-only
            # model keeps the single-line shape it has always had.
            if m_tool_saved > 0:
                lines.append(
                    f"      · messages {max(0, m_saved):,}  · tool schemas {m_tool_saved:,}"
                )
        lines.append("  * Actual bill savings depend on provider caching behavior")
        lines.append("")

        # Cache analysis
        cache_records = [r for r in records if (r.cache_read + r.cache_write) > 0]
        if cache_records:
            lines.append("Cache Performance")
            lines.append("-" * 40)
            total_cr = sum(r.cache_read for r in cache_records)
            total_cw = sum(r.cache_write for r in cache_records)
            total_cache = total_cr + total_cw
            hit_pct = (total_cr / total_cache * 100) if total_cache > 0 else 0
            lines.append(f"  Cache read:    {total_cr:,} tokens")
            lines.append(f"  Cache write:   {total_cw:,} tokens")
            lines.append(f"  Hit rate:      {hit_pct:.1f}%")

            # Identify cache instability: requests where write >> read
            unstable = [r for r in cache_records if r.cache_write > r.cache_read * 2]
            if unstable:
                lines.append(
                    f"  Unstable:      {len(unstable)}/{len(cache_records)} requests "
                    f"had cache_write > 2x cache_read"
                )

            # Show cache progression (first 5 vs last 5)
            if len(cache_records) >= 10:
                first5_cr = sum(r.cache_read for r in cache_records[:5])
                first5_cw = sum(r.cache_write for r in cache_records[:5])
                last5_cr = sum(r.cache_read for r in cache_records[-5:])
                last5_cw = sum(r.cache_write for r in cache_records[-5:])
                lines.append(f"  First 5 avg:   read={first5_cr // 5:,} write={first5_cw // 5:,}")
                lines.append(f"  Last 5 avg:    read={last5_cr // 5:,} write={last5_cw // 5:,}")
                if last5_cr > first5_cr * 2:
                    lines.append("  -> Cache stabilizing over conversation lifetime")
                elif first5_cw > first5_cr * 3:
                    lines.append(
                        "  ! Early turns have poor cache hits — "
                        "compression decisions may be flipping"
                    )
            lines.append("")

        # Optimization latency
        opt_times = [r.optimization_ms for r in records if r.optimization_ms > 0]
        if opt_times:
            overhead = build_overhead_summary(report)
            opt_stats = overhead["optimization_ms"]
            lines.append("Optimization Overhead")
            lines.append("-" * 40)
            lines.append(f"  Average:     {opt_stats['average_ms']:.0f}ms")
            lines.append(
                "  p50/p95/p99: "
                f"{opt_stats['p50_ms']:.0f} / "
                f"{opt_stats['p95_ms']:.0f} / "
                f"{opt_stats['p99_ms']:.0f}ms"
            )
            lines.append(f"  Max:         {opt_stats['max_ms']:.0f}ms")
            if opt_stats["slow_request_count"]:
                lines.append(
                    f"  >{overhead['slow_threshold_ms']:.0f}ms:      "
                    f"{opt_stats['slow_request_count']} requests "
                    f"({opt_stats['slow_request_pct']:.1f}%)"
                )
            if overhead["stage_breakdown"]:
                lines.append("  Slowest stages:")
                for stage in overhead["stage_breakdown"][:3]:
                    lines.append(
                        f"    {stage['stage']}: total {stage['total_ms']:.0f}ms, "
                        f"p95 {stage['p95_ms']:.0f}ms, max {stage['max_ms']:.0f}ms"
                    )
            lines.append("")

        # Throughput
        tp = calculate_throughput(report)
        rolling = tp["rolling"]
        current = tp["current"]
        if rolling["input_wall_clock"] > 0 or rolling["input_active_p50"] > 0:
            lines.append("Throughput")
            lines.append("-" * 40)
            lines.append(
                f"  Input (wall-clock):   {rolling['input_wall_clock']:.1f} tok/s"
                f" (current: {current['input_wall_clock']:.1f} tok/s)"
            )
            lines.append(
                f"  Input (active p50/95): {rolling['input_active_p50']:.1f} / {rolling['input_active_p95']:.1f} tok/s"
                f" (current: {current['input_active_p50']:.1f} / {current['input_active_p95']:.1f} tok/s)"
            )
            if rolling["compression_p50"] > 0:
                lines.append(
                    f"  Compression (p50/95):  {rolling['compression_p50']:.1f} / {rolling['compression_p95']:.1f} tok/s"
                    f" (current: {current['compression_p50']:.1f} / {current['compression_p95']:.1f} tok/s)"
                )
            lines.append(
                f"  Forward (p50/95):      {rolling['forward_p50']:.1f} / {rolling['forward_p95']:.1f} tok/s"
                f" (current: {current['forward_p50']:.1f} / {current['forward_p95']:.1f} tok/s)"
            )
            if rolling["generation_p50"] > 0:
                lines.append(
                    f"  Generation (p50/95):   {rolling['generation_p50']:.1f} / {rolling['generation_p95']:.1f} tok/s"
                    f" (current: {current['generation_p50']:.1f} / {current['generation_p95']:.1f} tok/s)"
                )
            lines.append("")

        # Conversation size distribution
        msg_counts = [r.num_messages for r in records if r.num_messages > 0]
        if msg_counts:
            lines.append("Conversation Size")
            lines.append("-" * 40)
            lines.append(f"  Min msgs:  {min(msg_counts)}")
            lines.append(f"  Max msgs:  {max(msg_counts)}")
            lines.append(f"  Avg msgs:  {sum(msg_counts) // len(msg_counts)}")
            lines.append("")

    # Transform effectiveness (from transform_records).
    #
    # Transform lines only cover engines that emit them (today: the SDK
    # TransformPipeline), while PERF's tok_saved is the per-request running
    # total across every path. When the stage lines account for only a small
    # slice of that total, rendering the table invites the wrong conclusion
    # ("content_router: 0.0% avg reduction" against 10M saved) — omit it
    # instead (#5348).
    perf_total = sum(r.tokens_saved for r in report.perf_records)
    table_total = sum(r.tokens_saved for r in report.transform_records)
    show_transform_table = bool(report.transform_records) and not (
        perf_total > 0 and table_total < perf_total * _MIN_TRANSFORM_TABLE_SHARE
    )
    if show_transform_table:
        lines.append("Transform Effectiveness")
        lines.append("-" * 40)
        by_name: dict[str, list[TransformRecord]] = {}
        for tr in report.transform_records:
            by_name.setdefault(tr.name, []).append(tr)
        for name, recs in sorted(by_name.items(), key=lambda x: -sum(r.tokens_saved for r in x[1])):
            total_s = sum(r.tokens_saved for r in recs)
            total_b = sum(r.tokens_before for r in recs)
            avg_pct = (total_s / total_b * 100) if total_b > 0 else 0
            lines.append(
                f"  {name}: {avg_pct:.1f}% avg reduction, {len(recs)} uses, {total_s:,} saved"
            )
        # This table is built ONLY from "Transform NAME: B -> A tokens (saved N)"
        # lines, which just one engine emits (transforms/pipeline.py). The
        # OpenAI-Responses engine (transforms/compression_units.py +
        # compression_batches.py) applies the same strategies and contains no
        # logging calls at all, so none of its work appears above. On real
        # traffic that hid ~7M of ~8.5M message-token savings — the table read
        # "content_router: 189,783 saved" against a PERF total 44x larger, which
        # invites exactly the wrong conclusion about which compressors work.
        #
        # State the divergence, NOT a coverage ratio. The two totals are
        # different populations and neither strictly contains the other: the
        # Transform lines carry no request_id, fire once per pipeline STAGE (so
        # several can describe one request), and are emitted before the forwarder
        # decides anything — a mutation later discarded by the signed-thinking
        # byte-lock still logs its "saved" here while the request's PERF line
        # correctly reports 0. So "table covers X of Y" would be a false subset
        # claim in both directions; report the two sums and let the reader judge.
        if table_total != perf_total:
            lines.append(
                f"  ! stage-level total {table_total:,} != PERF message total {perf_total:,} "
                "— this table sees only engines that emit a Transform line, counts "
                "per stage, and does not check whether the mutation shipped"
            )
        lines.append("")

    # Savings attributed to a named source (extensions, plugins, hooks).
    #
    # The PERF line has carried this all along in `savings=` and the parser has
    # decoded it into `savings_breakdown` since it was added -- but nothing ever
    # RENDERED it, so an operator reading this report could not see that a paid
    # extension had contributed anything at all.
    #
    # USD is reported next to tokens rather than folded into the headline because
    # the two are different quantities and one source cannot produce both. A
    # router that sends the SAME tokens to a cheaper model saves dollars and
    # exactly zero tokens; every token-savings channel in the proxy would record
    # it as nothing. Showing `$` beside a `0 tokens` row is the honest rendering
    # of that, and collapsing them into one number would be an invented saving.
    from headroom.proxy.savings_attribution import event_count

    by_source: dict[tuple[str, bool], dict[str, float]] = {}
    for record in report.perf_records:
        for item in getattr(record, "savings_breakdown", ()) or ():
            source = str(item.get("source") or "other")
            realized = bool(item.get("realized", True))
            row = by_source.setdefault((source, realized), {"events": 0, "tokens": 0, "usd": 0.0})
            row["events"] += event_count(item)
            row["tokens"] += max(0, _as_number(item.get("tokens"), int))
            row["usd"] += _as_number(item.get("usd"), float)
    if by_source:
        lines.append("Savings by Source")
        lines.append("-" * 40)
        for (source, realized), row in sorted(
            by_source.items(), key=lambda kv: (-kv[1]["usd"], -kv[1]["tokens"])
        ):
            usd = f"  ${row['usd']:,.2f}" if row["usd"] else ""
            # "projected" is not a hedge: an unrealized row is a saving the
            # source computed against a baseline that did not run, so it cannot
            # be reconciled against the bill the way a realized one can.
            tag = "" if realized else "  (projected)"
            lines.append(
                f"  {source}: {int(row['events']):,} events, "
                f"{int(row['tokens']):,} tokens{usd}{tag}"
            )
        lines.append(
            "  Sources self-report. A row with 0 tokens and a $ figure changed the "
            "MODEL, not the payload — no tokens were removed."
        )
        lines.append("")

    # Router routing breakdown
    if report.router_records:
        lines.append("Content Router Routing")
        lines.append("-" * 40)
        total_compressed = sum(r.compressed for r in report.router_records)
        total_excluded = sum(r.excluded for r in report.router_records)
        total_skipped = sum(r.skipped for r in report.router_records)
        total_unchanged = sum(r.unchanged for r in report.router_records)
        total_all = total_compressed + total_excluded + total_skipped + total_unchanged
        if total_all > 0:
            lines.append(
                f"  Compressed:  {total_compressed} ({total_compressed / total_all * 100:.0f}%)"
            )
            lines.append(
                f"  Excluded:    {total_excluded} ({total_excluded / total_all * 100:.0f}%) — Read/Glob outputs"
            )
            lines.append(
                f"  Skipped:     {total_skipped} ({total_skipped / total_all * 100:.0f}%) — below size floor"
            )
            lines.append(
                f"  Unchanged:   {total_unchanged} ({total_unchanged / total_all * 100:.0f}%) — ratio too high"
            )
            # These four buckets are NOT the router's full outcome space — the
            # `[router] route_counts=` line carries 17 keys, and the ones omitted
            # here (cache_hit, system_msg, error_protected, already_compressed,
            # …) are individually larger than "Excluded". Percentages taken over
            # this subset therefore overstate every share: on real traffic the
            # "skipped" bucket read 77% here against 49.5% of actual terminal
            # fates, which reads as a mis-set threshold rather than a narrow
            # denominator. Say what the denominator is instead of implying it is
            # everything.
            lines.append(
                f"  (shares are of these 4 buckets only, n={total_all}; "
                "see `[router] route_counts=` for the full outcome space)"
            )
        if total_excluded > total_compressed * 3:
            lines.append("  ! Excluded tools dominate — consider compressing stale Read outputs")
        lines.append("")

    # TOIN status — log-derived counters first, then live-store highlights.
    if report.toin_records:
        latest = report.toin_records[-1]
        lines.append("TOIN Learning")
        lines.append("-" * 40)
        lines.append(f"  Patterns:     {latest.patterns}")
        lines.append(f"  Compressions: {latest.compressions:,}")
        lines.append(f"  Retrievals:   {latest.retrievals} ({latest.retrieval_rate}%)")
        if latest.retrieval_rate == 0 and latest.compressions > 100:
            lines.append("  ! 0% retrieval rate — TOIN learning but never used")
        lines.append("")

    # TOIN highlights — read the live on-disk pattern store and surface
    # strategy distribution + top high-impact patterns in human-readable
    # form. Pattern keys are opaque hashes, so the actionable signal is
    # *which strategies are winning* and *how many patterns have crossed
    # the recommendation threshold*. Best-effort: if TOIN isn't installed
    # or the store is empty, we skip the section silently.
    toin_lines = _format_toin_highlights()
    if toin_lines:
        lines.extend(toin_lines)
        lines.append("")

    # Recommendations
    recommendations = _generate_recommendations(report)
    if recommendations:
        lines.append("Recommendations")
        lines.append("-" * 40)
        for i, rec in enumerate(recommendations, 1):
            lines.append(f"  {i}. {rec}")
        lines.append("")

    # Footer
    lines.append(
        f"Log files: {report.log_files_read} | Lines parsed: {report.total_lines_parsed:,}"
    )
    lines.append(f"Log dir: {_paths.log_dir()}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Machine-readable views (JSON / CSV) — issue #595
# ---------------------------------------------------------------------------
#
# `parse_log_files()` already returns a fully-structured `PerfReport`; these
# helpers expose it without forcing CI pipelines, dashboards, or agent
# harnesses to scrape the colored text report. The aggregate numbers mirror
# `format_report()` exactly so a JSON consumer and a human reading the report
# never disagree.

# Column order for the per-record (`--raw`) machine output. Kept as a module
# constant so the CLI's CSV writer and any external consumer share one source
# of truth.
PERF_RECORD_FIELDS = [
    "timestamp",
    "request_id",
    "model",
    "client",
    "num_messages",
    "tokens_before",
    "tokens_after",
    "tokens_saved",
    "tool_saved",
    "cache_read",
    "cache_write",
    "cache_hit_pct",
    "optimization_ms",
    "transforms",
    "total_ms",
    "tokens_out",
    "ttfb_ms",
    "stages",
    "savings_breakdown",
    # Appended last so every existing CSV column keeps its position; a reader
    # that indexes by name is unaffected either way.
    "from_response_cache",
    "tokens_inflated",
]


def _pct(saved: int, before: int) -> float:
    """Reduction percentage, rounded to 1dp, guarding divide-by-zero."""
    return round(saved / before * 100, 1) if before > 0 else 0.0


def _prompt_reduction_tokens(record: PerfRecord) -> int:
    """Raw prompt-token delta for a record, excluding cache/accounting effects."""
    return max(record.tokens_before - record.tokens_after, 0)


def _audit_record(record: PerfRecord) -> dict:
    prompt_reduction = _prompt_reduction_tokens(record)
    return {
        "timestamp": record.timestamp,
        "request_id": record.request_id,
        "model": record.model,
        "client": record.client,
        "tokens_before": record.tokens_before,
        "tokens_after": record.tokens_after,
        "logged_tokens_saved": record.tokens_saved,
        "prompt_reduction_tokens": prompt_reduction,
        "accounting_delta_tokens": record.tokens_saved - prompt_reduction,
        "cache_read_tokens": record.cache_read,
        "cache_write_tokens": record.cache_write,
        "optimization_ms": record.optimization_ms,
        "transforms": record.transforms,
    }


def _record_accounting_reasons(record: PerfRecord) -> list[str]:
    reasons: list[str] = []
    if min(record.tokens_before, record.tokens_after, record.tokens_saved) < 0:
        reasons.append("negative_token_count")
    if record.tokens_before > 0 and record.tokens_saved > record.tokens_before:
        reasons.append("logged_saved_gt_tokens_before")
    if record.tokens_after > record.tokens_before and record.tokens_saved > 0:
        reasons.append("prompt_grew_but_logged_savings_positive")
    if record.tokens_saved != _prompt_reduction_tokens(record):
        reasons.append("logged_saved_ne_prompt_delta")
    return reasons


def build_savings_audit(report: PerfReport, *, limit: int = 10) -> dict:
    """Explain how headline savings relate to raw before/after token deltas."""
    records = report.perf_records
    total_before = sum(r.tokens_before for r in records)
    total_after = sum(r.tokens_after for r in records)
    logged_saved = sum(r.tokens_saved for r in records)
    prompt_reduction = sum(_prompt_reduction_tokens(r) for r in records)
    prompt_growth = sum(max(r.tokens_after - r.tokens_before, 0) for r in records)
    accounting_delta = logged_saved - prompt_reduction

    records_with_delta = [r for r in records if r.tokens_saved != _prompt_reduction_tokens(r)]
    impossible_saved_gt_before = [
        r for r in records if r.tokens_before > 0 and r.tokens_saved > r.tokens_before
    ]
    prompt_growth_with_savings = [
        r for r in records if r.tokens_after > r.tokens_before and r.tokens_saved > 0
    ]
    negative_token_counts = [
        r for r in records if min(r.tokens_before, r.tokens_after, r.tokens_saved) < 0
    ]

    suspicious_records = []
    for record in sorted(
        records_with_delta,
        key=lambda r: abs(r.tokens_saved - _prompt_reduction_tokens(r)),
        reverse=True,
    )[:limit]:
        suspicious_records.append(
            {
                **_audit_record(record),
                "reasons": _record_accounting_reasons(record),
            }
        )

    return {
        "formula": {
            "raw_prompt_reduction": "sum(max(tokens_before - tokens_after, 0))",
            "logged_savings": "sum(tokens_saved)",
            "accounting_delta": "logged_savings - raw_prompt_reduction",
        },
        "total_tokens_before": total_before,
        "total_tokens_after": total_after,
        "logged_tokens_saved": logged_saved,
        "logged_savings_pct": _pct(logged_saved, total_before),
        "prompt_reduction_tokens": prompt_reduction,
        "prompt_reduction_pct": _pct(prompt_reduction, total_before),
        "prompt_growth_tokens": prompt_growth,
        "accounting_delta_tokens": accounting_delta,
        "record_counts": {
            "total": len(records),
            "with_accounting_delta": len(records_with_delta),
            "logged_saved_gt_tokens_before": len(impossible_saved_gt_before),
            "prompt_grew_but_logged_savings_positive": len(prompt_growth_with_savings),
            "negative_token_count": len(negative_token_counts),
        },
        "top_saving_requests": [
            _audit_record(r)
            for r in sorted(records, key=lambda rec: rec.tokens_saved, reverse=True)[:limit]
        ],
        "suspicious_records": suspicious_records,
    }


def _percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    sorted_data = sorted(data)
    index = (len(sorted_data) - 1) * pct
    lower = int(index)
    upper = lower + 1
    weight = index - lower
    if upper < len(sorted_data):
        return sorted_data[lower] * (1.0 - weight) + sorted_data[upper] * weight
    return sorted_data[lower]


def _latency_stats(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {
            "count": 0,
            "average_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": len(values),
        "average_ms": round(sum(values) / len(values), 2),
        "p50_ms": round(_percentile(values, 0.50), 2),
        "p95_ms": round(_percentile(values, 0.95), 2),
        "p99_ms": round(_percentile(values, 0.99), 2),
        "max_ms": round(max(values), 2),
    }


def _slowest_stage(record: PerfRecord) -> tuple[str | None, float]:
    stages = [(name, value) for name, value in record.stages.items() if value > 0]
    if not stages:
        return None, 0.0
    return max(stages, key=lambda item: item[1])


def build_overhead_summary(
    report: PerfReport,
    *,
    slow_threshold_ms: float = DEFAULT_SLOW_OPTIMIZATION_MS,
    limit: int = 10,
) -> dict:
    """Aggregate optimization latency and stage-level bottlenecks."""
    records = report.perf_records
    opt_times = [r.optimization_ms for r in records if r.optimization_ms > 0]
    total_times = [r.total_ms for r in records if r.total_ms > 0]
    slow_records = [r for r in records if r.optimization_ms > slow_threshold_ms]

    stage_values: dict[str, list[float]] = {}
    for record in records:
        for stage, value in record.stages.items():
            if value > 0:
                stage_values.setdefault(stage, []).append(value)

    stage_breakdown = []
    for stage, values in stage_values.items():
        stats = _latency_stats(values)
        stage_breakdown.append(
            {
                "stage": stage,
                **stats,
                "total_ms": round(sum(values), 2),
            }
        )
    stage_breakdown.sort(key=lambda row: row["total_ms"], reverse=True)

    top_slow_requests = []
    for record in sorted(
        [r for r in records if r.optimization_ms > 0],
        key=lambda r: r.optimization_ms,
        reverse=True,
    )[:limit]:
        slowest_stage, slowest_stage_ms = _slowest_stage(record)
        top_slow_requests.append(
            {
                "timestamp": record.timestamp,
                "request_id": record.request_id,
                "model": record.model,
                "client": record.client,
                "optimization_ms": record.optimization_ms,
                "total_ms": record.total_ms,
                "tokens_before": record.tokens_before,
                "tokens_after": record.tokens_after,
                "tokens_saved": record.tokens_saved,
                "slowest_stage": slowest_stage,
                "slowest_stage_ms": slowest_stage_ms,
                "transforms": record.transforms,
            }
        )

    return {
        "slow_threshold_ms": slow_threshold_ms,
        "optimization_ms": {
            **_latency_stats(opt_times),
            "slow_request_count": len(slow_records),
            "slow_request_pct": round(len(slow_records) / len(records) * 100, 1)
            if records
            else 0.0,
        },
        "total_ms": _latency_stats(total_times),
        "stage_breakdown": stage_breakdown,
        "top_slow_requests": top_slow_requests,
    }


def calculate_throughput(report: PerfReport) -> dict:
    records = report.perf_records
    parsed_records = []
    for r in records:
        ts = _parse_log_ts(r.timestamp)
        if ts:
            parsed_records.append((r, ts))

    if not parsed_records:
        empty = {
            "input_wall_clock": 0.0,
            "input_active_p50": 0.0,
            "input_active_p95": 0.0,
            "compression_p50": 0.0,
            "compression_p95": 0.0,
            "forward_p50": 0.0,
            "forward_p95": 0.0,
            "generation_p50": 0.0,
            "generation_p95": 0.0,
        }
        return {"rolling": empty.copy(), "current": empty.copy()}

    # Calculate window from PERF timestamps to prevent dilution from other log lines
    perf_timestamps = [pair[1] for pair in parsed_records]
    oldest = min(perf_timestamps)
    newest = max(perf_timestamps)
    window_seconds = max(1.0, (newest - oldest).total_seconds())

    rolling = _calculate_throughput_stats(records, window_seconds)

    # 5-minute window calculations
    current_records = []
    current_window_seconds = 0.0
    cutoff_5m = newest - timedelta(minutes=5)
    current_pairs = [pair for pair in parsed_records if pair[1] >= cutoff_5m]
    if current_pairs:
        current_records = [pair[0] for pair in current_pairs]
        cur_oldest = min(pair[1] for pair in current_pairs)
        current_window_seconds = max(1.0, (newest - cur_oldest).total_seconds())

    current = _calculate_throughput_stats(current_records, current_window_seconds)

    return {"rolling": rolling, "current": current}


def _calculate_throughput_stats(records: list[PerfRecord], window_seconds: float) -> dict:
    if not records:
        return {
            "input_wall_clock": 0.0,
            "input_active_p50": 0.0,
            "input_active_p95": 0.0,
            "compression_p50": 0.0,
            "compression_p95": 0.0,
            "forward_p50": 0.0,
            "forward_p95": 0.0,
            "generation_p50": 0.0,
            "generation_p95": 0.0,
        }

    # 1. Input Wall-Clock
    total_tokens_before = sum(r.tokens_before for r in records)
    input_wall = total_tokens_before / window_seconds if window_seconds > 0 else 0.0

    # 2. Input Active
    input_active_rates = []
    for r in records:
        if r.total_ms > 0:
            input_active_rates.append(r.tokens_before / (r.total_ms / 1000.0))

    # 3. Compression
    compression_rates = []
    for r in records:
        duration_ms = r.stages.get("compression_first_stage") or r.stages.get("compression")
        if duration_ms is not None and duration_ms > 0:
            compression_rates.append(r.tokens_before / (duration_ms / 1000.0))

    # 4. Effective Forward
    forward_rates = []
    for r in records:
        if r.total_ms > 0:
            forward_rates.append(r.tokens_after / (r.total_ms / 1000.0))

    # 5. Output / Generation (Approximate generation throughput)
    generation_rates = []
    for r in records:
        if r.tokens_out > 0:
            duration_ms = r.total_ms
            if r.ttfb_ms > 0 and r.total_ms > r.ttfb_ms:
                duration_ms = r.total_ms - r.ttfb_ms
            if duration_ms > 0:
                generation_rates.append(r.tokens_out / (duration_ms / 1000.0))

    return {
        "input_wall_clock": round(input_wall, 2),
        "input_active_p50": round(_percentile(input_active_rates, 0.5), 2),
        "input_active_p95": round(_percentile(input_active_rates, 0.95), 2),
        "compression_p50": round(_percentile(compression_rates, 0.5), 2),
        "compression_p95": round(_percentile(compression_rates, 0.95), 2),
        "forward_p50": round(_percentile(forward_rates, 0.5), 2),
        "forward_p95": round(_percentile(forward_rates, 0.95), 2),
        "generation_p50": round(_percentile(generation_rates, 0.5), 2),
        "generation_p95": round(_percentile(generation_rates, 0.95), 2),
    }


def build_perf_summary(report: PerfReport) -> dict:
    """Aggregate a ``PerfReport`` into a JSON-serialisable summary dict.

    The shape mirrors the human-readable ``format_report`` numbers so the same
    data drives CI regression guards (``jq '.savings_pct < 70'``), dashboards,
    and end-of-session savings summaries in agent wrappers.
    """
    records = report.perf_records

    total_before = sum(r.tokens_before for r in records)
    total_after = sum(r.tokens_after for r in records)
    total_saved = sum(r.tokens_saved for r in records)
    savings_audit = build_savings_audit(report)
    total_tool_saved = sum(r.tool_saved for r in records)
    total_headline_saved = total_saved + total_tool_saved

    total_cr = sum(r.cache_read for r in records)
    total_cw = sum(r.cache_write for r in records)
    total_cache = total_cr + total_cw
    cache_hit_pct = round(total_cr / total_cache * 100, 1) if total_cache > 0 else 0.0

    by_model_groups: dict[str, list[PerfRecord]] = {}
    for r in records:
        by_model_groups.setdefault(r.model, []).append(r)
    by_model = []
    estimated_list_price_savings_usd = 0.0
    for model, recs in sorted(by_model_groups.items()):
        m_before = sum(r.tokens_before for r in recs)
        m_after = sum(r.tokens_after for r in recs)
        m_message_saved = sum(r.tokens_saved for r in recs)
        m_tool_saved = sum(r.tool_saved for r in recs)
        m_saved = m_message_saved + m_tool_saved
        m_prompt_reduction = sum(_prompt_reduction_tokens(r) for r in recs)
        list_price = _get_list_price(model)
        if list_price:
            estimated_list_price_savings_usd += m_saved * list_price / 1_000_000
        by_model.append(
            {
                "model": model,
                "requests": len(recs),
                "tokens_before": m_before,
                "tokens_after": m_after,
                "tokens_saved": m_saved,
                "message_tokens_saved": m_message_saved,
                "tool_tokens_saved": m_tool_saved,
                "prompt_reduction_tokens": m_prompt_reduction,
                "accounting_delta_tokens": m_message_saved - m_prompt_reduction,
                "savings_pct": _pct(m_saved, m_before + m_tool_saved),
                "list_price_per_mtok": list_price,
                "estimated_list_price_savings_usd": round(m_saved * list_price / 1_000_000, 4)
                if list_price
                else None,
            }
        )

    by_transform_groups: dict[str, list[TransformRecord]] = {}
    for tr in report.transform_records:
        by_transform_groups.setdefault(tr.name, []).append(tr)
    by_transform = []
    for name, t_recs in sorted(
        by_transform_groups.items(), key=lambda kv: -sum(r.tokens_saved for r in kv[1])
    ):
        t_before = sum(r.tokens_before for r in t_recs)
        t_saved = sum(r.tokens_saved for r in t_recs)
        by_transform.append(
            {
                "transform": name,
                "uses": len(t_recs),
                "tokens_before": t_before,
                "tokens_saved": t_saved,
                "savings_pct": _pct(t_saved, t_before),
            }
        )

    from headroom.proxy.savings_attribution import event_count

    by_source_groups: dict[tuple[str, bool], dict[str, int | float | str | bool]] = {}
    for record in records:
        for item in record.savings_breakdown:
            source = str(item.get("source") or "other")
            realized = bool(item.get("realized", True))
            key = (source, realized)
            row = by_source_groups.setdefault(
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
            raw_tokens = item.get("tokens", 0)
            raw_usd = item.get("usd", 0.0)
            tokens = int(raw_tokens) if isinstance(raw_tokens, (str, int, float)) else 0
            usd = float(raw_usd) if isinstance(raw_usd, (str, int, float)) else 0.0
            row["tokens"] = int(row["tokens"]) + max(0, tokens)
            row["usd"] = round(
                float(row["usd"]) + usd,
                12,
            )
    by_source = sorted(
        by_source_groups.values(),
        key=lambda row: (-int(row["tokens"]), str(row["source"])),
    )

    return {
        "window_hours": report.requested_hours,
        "actual_window": {
            "oldest": report.oldest_kept_ts,
            "newest": report.newest_kept_ts,
        },
        "records_filtered_out": report.records_filtered_out,
        "records_malformed": report.records_malformed,
        "total_requests": len(records),
        "total_tokens_before": total_before,
        "total_tokens_after": total_after,
        # total_tokens_saved is the headline (messages + tool-schema deferral); the two
        # components stay for consumers that break the number down. See
        # headroom.proxy.tool_schema_savings_policy.
        "total_tokens_saved": total_headline_saved,
        "total_savings_pct": _pct(total_headline_saved, total_before + total_tool_saved),
        "tokens_saved": total_saved,
        "tool_saved": total_tool_saved,
        "savings_pct": _pct(total_saved, total_before),
        "estimated_list_price_savings_usd": round(estimated_list_price_savings_usd, 4),
        "savings_audit": savings_audit,
        "cache_read_tokens": total_cr,
        "cache_write_tokens": total_cw,
        "cache_hit_pct": cache_hit_pct,
        "by_model": by_model,
        "by_transform": by_transform,
        "by_source": by_source,
        "overhead": build_overhead_summary(report),
        "throughput": calculate_throughput(report),
        "log_files_read": report.log_files_read,
        "total_lines_parsed": report.total_lines_parsed,
    }


def perf_records_as_dicts(report: PerfReport) -> list[dict]:
    """Per-record view of the parsed PERF entries (for ``--raw`` machine output).

    ``transforms`` stays a list so JSON consumers keep structure; the CSV
    writer flattens it to a comma-joined string at the edge.
    """
    return [asdict(r) for r in report.perf_records]


def _format_toin_highlights() -> list[str]:
    """Render a human-readable TOIN highlights block from the live store.

    Returns an empty list when TOIN is unavailable or has no patterns.
    Pattern keys (auth_mode, model_family, structure_hash) are opaque
    hashes so we don't print them as rows — instead we group by the
    learned ``optimal_strategy`` (a human-readable string like
    ``"lossless:table(240->len=7026)"``) and surface the highest-impact
    slices via ``avg_token_reduction``.
    """
    try:
        from headroom.telemetry.toin import get_toin
    except ImportError:
        return []

    try:
        pairs = get_toin().iter_patterns()
    except Exception:  # noqa: BLE001 — perf must never fail on TOIN errors
        return []

    if not pairs:
        return []

    # Strategy distribution: how many patterns settled on each strategy.
    strategy_counts: dict[str, int] = {}
    for _key, pattern in pairs:
        strategy = pattern.optimal_strategy or "default"
        strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1

    # Top patterns by avg token reduction (the high-impact learnings).
    by_impact = sorted(
        pairs,
        key=lambda kp: kp[1].avg_token_reduction,
        reverse=True,
    )[:5]

    # How many patterns have enough samples to drive a recommendation.
    # Falls back to 0 if the threshold attr isn't reachable.
    try:
        from headroom.telemetry.toin import get_toin as _get

        threshold = _get()._config.min_samples_for_recommendation
    except Exception:  # noqa: BLE001
        threshold = 1
    qualified = sum(1 for _k, p in pairs if p.sample_size >= threshold)

    lines: list[str] = []
    lines.append("TOIN Highlights (live store)")
    lines.append("-" * 40)
    lines.append(
        f"  {qualified}/{len(pairs)} patterns have ≥{threshold} samples "
        f"(eligible for `python -m headroom.cli.toin_publish`)"
    )
    lines.append("")
    lines.append("  Strategy distribution:")
    for strategy, count in sorted(strategy_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]:
        lines.append(f"    {count:>4} pattern(s)  {strategy}")

    # Only surface patterns with non-trivial impact AND a non-default
    # strategy — single-digit-token "wins" against the default strategy
    # are noise, not insight.
    impact_rows = [
        (kp[1].avg_token_reduction, kp[1].total_compressions, kp[1].optimal_strategy or "default")
        for kp in by_impact
        if kp[1].avg_token_reduction >= 50 and (kp[1].optimal_strategy or "default") != "default"
    ]
    if impact_rows:
        lines.append("")
        lines.append("  Top patterns by avg token reduction:")
        for avg_red, n, strategy in impact_rows:
            lines.append(f"    {avg_red:>7.0f} tok avg ({n:>3} compression(s))  {strategy}")

    if qualified == 0 and len(pairs) > 0:
        lines.append("")
        lines.append(
            f"  ! No pattern has reached {threshold} samples — TOIN is still warming up. "
            "Recommendations TOML will be empty until traffic grows."
        )

    return lines


def _generate_recommendations(report: PerfReport) -> list[str]:
    """Generate actionable recommendations from the report data."""
    recs: list[str] = []

    if report.perf_records:
        cache_recs = [r for r in report.perf_records if (r.cache_read + r.cache_write) > 0]
        if cache_recs:
            total_cr = sum(r.cache_read for r in cache_recs)
            total_cw = sum(r.cache_write for r in cache_recs)
            if total_cw > total_cr * 1.5:
                recs.append(
                    "Cache prefix unstable — compression decisions may be flipping "
                    "across turns due to adaptive min_ratio threshold"
                )

            # Check early-turn instability
            if len(cache_recs) >= 5:
                first5 = cache_recs[:5]
                early_ratio = sum(r.cache_read for r in first5) / max(
                    1, sum(r.cache_write for r in first5)
                )
                if early_ratio < 0.5:
                    recs.append(
                        "First 5 turns have very low cache hit ratio — "
                        "consider pinning compression decisions for prefix stability"
                    )

        # Optimization latency
        overhead = build_overhead_summary(report)
        opt_stats = overhead["optimization_ms"]
        slow_count = int(opt_stats["slow_request_count"])
        if slow_count > len(report.perf_records) * 0.2:
            stage_hint = ""
            if overhead["stage_breakdown"]:
                stage_hint = f"; top stage: {overhead['stage_breakdown'][0]['stage']}"
            recs.append(
                f"{slow_count} requests took >{overhead['slow_threshold_ms']:.0f}ms "
                "for optimization"
                f"{stage_hint} — consider reducing heavy transforms or lowering "
                "HEADROOM_COMPRESSION_TIMEOUT_SECONDS"
            )

    if report.router_records:
        total_excluded = sum(r.excluded for r in report.router_records)
        total_compressed = sum(r.compressed for r in report.router_records)
        if total_excluded > 0 and total_compressed > 0:
            if total_excluded > total_compressed * 3:
                recs.append(
                    "Read/Glob outputs are majority of messages but excluded — "
                    "compress stale reads (>10 turns old) for significant savings"
                )

    if report.toin_records:
        latest = report.toin_records[-1]
        if latest.retrieval_rate == 0 and latest.compressions > 100:
            recs.append(
                "TOIN has 0% retrieval rate with "
                f"{latest.compressions:,} compressions — review CCR integration"
            )

    # Check cache_aligner effectiveness from transform records
    for tr in report.transform_records:
        if tr.name == "cache_aligner" and tr.tokens_saved < 10:
            recs.append(
                "cache_aligner saving <10 tokens — "
                "consider disabling (system prompt likely has no dynamic content)"
            )
            break

    return recs
