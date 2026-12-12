"""JSONL file storage implementation for Headroom SDK."""

from __future__ import annotations

import heapq
import json
import os
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

from ..config import RequestMetrics
from ..utils import format_timestamp, parse_timestamp
from .base import Storage


def _utc_bound(dt: datetime | None) -> datetime | None:
    """Normalize a filter bound to the naive UTC used by stored timestamps."""
    if dt is not None and dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


class JSONLStorage(Storage):
    """JSONL file-based metrics storage."""

    def __init__(self, file_path: str):
        """
        Initialize JSONL storage.

        Args:
            file_path: Path to JSONL file.
        """
        self.file_path = file_path
        self._ensure_file_exists()

    def _ensure_file_exists(self) -> None:
        """Create file and parent directories if they don't exist."""
        path = Path(self.file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.touch()

    def _metrics_to_dict(self, metrics: RequestMetrics) -> dict[str, Any]:
        """Convert RequestMetrics to serializable dict."""
        return {
            "id": metrics.request_id,
            "timestamp": format_timestamp(metrics.timestamp),
            "model": metrics.model,
            "stream": metrics.stream,
            "mode": metrics.mode,
            "tokens_input_before": metrics.tokens_input_before,
            "tokens_input_after": metrics.tokens_input_after,
            "tokens_output": metrics.tokens_output,
            "block_breakdown": metrics.block_breakdown,
            "waste_signals": metrics.waste_signals,
            "stable_prefix_hash": metrics.stable_prefix_hash,
            "cache_alignment_score": metrics.cache_alignment_score,
            "cached_tokens": metrics.cached_tokens,
            "cache_optimizer_used": metrics.cache_optimizer_used,
            "cache_optimizer_strategy": metrics.cache_optimizer_strategy,
            "cacheable_tokens": metrics.cacheable_tokens,
            "breakpoints_inserted": metrics.breakpoints_inserted,
            "estimated_cache_hit": metrics.estimated_cache_hit,
            "estimated_savings_percent": metrics.estimated_savings_percent,
            "semantic_cache_hit": metrics.semantic_cache_hit,
            "transforms_applied": metrics.transforms_applied,
            "tool_units_dropped": metrics.tool_units_dropped,
            "turns_dropped": metrics.turns_dropped,
            "messages_hash": metrics.messages_hash,
            "error": metrics.error,
        }

    def _dict_to_metrics(self, data: dict[str, Any]) -> RequestMetrics:
        """Convert dict to RequestMetrics."""
        return RequestMetrics(
            request_id=data["id"],
            timestamp=parse_timestamp(data["timestamp"]),
            model=data["model"],
            stream=data["stream"],
            mode=data["mode"],
            tokens_input_before=data["tokens_input_before"],
            tokens_input_after=data["tokens_input_after"],
            tokens_output=data.get("tokens_output"),
            block_breakdown=data.get("block_breakdown", {}),
            waste_signals=data.get("waste_signals", {}),
            stable_prefix_hash=data.get("stable_prefix_hash", ""),
            cache_alignment_score=data.get("cache_alignment_score", 0.0),
            cached_tokens=data.get("cached_tokens"),
            cache_optimizer_used=data.get("cache_optimizer_used"),
            cache_optimizer_strategy=data.get("cache_optimizer_strategy"),
            cacheable_tokens=data.get("cacheable_tokens", 0),
            breakpoints_inserted=data.get("breakpoints_inserted", 0),
            estimated_cache_hit=data.get("estimated_cache_hit", False),
            estimated_savings_percent=data.get("estimated_savings_percent", 0.0),
            semantic_cache_hit=data.get("semantic_cache_hit", False),
            transforms_applied=data.get("transforms_applied", []),
            tool_units_dropped=data.get("tool_units_dropped", 0),
            turns_dropped=data.get("turns_dropped", 0),
            messages_hash=data.get("messages_hash", ""),
            error=data.get("error"),
        )

    def save(self, metrics: RequestMetrics) -> None:
        """Save request metrics."""
        data = self._metrics_to_dict(metrics)
        record = json.dumps(data).encode("utf-8") + b"\n"
        journal: BinaryIO
        try:
            journal = open(self.file_path, "a+b")
        except PermissionError:
            # Write-only journals support the original append, but no tail inspection.
            journal = open(self.file_path, "ab")
        with journal as f:
            if f.readable() and f.seekable() and f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    # Keep an unfinished last line from swallowing this record.
                    record = b"\n" + record
            f.write(record)

    def get(self, request_id: str) -> RequestMetrics | None:
        """Get metrics by request ID.

        ``save`` appends, so a request saved twice has two rows; return the last
        one, matching SQLiteStorage where a later save replaces the earlier row.
        """
        latest: RequestMetrics | None = None
        for metrics in self.iter_all():
            if metrics.request_id == request_id:
                latest = metrics
        return latest

    def query(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        model: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[RequestMetrics]:
        """Query metrics with filters.

        Matches are ordered by timestamp descending, then request_id
        descending (the order SQLiteStorage.query() applies), before the
        ``[offset : offset + limit]`` page is returned. Selection is bounded
        to that window instead of materializing the full match set.

        Args:
            start_time: Filter by timestamp >= start_time.
            end_time: Filter by timestamp <= end_time.
            model: Filter by model name.
            mode: Filter by mode (audit/optimize).
            limit: Maximum results to return; must be non-negative.
            offset: Number of results to skip; must be non-negative.

        Returns:
            List of matching RequestMetrics for the requested page.

        Raises:
            ValueError: If limit or offset is negative.
        """
        if limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit}")
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if limit == 0:
            return []

        # Stored timestamps are naive UTC; apply the same normalization to filters.
        start_time = _utc_bound(start_time)
        end_time = _utc_bound(end_time)

        def _matches(metrics: RequestMetrics) -> bool:
            if start_time is not None and metrics.timestamp < start_time:
                return False
            if end_time is not None and metrics.timestamp > end_time:
                return False
            if model is not None and metrics.model != model:
                return False
            if mode is not None and metrics.mode != mode:
                return False
            return True

        filtered = (metrics for metrics in self.iter_all() if _matches(metrics))

        # Keep only the top offset + limit matches under the shared
        # timestamp DESC, request_id DESC order, then drop the offset prefix.
        top = heapq.nlargest(offset + limit, filtered, key=lambda m: (m.timestamp, m.request_id))
        return top[offset : offset + limit]

    def count(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        model: str | None = None,
        mode: str | None = None,
    ) -> int:
        """Count metrics matching filters."""
        start_time = _utc_bound(start_time)
        end_time = _utc_bound(end_time)

        count = 0

        for metrics in self.iter_all():
            if start_time is not None and metrics.timestamp < start_time:
                continue
            if end_time is not None and metrics.timestamp > end_time:
                continue
            if model is not None and metrics.model != model:
                continue
            if mode is not None and metrics.mode != mode:
                continue
            count += 1

        return count

    def iter_all(self) -> Iterator[RequestMetrics]:
        """Iterate over all stored metrics."""
        if not Path(self.file_path).exists():
            return

        with open(self.file_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    # Skip malformed lines. The journal is not rewritten.
                    continue
                if not isinstance(data, dict):
                    continue
                try:
                    yield self._dict_to_metrics(data)
                except (KeyError, TypeError, ValueError, AttributeError):
                    # Skip syntactically valid rows that are not metric objects,
                    # such as `{}` (no `id`). A later bad row must not hide an
                    # earlier valid snapshot from get(), query(), or count().
                    continue

    def get_summary_stats(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> dict[str, Any]:
        """Get summary statistics."""
        start_time = _utc_bound(start_time)
        end_time = _utc_bound(end_time)

        total_requests = 0
        total_tokens_before = 0
        total_tokens_after = 0
        total_cache_alignment = 0.0
        audit_count = 0
        optimize_count = 0

        for metrics in self.iter_all():
            if start_time is not None and metrics.timestamp < start_time:
                continue
            if end_time is not None and metrics.timestamp > end_time:
                continue

            total_requests += 1
            total_tokens_before += metrics.tokens_input_before
            total_tokens_after += metrics.tokens_input_after
            total_cache_alignment += metrics.cache_alignment_score

            if metrics.mode == "audit":
                audit_count += 1
            elif metrics.mode == "optimize":
                optimize_count += 1

        total_tokens_saved = total_tokens_before - total_tokens_after
        avg_tokens_saved = total_tokens_saved / total_requests if total_requests > 0 else 0
        avg_cache_alignment = total_cache_alignment / total_requests if total_requests > 0 else 0

        return {
            "total_requests": total_requests,
            "total_tokens_before": total_tokens_before,
            "total_tokens_after": total_tokens_after,
            "total_tokens_saved": total_tokens_saved,
            "avg_tokens_saved": avg_tokens_saved,
            "avg_cache_alignment": avg_cache_alignment,
            "audit_count": audit_count,
            "optimize_count": optimize_count,
        }

    def close(self) -> None:
        """No-op for file storage."""
        pass
