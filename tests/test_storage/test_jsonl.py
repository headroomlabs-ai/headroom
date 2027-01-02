"""Tests for JSONL storage query paging (shared newest-first contract)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from headroom.config import RequestMetrics
from headroom.storage.jsonl import JSONLStorage
from headroom.storage.sqlite import SQLiteStorage


def _metrics(
    request_id: str,
    timestamp: datetime,
    model: str = "gpt-4o",
    mode: str = "audit",
) -> RequestMetrics:
    return RequestMetrics(
        request_id=request_id,
        timestamp=timestamp,
        model=model,
        stream=False,
        mode=mode,
        tokens_input_before=1000,
        tokens_input_after=800,
        tokens_output=200,
        block_breakdown={"system": 100},
        waste_signals={"json_bloat": 5},
        stable_prefix_hash=f"prefix-{request_id}",
        cache_alignment_score=80.0,
        cached_tokens=50,
        transforms_applied=["SmartCrusher"],
        tool_units_dropped=1,
        turns_dropped=0,
        messages_hash=f"messages-{request_id}",
        error=None,
    )


def _expected_page(
    rows: list[RequestMetrics],
    *,
    model: str | None = None,
    mode: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[str]:
    """Reference contract: newest-first ordering, then the [offset:offset+limit] page."""
    filtered = [
        row
        for row in rows
        if (start_time is None or row.timestamp >= start_time)
        and (end_time is None or row.timestamp <= end_time)
        and (model is None or row.model == model)
        and (mode is None or row.mode == mode)
    ]
    ordered = sorted(filtered, key=lambda row: row.timestamp, reverse=True)
    return [row.request_id for row in ordered[offset : offset + limit]]


def _ids(metrics: list[RequestMetrics]) -> list[str]:
    return [m.request_id for m in metrics]


def test_jsonl_save_can_append_without_reading_the_journal(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "metrics.jsonl"
    timestamp = datetime(2026, 4, 23, tzinfo=timezone.utc)
    with JSONLStorage(str(path)) as storage:
        storage.save(_metrics("existing", timestamp))

    def write_only(file, mode, **kwargs):
        if "+" in mode or "r" in mode:
            raise PermissionError("write-only journal")
        return open(file, mode, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("headroom.storage.jsonl.open", write_only, raising=False)
        with JSONLStorage(str(path)) as storage:
            storage.save(_metrics("next", timestamp + timedelta(seconds=1)))

    with JSONLStorage(str(path)) as reopened:
        assert _ids(reopened.query()) == ["next", "existing"]
    assert len(path.read_bytes().splitlines()) == 2


@pytest.mark.windows_newline
@pytest.mark.parametrize("tail", ["complete", "partial", "terminated", "legacy_crlf"])
def test_jsonl_append_after_reopening_preserves_record_boundaries(
    tail: str, tmp_path: Path
) -> None:
    path = tmp_path / "metrics.jsonl"
    timestamp = datetime(2026, 4, 23, tzinfo=timezone.utc)
    with JSONLStorage(str(path)) as storage:
        storage.save(_metrics("existing", timestamp))

    original = path.read_bytes()
    if tail == "complete":
        original = original.rstrip(b"\r\n")
    elif tail == "partial":
        original += b'{"id":"interrupted'
    elif tail == "legacy_crlf":
        original = original.rstrip(b"\r\n") + b"\r\n"
    path.write_bytes(original)

    with JSONLStorage(str(path)) as storage:
        storage.save(_metrics("next", timestamp + timedelta(seconds=1)))

    with JSONLStorage(str(path)) as reopened:
        assert _ids(reopened.query()) == ["next", "existing"]
        assert reopened.count() == 2

    raw = path.read_bytes()
    assert raw.startswith(original)
    assert raw.endswith(b"\n")
    assert not raw.endswith(b"\r\n")
    assert all(raw.splitlines())


@pytest.mark.parametrize("method", ["query", "count", "get_summary_stats"])
def test_jsonl_aware_time_bounds_are_inclusive(method: str, tmp_path: Path) -> None:
    """Aware bounds preserve their UTC instant and include the exact boundary."""
    boundary = datetime(2026, 4, 23, 23, 59, 59, 500000, tzinfo=timezone.utc)
    local_boundary = boundary.astimezone(timezone(timedelta(hours=5, minutes=30)))
    with JSONLStorage(str(tmp_path / "metrics.jsonl")) as storage:
        for request_id, delta in [("before", -1), ("boundary", 0), ("after", 1)]:
            storage.save(_metrics(request_id, boundary + timedelta(microseconds=delta)))
        scenarios = [
            ({"start_time": local_boundary}, ["after", "boundary"]),
            ({"end_time": local_boundary}, ["boundary", "before"]),
            ({"start_time": local_boundary, "end_time": local_boundary}, ["boundary"]),
        ]
        for filters, expected_ids in scenarios:
            result = getattr(storage, method)(**filters)
            if method == "query":
                assert _ids(result) == expected_ids, filters
            elif method == "count":
                assert result == len(expected_ids), filters
            else:
                assert result["total_requests"] == len(expected_ids), filters
                assert result["total_tokens_before"] == 1000 * len(expected_ids), filters
                assert result["total_tokens_after"] == 800 * len(expected_ids), filters


def _assert_timestamp_desc(metrics: list[RequestMetrics]) -> None:
    stamps = [m.timestamp for m in metrics]
    assert stamps == sorted(stamps, reverse=True)


class TestJSONLQueryPagingContract:
    """JSONLStorage.query() must page like SQLiteStorage.query() (issue #3822).

    Rows are appended in timestamp order, so paging before ordering returns the
    oldest remaining rows per page. The contract requires the filtered set to be
    ordered newest-first first and only then sliced to [offset:offset+limit].
    """

    @pytest.fixture
    def backends(self, tmp_path):
        jsonl = JSONLStorage(str(tmp_path / "metrics.jsonl"))
        sqlite = SQLiteStorage(str(tmp_path / "metrics.db"))
        base = datetime(2025, 1, 6, 12, 0, 0)
        rows = [
            _metrics(
                f"req-{i:03d}",
                base + timedelta(seconds=i),
                model="claude" if i % 2 == 0 else "gpt-4o",
                mode="audit" if i % 3 == 0 else "optimize",
            )
            for i in range(250)
        ]
        for row in rows:
            jsonl.save(row)
            sqlite.save(row)
        yield jsonl, sqlite, rows
        jsonl.close()
        sqlite.close()

    def test_multi_page_agrees_with_sqlite_and_starts_at_newest(self, backends):
        jsonl, sqlite, rows = backends

        for offset in (0, 5, 10):
            kw = {"limit": 5, "offset": offset}
            jsonl_page = jsonl.query(**kw)
            sqlite_page = sqlite.query(**kw)

            assert _ids(jsonl_page) == _ids(sqlite_page)
            assert _ids(jsonl_page) == _expected_page(rows, **kw)
            _assert_timestamp_desc(jsonl_page)

        first_page = jsonl.query(limit=5, offset=0)
        assert first_page[0].request_id == "req-249"
        assert _ids(first_page) == [
            "req-249",
            "req-248",
            "req-247",
            "req-246",
            "req-245",
        ]

    def test_pages_are_disjoint_and_tile_the_newest_first_order(self, backends):
        jsonl, sqlite, rows = backends

        paged: list[str] = []
        jsonl_pages: list[list[str]] = []
        offset = 0
        while True:
            ids = _ids(jsonl.query(limit=5, offset=offset))
            if not ids:
                break
            jsonl_pages.append(ids)
            assert ids == _ids(sqlite.query(limit=5, offset=offset))
            paged.extend(ids)
            offset += 5

        assert sum(len(page) for page in jsonl_pages) == 250
        for i, page in enumerate(jsonl_pages):
            for other in jsonl_pages[i + 1 :]:
                assert set(page).isdisjoint(other)

        assert paged == _expected_page(rows, limit=250, offset=0)

    def test_filtered_pages_agree_with_sqlite(self, backends):
        jsonl, sqlite, rows = backends

        cases = [
            {"model": "claude", "limit": 5, "offset": 0},
            {"model": "claude", "limit": 5, "offset": 5},
            {"mode": "audit", "limit": 5, "offset": 0},
            {"mode": "audit", "limit": 4, "offset": 2},
            {"model": "claude", "mode": "audit", "limit": 3, "offset": 1},
            {
                "model": "gpt-4o",
                "mode": "optimize",
                "start_time": datetime(2025, 1, 6, 12, 0, 30),
                "limit": 6,
                "offset": 3,
            },
        ]
        for kw in cases:
            jsonl_page = jsonl.query(**kw)
            sqlite_page = sqlite.query(**kw)

            assert _ids(jsonl_page) == _ids(sqlite_page), kw
            assert _ids(jsonl_page) == _expected_page(rows, **kw), kw
            _assert_timestamp_desc(jsonl_page)

    def test_filtered_pages_tile_the_filtered_set(self, backends):
        jsonl, sqlite, rows = backends

        kw = {"mode": "audit"}
        total = jsonl.count(**kw)
        assert total == sqlite.count(**kw) == len(_expected_page(rows, **kw, limit=250))

        tiled: list[str] = []
        offset = 0
        while True:
            page_kw = {**kw, "limit": 7, "offset": offset}
            ids = _ids(jsonl.query(**page_kw))
            if not ids:
                break
            assert ids == _ids(sqlite.query(**page_kw)), page_kw
            tiled.extend(ids)
            offset += 7

        assert tiled == _expected_page(rows, **kw, limit=250, offset=0)

    def test_page_one_is_newest_matching_row_not_newest_overall(self, backends):
        jsonl, sqlite, rows = backends

        # req-249 is newest overall and an audit row (249 % 3 == 0), but the
        # newest optimize row is req-248; a filtered page must start there.
        page = jsonl.query(mode="optimize", limit=5, offset=0)
        assert page[0].request_id == "req-248"
        assert _ids(page) == _ids(sqlite.query(mode="optimize", limit=5, offset=0))

    def test_count_summary_and_iter_all_are_unchanged(self, backends):
        jsonl, sqlite, rows = backends

        assert jsonl.count() == 250
        assert jsonl.count(mode="audit") == sqlite.count(mode="audit")
        assert jsonl.count(model="claude") == sqlite.count(model="claude")
        assert (
            jsonl.count(
                start_time=datetime(2025, 1, 6, 12, 0, 30),
                end_time=datetime(2025, 1, 6, 12, 1, 0),
            )
            == 31
        )

        summary = jsonl.get_summary_stats()
        assert summary["total_requests"] == 250
        assert summary["total_tokens_before"] == 250 * 1000
        assert summary["total_tokens_after"] == 250 * 800
        assert summary["audit_count"] == jsonl.count(mode="audit")
        assert summary["optimize_count"] == jsonl.count(mode="optimize")

        # iter_all() keeps file (append) order: paging fixes must not sort it.
        assert _ids(list(jsonl.iter_all())) == [row.request_id for row in rows]


class TestJSONLQuerySingleRowRegression:
    """The 3-row scenario from tests/test_storage_backends.py:162 (issue #3822)."""

    def test_offset_window_over_filtered_set_is_newest_first(self, tmp_path):
        jsonl = JSONLStorage(str(tmp_path / "metrics.jsonl"))
        sqlite = SQLiteStorage(str(tmp_path / "metrics.db"))
        now = datetime(2026, 4, 23, 12, 0, 0)
        first = _metrics("one", now - timedelta(hours=2), mode="audit")
        second = _metrics("two", now - timedelta(hours=1), model="claude", mode="optimize")
        third = _metrics("three", now, mode="audit")
        for row in (first, second, third):
            jsonl.save(row)
            sqlite.save(row)

        kw = {
            "start_time": now - timedelta(hours=1, minutes=30),
            "offset": 1,
            "limit": 1,
        }
        assert _ids(jsonl.query(**kw)) == _ids(sqlite.query(**kw)) == ["two"]

        jsonl.close()
        sqlite.close()


class TestJSONLCacheOptimizerMetrics:
    """Cache-optimizer fields must survive a durable JSONL round trip (#4261)."""

    def test_save_close_reopen_preserves_cache_optimizer_fields(self, tmp_path):
        path = str(tmp_path / "metrics.jsonl")
        metrics = RequestMetrics(
            request_id="cache-repro",
            timestamp=datetime(2025, 1, 6, 12, 0, 0),
            model="claude-3-opus",
            stream=False,
            mode="optimize",
            tokens_input_before=1000,
            tokens_input_after=800,
            cache_optimizer_used="anthropic-cache-optimizer",
            cache_optimizer_strategy="explicit_breakpoints",
            cacheable_tokens=789,
            breakpoints_inserted=2,
            estimated_cache_hit=True,
            estimated_savings_percent=42.5,
            semantic_cache_hit=True,
        )

        storage = JSONLStorage(path)
        storage.save(metrics)
        storage.close()

        reopened = JSONLStorage(path)
        restored = reopened.get("cache-repro")
        reopened.close()

        assert restored is not None
        assert restored.cache_optimizer_used == "anthropic-cache-optimizer"
        assert restored.cache_optimizer_strategy == "explicit_breakpoints"
        assert restored.cacheable_tokens == 789
        assert restored.breakpoints_inserted == 2
        assert restored.estimated_cache_hit is True
        assert restored.estimated_savings_percent == 42.5
        assert restored.semantic_cache_hit is True

    def test_legacy_jsonl_lines_get_cache_optimizer_defaults(self, tmp_path):
        path = tmp_path / "metrics.jsonl"
        path.write_text(
            '{"id":"legacy-1","timestamp":"2025-01-06T12:00:00Z","model":"gpt-4o",'
            '"stream":false,"mode":"audit","tokens_input_before":1000,'
            '"tokens_input_after":800}\n'
        )

        storage = JSONLStorage(str(path))
        restored = storage.get("legacy-1")
        storage.close()

        assert restored is not None
        assert restored.cache_optimizer_used is None
        assert restored.cache_optimizer_strategy is None
        assert restored.cacheable_tokens == 0
        assert restored.breakpoints_inserted == 0
        assert restored.estimated_cache_hit is False
        assert restored.estimated_savings_percent == 0.0
        assert restored.semantic_cache_hit is False


@pytest.mark.parametrize(
    ("legacy_timestamp", "expected"),
    [
        # format_timestamp() before #3116 wrote isoformat() + "Z" for aware datetimes.
        ("2026-01-01T00:00:00+00:00Z", datetime(2026, 1, 1, 0, 0, 0)),
        ("2026-01-01T05:00:00+05:00Z", datetime(2026, 1, 1, 0, 0, 0)),
    ],
)
def test_jsonl_legacy_offset_timestamp_rows_are_read_as_naive_utc(
    legacy_timestamp: str, expected: datetime, tmp_path: Path
) -> None:
    """A stored row with an explicit offset must not break query()/count()."""
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        '{"id":"legacy-aware","timestamp":"' + legacy_timestamp + '","model":"gpt-4o",'
        '"stream":false,"mode":"audit","tokens_input_before":1000,'
        '"tokens_input_after":800}\n'
    )
    with JSONLStorage(str(path)) as storage:
        storage.save(_metrics("new", datetime(2026, 2, 1, 0, 0, 0)))

        assert _ids(storage.query()) == ["new", "legacy-aware"]
        assert storage.count(start_time=datetime(2000, 1, 1)) == 2
        assert storage.count(end_time=datetime(2026, 1, 15)) == 1
        assert storage.get_summary_stats(start_time=datetime(2000, 1, 1))["total_requests"] == 2

        restored = storage.get("legacy-aware")
        assert restored is not None
        assert restored.timestamp == expected
        assert restored.timestamp.tzinfo is None
