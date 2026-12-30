"""Legacy offset timestamps must behave as UTC instants in SQLite queries."""

import sqlite3
from datetime import datetime, timezone
from pathlib import PureWindowsPath

import pytest

from headroom.config import RequestMetrics
from headroom.reporting import generator
from headroom.storage.sqlite import SQLiteStorage


def seed_legacy_db(db_path, rows):
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE requests (
                id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, model TEXT NOT NULL,
                stream INTEGER NOT NULL, mode TEXT NOT NULL,
                tokens_input_before INTEGER NOT NULL, tokens_input_after INTEGER NOT NULL,
                tokens_output INTEGER, block_breakdown TEXT NOT NULL, waste_signals TEXT NOT NULL,
                stable_prefix_hash TEXT, cache_alignment_score REAL, cached_tokens INTEGER,
                transforms_applied TEXT NOT NULL, tool_units_dropped INTEGER DEFAULT 0,
                turns_dropped INTEGER DEFAULT 0, messages_hash TEXT, error TEXT
            )
        """)
        conn.executemany(
            """INSERT INTO requests
               (id, timestamp, model, stream, mode, tokens_input_before, tokens_input_after,
                block_breakdown, waste_signals, transforms_applied)
               VALUES (?, ?, 'gpt-4o', 0, 'audit', 100, 80, '{}', '{"json_bloat": 50}', '[]')""",
            rows,
        )


def test_upgrade_then_rollback_restores_old_reader_inclusive_bound(tmp_path):
    from headroom.storage.sqlite_rollback import rollback_timestamps

    db_path = tmp_path / "metrics.db"
    seed_legacy_db(
        db_path, [("whole", "2026-01-02T00:00:00Z"), ("fraction", "2026-01-02T00:00:00.000001Z")]
    )
    bound = "2026-01-02T00:00:00Z"  # old format_timestamp for a whole second
    with sqlite3.connect(db_path) as conn:
        assert (
            conn.execute("SELECT count(*) FROM requests WHERE timestamp >= ?", (bound,)).fetchone()[
                0
            ]
            == 1
        )
    storage = SQLiteStorage(str(db_path))
    assert storage.count(start_time=datetime(2026, 1, 2)) == 2
    storage.close()
    assert rollback_timestamps(db_path) == 1
    with sqlite3.connect(db_path) as conn:
        assert (
            conn.execute("SELECT timestamp FROM requests WHERE id = 'whole'").fetchone()[0] == bound
        )
        assert (
            conn.execute("SELECT timestamp FROM requests WHERE id = 'fraction'").fetchone()[0]
            == "2026-01-02T00:00:00.000001Z"
        )
        assert (
            conn.execute("SELECT count(*) FROM requests WHERE timestamp >= ?", (bound,)).fetchone()[
                0
            ]
            == 1
        )
        assert conn.execute("SELECT count(*) FROM headroom_sqlite_migrations").fetchone()[0] == 0
    storage = SQLiteStorage(str(db_path))
    assert storage.count(start_time=datetime(2026, 1, 2)) == 2
    storage.close()


def test_rollback_missing_db_does_not_create_it(tmp_path):
    from headroom.storage.sqlite_rollback import rollback_timestamps

    db_path = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        rollback_timestamps(db_path)
    assert not db_path.exists()


def test_rollback_uri_keeps_windows_unc_authority_in_the_path():
    from headroom.storage.sqlite_rollback import _sqlite_rw_uri

    assert _sqlite_rw_uri(PureWindowsPath(r"\\fileserver\share\metrics #?.db")) == (
        "file:////fileserver/share/metrics%20%23%3F.db?mode=rw"
    )
    assert _sqlite_rw_uri(PureWindowsPath(r"D:\metrics #?.db")) == (
        "file:///D:/metrics%20%23%3F.db?mode=rw"
    )


def test_failed_rollback_restores_timestamp_and_marker(tmp_path):
    from headroom.storage.sqlite_rollback import rollback_timestamps

    db_path = tmp_path / "metrics.db"
    seed_legacy_db(db_path, [("whole", "2026-01-02T00:00:00Z")])
    storage = SQLiteStorage(str(db_path))
    storage.close()
    with sqlite3.connect(db_path) as conn:
        conn.execute("""CREATE TRIGGER block_downgrade BEFORE UPDATE OF timestamp ON requests
                        BEGIN SELECT RAISE(ABORT, 'blocked'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="blocked"):
        rollback_timestamps(db_path)
    with sqlite3.connect(db_path) as conn:
        assert (
            conn.execute("SELECT timestamp FROM requests").fetchone()[0]
            == "2026-01-02T00:00:00.000000Z"
        )
        assert conn.execute("SELECT count(*) FROM headroom_sqlite_migrations").fetchone()[0] == 1


def test_legacy_offsets_filter_and_order_by_utc_instant(tmp_path):
    db_path = tmp_path / "metrics.db"
    seed_legacy_db(
        db_path,
        [
            ("older", "2026-01-02T05:00:00+05:00Z"),
            ("newer", "2026-01-02T00:30:00Z"),
        ],
    )
    storage = SQLiteStorage(str(db_path))
    start = datetime(2026, 1, 2, 0, 15, tzinfo=timezone.utc)
    assert [row.request_id for row in storage.query(limit=1)] == ["newer"]
    assert storage.count(start_time=start) == 1
    assert storage.get_summary_stats(start_time=start)["total_requests"] == 1
    storage.close()


def test_legacy_offset_bounds_keep_microsecond_precision(tmp_path):
    db_path = tmp_path / "metrics.db"
    seed_legacy_db(
        db_path,
        [
            ("before", "2026-01-02T05:00:00.123100+05:00Z"),
            ("after", "2026-01-02T00:00:00.123300Z"),
        ],
    )
    storage = SQLiteStorage(str(db_path))
    start = datetime(2026, 1, 2, 0, 0, 0, 123200, tzinfo=timezone.utc)
    assert [row.request_id for row in storage.query(start_time=start)] == ["after"]
    assert storage.count(start_time=start) == 1
    assert storage.get_summary_stats(start_time=start)["total_requests"] == 1
    storage.close()


def test_report_totals_and_details_share_the_same_utc_bound(tmp_path):
    db_path = tmp_path / "metrics.db"
    seed_legacy_db(
        db_path,
        [("legacy", "2026-01-02T01:00:00+05:00Z"), ("canonical", "2026-01-01T23:30:00Z")],
    )
    storage = SQLiteStorage(str(db_path))
    # Aware report bounds are a separate, unmerged fix in PR #5161.
    end = datetime(2026, 1, 2)
    assert storage.get_summary_stats(None, end)["total_requests"] == 2
    assert {row["request_id"] for row in generator._get_top_waste_requests(storage, None, end)} == {
        "legacy",
        "canonical",
    }
    storage.close()


def test_canonical_whole_second_sorts_before_fractional_second(tmp_path):
    db_path = tmp_path / "metrics.db"
    seed_legacy_db(
        db_path,
        [("whole", "2026-01-02T00:00:00Z"), ("fraction", "2026-01-02T00:00:00.000001Z")],
    )
    storage = SQLiteStorage(str(db_path))
    start = datetime(2026, 1, 2, 0, 0, 0, 1, tzinfo=timezone.utc)
    assert [row.request_id for row in storage.query(limit=1)] == ["fraction"]
    assert storage.count(start_time=start) == 1
    storage.close()


def test_new_writes_and_reopen_keep_indexed_utc_order(tmp_path):
    db_path = tmp_path / "metrics.db"
    seed_legacy_db(db_path, [("old", "2026-01-01T19:00:00-05:00Z")])
    storage = SQLiteStorage(str(db_path))
    storage.save(
        RequestMetrics(
            request_id="new",
            timestamp=datetime(2026, 1, 2, 0, 0, 0, 1),
            model="gpt-4o",
            stream=False,
            mode="audit",
            tokens_input_before=100,
            tokens_input_after=80,
        )
    )
    storage.close()
    storage = SQLiteStorage(str(db_path))
    assert [row.request_id for row in storage.query(limit=1)] == ["new"]
    assert storage.count(start_time=datetime(2026, 1, 2, 0, 0, 0, 1)) == 1
    plan = (
        storage._get_conn()
        .execute(
            "EXPLAIN QUERY PLAN SELECT id FROM requests WHERE timestamp >= ?",
            ("2026-01-02T00:00:00.000001Z",),
        )
        .fetchall()
    )
    assert any("SEARCH" in row[3] and "idx_timestamp" in row[3] for row in plan)
    storage.close()


def test_migration_rolls_back_if_an_update_fails(tmp_path):
    db_path = tmp_path / "metrics.db"
    original = "2026-01-02T05:00:00+05:00Z"
    seed_legacy_db(db_path, [("ok", original), ("blocked", original)])
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TRIGGER block_timestamp_update BEFORE UPDATE OF timestamp ON requests
            WHEN OLD.id = 'blocked' BEGIN SELECT RAISE(ABORT, 'blocked update'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="blocked update"):
        SQLiteStorage(str(db_path))
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT timestamp FROM requests ORDER BY id").fetchall() == [
            (original,),
            (original,),
        ]
        conn.execute("DROP TRIGGER block_timestamp_update")
    storage = SQLiteStorage(str(db_path))
    assert storage.count(start_time=datetime(2026, 1, 2)) == 2
    storage.close()


def test_unparseable_legacy_value_is_left_untouched(tmp_path):
    db_path = tmp_path / "metrics.db"
    invalid = "2026-99-99T99:99:99Z"
    seed_legacy_db(db_path, [("invalid", invalid), ("short", "bad timestamp")])
    storage = SQLiteStorage(str(db_path))
    values = storage._get_conn().execute("SELECT timestamp FROM requests ORDER BY id").fetchall()
    assert [row[0] for row in values] == [invalid, "bad timestamp"]
    storage.close()


def test_reopen_normalizes_rows_written_by_an_older_version(tmp_path):
    db_path = tmp_path / "metrics.db"
    seed_legacy_db(db_path, [("old", "2026-01-02T00:00:00Z")])
    storage = SQLiteStorage(str(db_path))
    storage.close()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE requests SET timestamp = ? WHERE id = ?",
            ("2026-01-02T05:00:00+05:00Z", "old"),
        )
        conn.execute(
            """INSERT INTO requests
               (id, timestamp, model, stream, mode, tokens_input_before, tokens_input_after,
                block_breakdown, waste_signals, transforms_applied)
               VALUES (?, ?, 'gpt-4o', 0, 'audit', 100, 80, '{}', '{}', '[]')""",
            ("inserted", "2026-01-02T00:00:00Z"),
        )
    storage = SQLiteStorage(str(db_path))
    assert storage.count(end_time=datetime(2026, 1, 2)) == 2
    rows = storage._get_conn().execute("SELECT timestamp FROM requests").fetchall()
    assert [row[0] for row in rows] == ["2026-01-02T00:00:00.000000Z"] * 2
    storage.close()


def save_request(storage, request_id):
    storage.save(
        RequestMetrics(
            request_id=request_id,
            timestamp=datetime(2026, 1, 1, 23, 30),
            model="gpt-4o",
            stream=False,
            mode="audit",
            tokens_input_before=1000,
            tokens_input_after=800,
            waste_signals={"json_bloat": 50},
        )
    )


def set_raw_timestamp(storage, request_id, timestamp):
    storage._get_conn().execute(
        "UPDATE requests SET timestamp = ? WHERE id = ?", (timestamp, request_id)
    )
    storage._get_conn().commit()


def test_rows_written_after_open_agree_between_summary_and_details(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "metrics.db"))
    save_request(storage, "legacy")
    set_raw_timestamp(storage, "legacy", "2026-01-02T01:00:00+05:00Z")
    save_request(storage, "canon")

    end = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)
    assert storage.get_summary_stats(None, end)["total_requests"] == 2
    assert {row["request_id"] for row in generator._get_top_waste_requests(storage, None, end)} == {
        "legacy",
        "canon",
    }
    storage.close()


def test_rows_written_after_open_keep_utc_order_before_limit(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "metrics.db"))
    save_request(storage, "older-legacy")
    set_raw_timestamp(storage, "older-legacy", "2026-01-02T05:00:00+05:00Z")
    save_request(storage, "newer")
    set_raw_timestamp(storage, "newer", "2026-01-02T00:30:00Z")

    assert [row.request_id for row in storage.query(limit=1)] == ["newer"]
    rows = storage._get_conn().execute("SELECT id, timestamp FROM requests ORDER BY id").fetchall()
    assert [tuple(row) for row in rows] == [
        ("newer", "2026-01-02T00:30:00.000000Z"),
        ("older-legacy", "2026-01-02T00:00:00.000000Z"),
    ]
    storage.close()


def test_row_written_after_open_preserves_microsecond_bounds_and_index(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "metrics.db"))
    save_request(storage, "before")
    set_raw_timestamp(storage, "before", "2026-01-02T05:00:00.123100+05:00Z")
    save_request(storage, "after")
    set_raw_timestamp(storage, "after", "2026-01-02T00:00:00.123300Z")

    start = datetime(2026, 1, 2, 0, 0, 0, 123200, tzinfo=timezone.utc)
    assert [row.request_id for row in storage.query(start_time=start)] == ["after"]
    assert storage.count(start_time=start) == 1
    assert storage.get_summary_stats(start_time=start)["total_requests"] == 1
    plan = (
        storage._get_conn()
        .execute(
            "EXPLAIN QUERY PLAN SELECT id FROM requests WHERE timestamp >= ?",
            ("2026-01-02T00:00:00.123200Z",),
        )
        .fetchall()
    )
    assert any("SEARCH" in row[3] and "idx_timestamp" in row[3] for row in plan)
    storage.close()


def test_legacy_insert_after_open_is_normalized_before_query(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "metrics.db"))
    save_request(storage, "existing")
    conn = storage._get_conn()
    conn.execute(
        """INSERT INTO requests
           (id, timestamp, model, stream, mode, tokens_input_before, tokens_input_after,
            block_breakdown, waste_signals, transforms_applied)
           VALUES (?, ?, 'gpt-4o', 0, 'audit', 100, 80, '{}', '{}', '[]')""",
        ("inserted", "2026-01-02T01:00:00+05:00Z"),
    )
    conn.commit()

    assert [row.request_id for row in storage.query(limit=1)] == ["existing"]
    assert storage.count(start_time=datetime(2026, 1, 1, 22, 0, tzinfo=timezone.utc)) == 1
    storage.close()


def test_lazy_normalization_rolls_back_if_an_update_fails(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "metrics.db"))
    save_request(storage, "ok")
    save_request(storage, "blocked")
    set_raw_timestamp(storage, "ok", "2026-01-02T05:00:00+05:00Z")
    set_raw_timestamp(storage, "blocked", "2026-01-02T05:00:00+05:00Z")
    conn = storage._get_conn()
    conn.execute("""
        CREATE TRIGGER block_lazy_timestamp_update
        BEFORE UPDATE OF timestamp ON requests
        WHEN OLD.id = 'blocked'
        BEGIN SELECT RAISE(ABORT, 'blocked lazy update'); END
    """)

    with pytest.raises(sqlite3.IntegrityError, match="blocked lazy update"):
        storage.count()
    assert [row[0] for row in conn.execute("SELECT timestamp FROM requests ORDER BY id")] == [
        "2026-01-02T05:00:00+05:00Z",
        "2026-01-02T05:00:00+05:00Z",
    ]
    conn.execute("DROP TRIGGER block_lazy_timestamp_update")
    assert storage.count() == 2
    rows = conn.execute("SELECT timestamp FROM requests ORDER BY id").fetchall()
    assert [row[0] for row in rows] == ["2026-01-02T00:00:00.000000Z"] * 2
    storage.close()
