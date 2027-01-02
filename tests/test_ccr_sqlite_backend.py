"""Tests for the SQLite CCR backend and session-scale TTL defaults.

The SQLite backend is the default for `get_compression_store()` because the
30-minute TTL assumes entries survive proxy restarts and are visible across
worker processes — neither holds for the in-memory dict.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time

import pytest

from headroom.cache.backends.sqlite import SQLiteBackend
from headroom.cache.compression_store import CompressionEntry, CompressionStore
from headroom.exceptions import StorageError


def make_entry(hash_key: str = "h1", content: str = "x" * 600, ttl: int = 1800) -> CompressionEntry:
    return CompressionEntry(
        hash=hash_key,
        original_content=content,
        compressed_content="c",
        original_tokens=100,
        compressed_tokens=10,
        original_item_count=50,
        compressed_item_count=5,
        tool_name="Read",
        tool_call_id="t1",
        query_context=None,
        created_at=time.time(),
        ttl=ttl,
    )


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "ccr_test.db"


class TestSQLiteBackend:
    def test_crud_roundtrip(self, db_path):
        b = SQLiteBackend(db_path)
        entry = make_entry()
        b.set("h1", entry)

        got = b.get("h1")
        assert got is not None
        assert got.original_content == entry.original_content
        assert got.tool_name == "Read"
        assert got.ttl == 1800

        assert b.exists("h1")
        assert b.count() == 1
        assert b.keys() == ["h1"]
        assert b.delete("h1")
        assert not b.exists("h1")
        assert not b.delete("h1")

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits only")
    def test_db_file_is_private_under_permissive_umask(self, db_path):
        """The CCR db (sensitive tool output) must be 0o600 under any umask.

        ``_ensure_private`` creates the db with an explicit ``0o600`` mode
        (``O_CREAT | O_EXCL``) before ``sqlite3.connect`` opens it, so it is
        private from birth. Forcing ``umask(0o022)`` — which would make sqlite
        create it 0o644 — confirms the mode is umask-independent.
        """
        old_umask = os.umask(0o022)
        try:
            SQLiteBackend(db_path)  # fresh open, private from birth
        finally:
            os.umask(old_umask)

        assert db_path.exists()
        assert (db_path.stat().st_mode & 0o777) == 0o600

    @pytest.mark.skipif(os.name == "nt", reason="POSIX chmod semantics")
    def test_open_fails_closed_when_db_cannot_be_made_private(self, db_path, monkeypatch):
        """If an existing db cannot be narrowed, opening must abort (fail closed).

        A store of raw tool output must not be opened world-readable, so
        ``_ensure_private`` raises rather than silently proceeding to
        ``sqlite3.connect`` on a db it could not make private.
        """
        import headroom.cache.backends.sqlite as sqlite_mod

        db_path.write_text("")  # pre-existing regular db file

        def boom(fd, mode):
            raise PermissionError("cannot fchmod")

        # The existing-file path narrows through the descriptor (fchmod), so a
        # narrowing failure there must still abort the open.
        monkeypatch.setattr(sqlite_mod.os, "fchmod", boom)
        with pytest.raises(PermissionError):
            SQLiteBackend(db_path)

    @pytest.mark.skipif(os.name == "nt", reason="POSIX symlink semantics")
    def test_open_fails_closed_on_symlinked_db_path(self, tmp_path):
        """A symlinked db path must be refused without following it.

        If the db path is a symlink an attacker planted, ``_ensure_private``
        must fail closed (O_NOFOLLOW) rather than chmod-ing and handing the
        attacker-chosen target to ``sqlite3.connect``. The target must be left
        untouched: neither narrowed nor opened/rewritten.
        """
        target = tmp_path / "attacker_target"
        # Create the target with a deliberately wider mode via umask (not an
        # explicit permissive chmod) so a chmod-follow regression would show up
        # as a mode change, without the test itself performing a world-readable
        # chmod that the security scanner flags as overly permissive.
        old_umask = os.umask(0o022)
        try:
            target.write_text("SECRET-ORIGINAL")  # lands 0o644 under this umask
        finally:
            os.umask(old_umask)
        before_mode = target.stat().st_mode & 0o777
        assert before_mode != 0o600  # precondition: a narrow would be visible

        link = tmp_path / "ccr_store.db"
        link.symlink_to(target)

        with pytest.raises(PermissionError):
            SQLiteBackend(link)

        # Target was neither narrowed (mode unchanged) nor opened/rewritten by
        # sqlite (contents intact, no WAL/journal siblings created).
        assert (target.stat().st_mode & 0o777) == before_mode
        assert target.read_text() == "SECRET-ORIGINAL"
        assert link.is_symlink()

    def test_survives_reopen(self, db_path):
        """The restart-survival property the default flip exists for."""
        SQLiteBackend(db_path).set("h1", make_entry())

        reopened = SQLiteBackend(db_path)
        got = reopened.get("h1")
        assert got is not None
        assert got.original_content == "x" * 600

    def test_two_connections_share_data(self, db_path):
        """Multi-worker property: a second live connection sees writes."""
        writer = SQLiteBackend(db_path)
        reader = SQLiteBackend(db_path)
        writer.set("h1", make_entry())
        assert reader.get("h1") is not None

    def test_items_and_stats(self, db_path):
        b = SQLiteBackend(db_path)
        b.set("h1", make_entry("h1"))
        b.set("h2", make_entry("h2"))

        items = dict(b.items())
        assert set(items) == {"h1", "h2"}
        stats = b.get_stats()
        assert stats["backend_type"] == "sqlite"
        assert stats["entry_count"] == 2
        assert stats["bytes_used"] > 0

    def test_opening_a_db_with_the_old_index_drops_it_and_keeps_the_rows(self, db_path):
        # Databases written before idx_ccr_expiry_deadline still carry the
        # superseded idx_ccr_expiry; opening them must migrate, not fail.
        seeded = SQLiteBackend(db_path)
        seeded.set("h1", make_entry("h1"))
        seeded._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_ccr_expiry ON ccr_entries (created_at)"
        )
        seeded._conn.commit()
        seeded._conn.close()

        b = SQLiteBackend(db_path)
        indexes = {
            row[0]
            for row in b._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_%'"
            )
        }
        assert indexes == {"idx_ccr_expiry_deadline"}
        entry = b.get("h1")
        assert entry is not None
        assert entry.original_content == make_entry("h1").original_content

    def test_purge_expired_deletes_by_deadline_and_keeps_the_boundary_row(self, db_path):
        b = SQLiteBackend(db_path)
        now = time.time()
        expired = make_entry("expired", ttl=10)
        expired.created_at = now - 11
        boundary = make_entry("boundary", ttl=10)
        boundary.created_at = now - 10
        live = make_entry("live", ttl=60)
        live.created_at = now - 11

        # Keep backend.set() from performing its opportunistic purge first.
        b._last_purge = now
        for entry in (expired, boundary, live):
            b.set(entry.hash, entry)

        assert b.purge_expired(now) == 1
        assert set(b.keys()) == {"boundary", "live"}

    def test_new_insert_purges_expired_sqlite_entry_without_decoding_live_payloads(
        self, db_path, monkeypatch
    ):
        backend = SQLiteBackend(db_path)
        store = CompressionStore(max_entries=4, backend=backend, enable_feedback=False)
        expired_hash = store.store("expired original", "expired compact", ttl=10)
        live_hash = store.store("live original", "live compact", ttl=60)
        other_live_hash = store.store("other live original", "other live compact", ttl=60)

        expired = backend.get(expired_hash)
        assert expired is not None
        expired.created_at = time.time() - 11
        backend.set(expired_hash, expired)
        # The setup stores above intentionally exercised the periodic purge and
        # advanced its 60-second throttle. Make the insertion under test eligible
        # to purge the row we only just backdated.
        backend._last_purge = 0.0

        monkeypatch.setattr(
            backend,
            "_entry_from_json",
            lambda *_args: pytest.fail("new insertion decoded existing CCR payloads"),
        )

        new_hash = store.store("new original", "new compact", ttl=60)

        assert not backend.exists(expired_hash)
        assert backend.exists(live_hash)
        assert backend.exists(other_live_hash)
        assert backend.exists(new_hash)

    def test_clear(self, db_path):
        b = SQLiteBackend(db_path)
        b.set("h1", make_entry())
        b.clear()
        assert b.count() == 0

    def test_unknown_json_fields_tolerated(self, db_path):
        """Forward-compat: entries written by a newer headroom version
        (extra fields) must still load."""
        b = SQLiteBackend(db_path)
        b.set("h1", make_entry())
        with b._lock:
            row = b._conn.execute("SELECT entry_json FROM ccr_entries WHERE hash='h1'").fetchone()
            doctored = row[0][:-1] + ', "field_from_the_future": 7}'
            b._conn.execute("UPDATE ccr_entries SET entry_json=? WHERE hash='h1'", (doctored,))
            b._conn.commit()

        got = b.get("h1")
        assert got is not None
        assert got.original_content == "x" * 600

    def test_missing_required_field_degrades_to_miss(self, db_path):
        """A row that parses as JSON but is missing a required CompressionEntry
        field (schema drift across an upgrade, a partially written row) must
        degrade to a miss, not raise. Otherwise it crashes get() and — via
        items(), which _clean_expired runs on every store's eviction — breaks
        all reads, evictions, and stores for one poison row."""
        b = SQLiteBackend(db_path)
        b.set("good", make_entry("good"))
        # Insert a valid-JSON blob missing required fields, plus a non-dict blob.
        with b._lock:
            for hash_key, blob in (
                ("poison", '{"hash": "poison", "original_content": "x"}'),
                ("nulljson", "null"),
            ):
                b._conn.execute(
                    "INSERT OR REPLACE INTO ccr_entries "
                    "(hash, entry_json, created_at, ttl) VALUES (?, ?, ?, ?)",
                    (hash_key, blob, time.time(), 1800),
                )
            b._conn.commit()

        assert b.get("poison") is None  # no TypeError
        assert b.get("nulljson") is None
        # items() skips the bad rows instead of raising; the good row survives.
        items = dict(b.items())
        assert set(items) == {"good"}
        # A store cycle (which evicts via items()) still works with poison present.
        store = CompressionStore(backend=b, max_entries=1000)
        store.store(original="fresh original", compressed="c", original_item_count=1)
        assert b.get("good") is not None

    def test_unreadable_row_is_logged_once_and_healthy_rows_are_not(self, db_path):
        """An unreadable row must say so in the log (once per hash), so an
        operator can tell corruption from a genuine retrieval miss."""
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collect(level=logging.DEBUG)
        logger = logging.getLogger("headroom.cache.backends.sqlite")
        logger.addHandler(handler)
        try:
            b = SQLiteBackend(db_path)
            b.set("good", make_entry("good"))
            assert b.get("good") is not None
            assert [r for r in records if "unreadable" in r.getMessage()] == []

            with b._lock:
                b._conn.execute(
                    "INSERT OR REPLACE INTO ccr_entries "
                    "(hash, entry_json, created_at, ttl) VALUES (?, ?, ?, ?)",
                    ("broken", "{not json", time.time(), 1800),
                )
                b._conn.commit()

            assert b.get("broken") is None
            b.items()
            b.items()
            unreadable = [r for r in records if "unreadable" in r.getMessage()]
            assert len(unreadable) == 1
            assert unreadable[0].levelno == logging.WARNING
            assert "broken" in unreadable[0].getMessage()
            assert "good" not in unreadable[0].getMessage()
        finally:
            logger.removeHandler(handler)

    def test_repeated_scans_over_the_cap_stay_bounded(self, db_path, monkeypatch):
        """More bad rows than the cap, scanned twice: at most cap row warnings plus
        one overflow warning in total, and the rows stay in place and still miss."""
        import headroom.cache.backends.sqlite as sqlite_mod

        monkeypatch.setattr(sqlite_mod, "_MAX_REPORTED_UNREADABLE", 2)
        records: list[logging.LogRecord] = []

        class _Collect(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collect(level=logging.DEBUG)
        logger = logging.getLogger("headroom.cache.backends.sqlite")
        logger.addHandler(handler)
        keys = [f"bad{i}" for i in range(5)]
        try:
            b = SQLiteBackend(db_path)
            with b._lock:
                for key in keys:
                    b._conn.execute(
                        "INSERT OR REPLACE INTO ccr_entries "
                        "(hash, entry_json, created_at, ttl) VALUES (?, ?, ?, ?)",
                        (key, "{not json", time.time(), 1800),
                    )
                b._conn.commit()
            assert b.items() == []
            assert b.items() == []
            assert b.get("bad4") is None
            assert b.count() == len(keys)
        finally:
            logger.removeHandler(handler)

        warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING]
        row_warnings = [m for m in warnings if "is unreadable" in m]
        assert len(row_warnings) == 2
        assert all("JSONDecodeError" in m for m in row_warnings)
        assert len([m for m in warnings if "More than 2 warnings about" in m]) == 1
        assert len(warnings) == 3

    def test_store_ttl_enforcement_via_compression_store(self, db_path):
        """TTL checks stay in CompressionStore; expired entries miss."""
        store = CompressionStore(backend=SQLiteBackend(db_path))
        expired = make_entry(ttl=1)
        expired.created_at = time.time() - 10
        store._backend.set("h1", expired)

        assert store.retrieve("h1") is None

    def test_retrieval_count_persists(self, db_path):
        """record_access mutations are re-persisted (store re-sets the
        entry after mutating), so feedback counts survive reopen."""
        store = CompressionStore(backend=SQLiteBackend(db_path))
        store._backend.set("h1", make_entry())
        store.retrieve("h1", query="foo")

        reopened = SQLiteBackend(db_path)
        got = reopened.get("h1")
        assert got is not None
        assert got.retrieval_count == 1


def _close(backend: SQLiteBackend) -> None:
    """Close a backend's connection, if any (tests only; there is no public close)."""
    conn = backend._conn
    backend._conn = None
    if conn is not None:
        conn.close()


class TestMultiWorkerSafety:
    def test_busy_error_does_not_delete_database(self, db_path):
        """SQLITE_BUSY (OperationalError, a DatabaseError subclass) under
        multi-worker write contention must be treated as transient — NOT
        as corruption that deletes every stored original."""
        b = SQLiteBackend(db_path)
        b.set("h1", make_entry())

        class BusyOnceConn:
            """Delegating wrapper; first SELECT raises 'database is locked'."""

            def __init__(self, real):
                self._real = real
                self.raised = False

            def execute(self, *args, **kwargs):
                if not self.raised and args and "SELECT" in args[0]:
                    self.raised = True
                    raise sqlite3.OperationalError("database is locked")
                return self._real.execute(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._real, name)

        real = b._conn
        b._conn = BusyOnceConn(real)  # type: ignore[assignment]
        assert b.get("h1") is None  # transient miss, not a crash

        b._conn = real
        # The data and the database file both survived.
        assert db_path.exists()
        assert b.get("h1") is not None

    def test_corruption_fails_closed_and_siblings_keep_the_data(self, db_path):
        """Corruption recovery must not destroy anything online: a sibling
        worker may still hold live handles, so deleting the main file or its
        -wal/-shm sidecars would split-brain the sibling or discard committed
        originals. Fail closed instead — this instance goes offline, the file
        survives for offline repair, and siblings are unaffected."""
        b = SQLiteBackend(db_path)
        assert b.set("h1", make_entry()) is True
        sibling = SQLiteBackend(db_path)
        assert sibling.set("h2", make_entry("h2")) is True

        import headroom.cache.backends.sqlite as sqlite_mod

        # Same monotonic clock monkey as the recover tests below use; the
        # reconnect retry follows the shared bounded backoff.
        clock = [1000.0]
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(sqlite_mod.time, "monotonic", lambda: clock[0])
        try:
            b._handle_db_error(sqlite3.DatabaseError("database disk image is malformed"), "get")
            # Nothing was deleted: main file and every sidecar survive.
            assert db_path.exists()
            for suffix in ("-wal", "-shm"):
                sidecar = db_path.parent / f"{db_path.name}{suffix}"
                assert sidecar.exists()
            # This instance is down: reads miss, writes are refused loudly.
            assert b.get("h1") is None
            assert b.set("h3", make_entry("h3")) is False
            # The sibling, still connected to the preserved file, keeps serving
            # the originals that were stored before the recovery boundary.
            assert sibling.get("h1") is not None
            assert sibling.get("h2") is not None

            # Offline repair happens with every worker stopped: close the
            # sibling's handle first (Windows refuses to unlink an open file),
            # then the operator removes the corrupt file and its sidecars.
            _close(sibling)
            for suffix in ("", "-wal", "-shm"):
                p = db_path if not suffix else db_path.parent / f"{db_path.name}{suffix}"
                p.unlink(missing_ok=True)
            # Once the retry is due, this instance reconnects to a fresh database.
            clock[0] += sqlite_mod._REOPEN_BACKOFF_MAX
            assert b.set("h4", make_entry("h4")) is True
            assert b.get("h4") is not None
        finally:
            monkeypatch.undo()
            _close(sibling)
            _close(b)

    def test_corruption_recovery_never_unlinks_the_store(self, db_path, monkeypatch):
        """The recovery path must not delete the main file or any sidecar:
        sibling workers may still hold live handles, and the survivors are
        needed for offline repair."""
        b = SQLiteBackend(db_path)
        # A live sibling keeps the real WAL-mode -wal/-shm sidecars in place;
        # they are checked as-is rather than overwritten, because the -shm file
        # is memory-mapped while a connection is open (Windows rejects writes).
        sibling = SQLiteBackend(db_path)
        try:
            assert b.set("h1", make_entry()) is True
            sidecars = [db_path.parent / f"{db_path.name}{suffix}" for suffix in ("-wal", "-shm")]
            for sidecar in sidecars:
                assert sidecar.exists()

            real_unlink = type(db_path).unlink

            def refuse(self, *args, **kwargs):
                if self.parent == db_path.parent and self.name.startswith(db_path.name):
                    raise AssertionError(
                        "corruption recovery must not unlink the store or its sidecars"
                    )
                return real_unlink(self, *args, **kwargs)

            monkeypatch.setattr(type(db_path), "unlink", refuse)
            b._handle_db_error(sqlite3.DatabaseError("file is not a database"), "get")
            monkeypatch.undo()

            assert db_path.exists()
            for sidecar in sidecars:
                assert sidecar.exists()
            assert sibling.get("h1") is not None
        finally:
            _close(sibling)
            _close(b)

    def test_failed_reopen_after_recovery_recovers_later(self, db_path, monkeypatch, caplog):
        """A reopen that fails while the store is offline must not leave the
        store dead for the process lifetime: once the retry is due and the
        open succeeds, writes persist and reads hit again."""
        import headroom.cache.backends.sqlite as sqlite_mod

        b = SQLiteBackend(db_path)
        b.set("h1", make_entry())
        real_open = b._open
        clock = [1000.0]
        monkeypatch.setattr(sqlite_mod.time, "monotonic", lambda: clock[0])

        def broken_open(*_args):
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr(b, "_open", broken_open)
        with caplog.at_level(logging.WARNING):
            b._handle_db_error(sqlite3.DatabaseError("database disk image is malformed"), "get")
            # Down and the retry is not due yet: a miss, and the refused
            # write reports False rather than succeeding silently.
            assert b.get("h1") is None
            assert b.set("h2", make_entry("h2")) is False
            assert "nothing was read or persisted" in caplog.text

            # The retry is due but the open still fails: still a miss, and
            # the next retry is pushed further out.
            clock[0] += sqlite_mod._REOPEN_BACKOFF_MAX
            assert b.get("h1") is None

        # The filesystem problem clears and the backoff elapses.
        monkeypatch.setattr(b, "_open", real_open)
        clock[0] += sqlite_mod._REOPEN_BACKOFF_MAX
        assert b.set("h3", make_entry("h3")) is True
        got = b.get("h3")
        assert got is not None
        assert got.hash == "h3"

    def test_reopen_retry_backs_off_while_open_keeps_failing(self, db_path, monkeypatch):
        import headroom.cache.backends.sqlite as sqlite_mod

        b = SQLiteBackend(db_path)
        clock = [1000.0]
        monkeypatch.setattr(sqlite_mod.time, "monotonic", lambda: clock[0])
        attempts = []

        def broken_open(*_args):
            attempts.append(clock[0])
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr(b, "_open", broken_open)
        b._handle_db_error(sqlite3.DatabaseError("file is not a database"), "get")
        assert len(attempts) == 0  # recovery only schedules; no open yet
        clock[0] += sqlite_mod._REOPEN_BACKOFF_INITIAL
        assert b.get("h1") is None
        assert len(attempts) == 1
        for _ in range(5):
            assert b.get("h1") is None  # not due: no extra open attempts
        assert len(attempts) == 1
        clock[0] += sqlite_mod._REOPEN_BACKOFF_INITIAL
        assert b.get("h1") is None  # the wait doubled: not due yet
        assert len(attempts) == 1
        clock[0] += sqlite_mod._REOPEN_BACKOFF_INITIAL
        assert b.get("h1") is None
        assert len(attempts) == 2
        # The wait doubled again, so one more initial interval is not enough.
        clock[0] += sqlite_mod._REOPEN_BACKOFF_INITIAL
        assert b.get("h1") is None
        assert len(attempts) == 2

    def test_reopen_failure_recovery_ends_the_offline_state(self, db_path, monkeypatch):
        import headroom.cache.backends.sqlite as sqlite_mod

        b = SQLiteBackend(db_path)
        b.set("h1", make_entry())
        real_open = b._open
        clock = [1000.0]
        monkeypatch.setattr(sqlite_mod.time, "monotonic", lambda: clock[0])

        def broken_open(*_args):
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr(b, "_open", broken_open)
        b._handle_db_error(sqlite3.DatabaseError("database disk image is malformed"), "get")
        assert b.get("h1") is None

        monkeypatch.setattr(b, "_open", real_open)
        clock[0] += sqlite_mod._REOPEN_BACKOFF_MAX
        assert b.set("h2", make_entry("h2")) is True
        assert b.exists("h2")

    def test_transient_write_failure_returns_false_and_keeps_the_database(self, db_path):
        """A write lost to a transient error (busy/locked) is still lost:
        set() must report it, and must not reset the database."""
        b = SQLiteBackend(db_path)
        assert b.set("h1", make_entry()) is True

        class LockedInsertConn:
            def __init__(self, real):
                self._real = real

            def execute(self, *args, **kwargs):
                if args and "INSERT" in args[0]:
                    raise sqlite3.OperationalError("database is locked")
                return self._real.execute(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._real, name)

        real = b._conn
        b._conn = LockedInsertConn(real)  # type: ignore[assignment]
        assert b.set("h2", make_entry("h2")) is False
        b._conn = real
        assert db_path.exists()
        assert b.get("h1") is not None
        assert b.get("h2") is None

    def test_busy_timeout_configured(self, db_path):
        b = SQLiteBackend(db_path)
        timeout = b._conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert timeout >= 5000

    def test_expired_rows_purged_on_open(self, db_path):
        b = SQLiteBackend(db_path)
        expired = make_entry(ttl=1)
        expired.created_at = time.time() - 10
        b.set("old", expired)
        b.set("fresh", make_entry("fresh"))

        reopened = SQLiteBackend(db_path)
        assert not reopened.exists("old")  # swept at open
        assert reopened.exists("fresh")

    @staticmethod
    def _bytes_on_disk(db_path, canary: bytes) -> int:
        """Count canary occurrences in the db and its WAL after a full checkpoint."""
        return sum(
            p.read_bytes().count(canary)
            for p in (db_path, db_path.with_name(db_path.name + "-wal"))
            if p.exists()
        )

    def test_open_sweep_overwrites_expired_originals(self, db_path):
        canary = "EXPIRED-ORIGINAL-CANARY"
        b = SQLiteBackend(db_path)
        b.set("old", make_entry(content=canary * 20, ttl=1))
        _close(b)
        # Age the row in place: set() itself purges expired rows, so an entry
        # saved already-expired would never reach the open-time sweep.
        raw = sqlite3.connect(db_path)
        raw.execute("UPDATE ccr_entries SET created_at = created_at - 100")
        raw.commit()
        assert raw.execute("SELECT count(*) FROM ccr_entries").fetchone()[0] == 1
        raw.close()

        reopened = SQLiteBackend(db_path)  # the open-time sweep deletes the row
        assert not reopened.exists("old")
        reopened._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        _close(reopened)

        assert self._bytes_on_disk(db_path, canary.encode()) == 0

    def test_delete_overwrites_removed_original(self, db_path):
        canary = "DELETED-ORIGINAL-CANARY"
        b = SQLiteBackend(db_path)
        b.set("gone", make_entry("gone", content=canary * 20))
        assert b.delete("gone")
        b._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        _close(b)

        assert self._bytes_on_disk(db_path, canary.encode()) == 0

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
    def test_database_file_is_private(self, db_path):
        SQLiteBackend(db_path)
        mode = db_path.stat().st_mode & 0o777
        assert mode == 0o600


class TestDefaults:
    def test_session_scale_ttl_lockstep(self):
        """CCRConfig, CompressionEntry, and CompressionStore must agree."""
        from headroom.config import CCRConfig

        assert CCRConfig().store_ttl_seconds == 1800
        assert CompressionEntry.__dataclass_fields__["ttl"].default == 1800
        assert CompressionStore()._default_ttl == 1800

    def test_default_backend_is_sqlite(self, monkeypatch, tmp_path):
        from headroom.cache.compression_store import _create_default_ccr_backend

        monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
        monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", str(tmp_path / "d.db"))
        backend = _create_default_ccr_backend()
        assert backend is not None
        assert backend.get_stats()["backend_type"] == "sqlite"

    def test_workspace_dir(self, monkeypatch, tmp_path):
        from headroom.cache.compression_store import _create_default_ccr_backend

        workspace = tmp_path / "workspace"
        fake_home = tmp_path / "fake_home"

        monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
        monkeypatch.delenv("HEADROOM_CCR_SQLITE_PATH", raising=False)
        monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(workspace))
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))

        backend = _create_default_ccr_backend()
        assert backend is not None
        assert str(backend._path) == str(workspace / "ccr_store.db")

    def test_sqlite_path_env_wins(self, monkeypatch, tmp_path):
        from headroom.cache.compression_store import _create_default_ccr_backend

        workspace = tmp_path / "workspace"
        sqlite_path = tmp_path / "sqlite_override.db"

        monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
        monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(workspace))
        monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", str(sqlite_path))
        backend = _create_default_ccr_backend()

        assert backend is not None
        assert str(backend._path) == str(sqlite_path)

    def test_home_fallback(self, monkeypatch, tmp_path):
        from headroom.cache.compression_store import _create_default_ccr_backend

        fake_home = tmp_path / "fake_home"

        monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
        monkeypatch.delenv("HEADROOM_CCR_SQLITE_PATH", raising=False)
        monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))

        backend = _create_default_ccr_backend()
        assert backend is not None
        assert str(backend._path) == str(fake_home / ".headroom" / "ccr_store.db")

    def test_explicit_db_path(self, tmp_path):
        explicit = tmp_path / "explicit.db"
        backend = SQLiteBackend(explicit)
        assert backend._path == explicit

    def test_memory_opt_out(self, monkeypatch):
        from headroom.cache.compression_store import _create_default_ccr_backend

        monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
        assert _create_default_ccr_backend() is None

    def test_miss_message_is_actionable(self):
        from headroom.cache.compression_store import CCR_MISS_MESSAGE

        assert "re-read" in CCR_MISS_MESSAGE
        assert "re-run" in CCR_MISS_MESSAGE


COMMENTED_TOML = (
    "".join(f"# note {i}: keep this setting in sync with the deploy runbook\n" for i in range(30))
    + '[package]\nname = "demo"\nversion = "0.1.0"\n\n[dependencies]\nserde = "1.0"\n'
)


class TestProducerDuringOutage:
    """The producer-facing contract while the backend is down after a failed
    corruption-recovery reopen: writes fail loudly so producers keep the
    original, reads stay fail-open, and both work again after recovery."""

    @pytest.fixture
    def outage(self, db_path, monkeypatch):
        import headroom.cache.backends.sqlite as sqlite_mod

        backend = SQLiteBackend(db_path)
        real_open = backend._open
        clock = [1000.0]
        monkeypatch.setattr(sqlite_mod.time, "monotonic", lambda: clock[0])

        def broken_open(*_args):
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr(backend, "_open", broken_open)
        backend._handle_db_error(sqlite3.DatabaseError("database disk image is malformed"), "get")

        def recover():
            monkeypatch.setattr(backend, "_open", real_open)
            clock[0] += sqlite_mod._REOPEN_BACKOFF_MAX

        return backend, recover

    def test_compression_store_raises_and_recovers(self, outage):
        backend, recover = outage
        store = CompressionStore(backend=backend, enable_feedback=False)

        with pytest.raises(StorageError):
            store.store("original " * 100, "compressed")
        # Reads stay fail-open: a miss, not an exception.
        assert store.retrieve("0" * 24) is None

        recover()
        hash_key = store.store("original " * 100, "compressed")
        entry = store.retrieve(hash_key)
        assert entry is not None
        assert entry.original_content == "original " * 100

    def test_retrieve_survives_failed_access_count_write(self, db_path):
        backend = SQLiteBackend(db_path)
        store = CompressionStore(backend=backend, enable_feedback=False)
        hash_key = store.store("original " * 100, "compressed")

        def failing_set(k, entry):
            return False

        backend.set = failing_set  # type: ignore[method-assign]
        entry = store.retrieve(hash_key)
        assert entry is not None
        assert entry.original_content == "original " * 100

    def test_config_compressor_keeps_original_during_outage(self, outage, monkeypatch):
        from headroom.parser import CCR_RETRIEVAL_MARKER_RE
        from headroom.transforms.config_compressor import (
            ConfigCompressor,
            ConfigCompressorConfig,
        )

        backend, recover = outage
        store = CompressionStore(backend=backend, enable_feedback=False)
        monkeypatch.setattr("headroom.cache.compression_store.get_compression_store", lambda: store)
        comp = ConfigCompressor(ConfigCompressorConfig(enable_ccr=True))

        result = comp.compress(COMMENTED_TOML)
        # No hash was issued for an original that was never stored, so all
        # 30 comments stay in the output.
        assert result.ccr_hash is None
        assert result.lines_elided == 0
        assert not CCR_RETRIEVAL_MARKER_RE.search(result.compressed)
        for i in range(30):
            assert f"# note {i}:" in result.compressed

        recover()
        result = comp.compress(COMMENTED_TOML)
        assert result.ccr_hash is not None
        assert "# note 0:" not in result.compressed
        entry = store.retrieve(result.ccr_hash)
        assert entry is not None
        assert entry.original_content == COMMENTED_TOML


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestLockedAtStartup:
    """Another process (the previous revision in a rolling deploy) holds the
    file when the backend is built: it starts down and retries the open with
    backoff, instead of the factory falling back to memory for good."""

    @pytest.fixture
    def locked(self, monkeypatch):
        import headroom.cache.backends.sqlite as sqlite_mod

        clock = [1000.0]
        monkeypatch.setattr(sqlite_mod.time, "monotonic", lambda: clock[0])
        real_open = SQLiteBackend._open
        state = {"failures_left": 0, "calls": 0, "open_seconds": 0}

        def flaky_open(self, *args):
            state["calls"] += 1
            if state["failures_left"]:
                state["failures_left"] -= 1
                clock[0] += state["open_seconds"]  # waited on busy_timeout
                raise sqlite3.OperationalError("database is locked")
            return real_open(self, *args)

        monkeypatch.setattr(SQLiteBackend, "_open", flaky_open)
        return clock, state

    def test_open_succeeds_after_lock_is_released(self, db_path, locked):
        clock, state = locked
        state["failures_left"] = 3
        backend = SQLiteBackend(db_path)
        # Down: writes refused (the producer keeps the original), reads miss.
        assert backend.set("h1", make_entry()) is False
        assert backend.get("h1") is None
        # Retries happen only when due (1s, 2s, ...): no busy loop.
        calls = state["calls"]
        for _ in range(50):
            backend.get("h1")
        assert state["calls"] == calls
        for _ in range(3):
            clock[0] += 60
            backend.get("h1")
        assert backend.set("h1", make_entry()) is True
        assert backend.get("h1") is not None
        assert state["calls"] == 4

    def test_backoff_is_bounded_while_lock_is_held(self, db_path, locked):
        import headroom.cache.backends.sqlite as sqlite_mod

        clock, state = locked
        state["failures_left"] = 10**6
        backend = SQLiteBackend(db_path)
        start = state["calls"]
        # Ten minutes of traffic, one op per second: attempts follow the
        # doubling backoff capped at _REOPEN_BACKOFF_MAX, not one per op.
        for _ in range(600):
            clock[0] += 1
            assert backend.set("h1", make_entry()) is False
        attempts = state["calls"] - start
        assert 600 / sqlite_mod._REOPEN_BACKOFF_MAX <= attempts <= 20

    def test_backoff_runs_from_the_end_of_a_slow_open(self, db_path, locked):
        clock, state = locked
        state["failures_left"] = 10**6
        backend = SQLiteBackend(db_path)  # first retry due in 1s
        state["open_seconds"] = 5  # each retry waits out busy_timeout
        clock[0] += 1
        backend.get("h1")  # fails 5s later; the next one is due 2s after that
        calls = state["calls"]
        clock[0] += 1
        backend.get("h1")
        assert state["calls"] == calls
        clock[0] += 1
        backend.get("h1")
        assert state["calls"] == calls + 1

    def test_retry_gives_up_fast_on_a_held_write_lock(self, db_path):
        # A real lock: the retry runs inline in a read or write, so it must not
        # wait out the full busy_timeout (5s) the way ordinary operations do.
        backend = SQLiteBackend(db_path)
        backend._conn.close()
        backend._conn = None  # down, with a retry due now
        holder = sqlite3.connect(db_path, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        try:
            start = time.monotonic()
            assert backend.get("h1") is None
            assert backend.set("h1", make_entry()) is False
            assert time.monotonic() - start < 2
        finally:
            holder.execute("ROLLBACK")
            holder.close()
        backend._next_reopen_at = 0.0
        assert backend.set("h1", make_entry()) is True
        # The short wait covers the reopen only; operations wait as before.
        assert backend._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000

    def test_non_lock_error_still_raises(self, db_path, monkeypatch):
        def broken_open(self):
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr(SQLiteBackend, "_open", broken_open)
        with pytest.raises(sqlite3.OperationalError):
            SQLiteBackend(db_path)

    def test_factory_keeps_sqlite_backend_when_locked(self, db_path, locked, monkeypatch):
        from headroom.cache.compression_store import _create_default_ccr_backend

        _, state = locked
        state["failures_left"] = 1
        monkeypatch.delenv("HEADROOM_CCR_BACKEND", raising=False)
        monkeypatch.delenv("HEADROOM_COMPRESS_SESSION_STORE", raising=False)
        monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", str(db_path))
        assert isinstance(_create_default_ccr_backend(), SQLiteBackend)

    def test_failed_open_closes_its_connection(self, db_path, monkeypatch):
        import headroom.cache.backends.sqlite as sqlite_mod

        class LockedConnection(sqlite3.Connection):
            closed = False

            def execute(self, sql, *args):
                if sql.startswith("PRAGMA journal_mode"):
                    raise sqlite3.OperationalError("database is locked")
                return super().execute(sql, *args)

            def close(self):
                self.closed = True
                super().close()

        opened = []
        real_connect = sqlite3.connect

        def connect(*args, **kwargs):
            conn = real_connect(*args, factory=LockedConnection, **kwargs)
            opened.append(conn)
            return conn

        monkeypatch.setattr(sqlite_mod.sqlite3, "connect", connect)
        SQLiteBackend(db_path)
        assert len(opened) == 1
        assert opened[0].closed


class TestInvalidationsWhileLocked:
    """A delete or clear the locked file never saw must still apply when it
    comes back, so a cleared original is not retrievable again."""

    @pytest.fixture(autouse=True)
    def fast_lock(self, monkeypatch):
        monkeypatch.setattr(SQLiteBackend._open, "__defaults__", (20,))

    @staticmethod
    def _locked(db_path):
        seed = SQLiteBackend(db_path)
        for key in ("a", "b", "control"):
            assert seed.set(key, make_entry(key)) is True
        seed._conn.close()
        holder = sqlite3.connect(db_path, isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        backend = SQLiteBackend(db_path)
        assert backend._conn is None
        return holder, backend

    @staticmethod
    def _release(holder, backend):
        holder.execute("ROLLBACK")
        holder.close()
        backend._next_reopen_at = 0.0

    def test_delete_during_backoff_applies_after_recovery(self, db_path):
        holder, backend = self._locked(db_path)
        try:
            backend.delete("a")
        finally:
            self._release(holder, backend)
        assert backend.get("a") is None
        assert backend.get("control") is not None

    def test_clear_during_backoff_applies_after_recovery(self, db_path):
        holder, backend = self._locked(db_path)
        try:
            backend.clear()
        finally:
            self._release(holder, backend)
        assert backend.count() == 0
        assert backend.get("control") is None

    def test_store_clear_during_backoff_is_not_undone_by_recovery(self, db_path):
        holder, backend = self._locked(db_path)
        store = CompressionStore(backend=backend)
        try:
            store.clear()
        finally:
            self._release(holder, backend)
        assert store.retrieve("control") is None

    def test_invalidations_are_bounded_and_the_overflow_starts_cold(self, db_path):
        import headroom.cache.backends.sqlite as sqlite_mod

        holder, backend = self._locked(db_path)
        try:
            for i in range(sqlite_mod.MAX_PENDING_INVALIDATIONS * 3):
                backend.delete(f"gone-{i}")
            assert len(backend._pending) <= sqlite_mod.MAX_PENDING_INVALIDATIONS
        finally:
            self._release(holder, backend)
        assert backend.get("control") is None

    def test_a_queued_delete_does_not_remove_a_row_stored_after_it(self, db_path):
        holder, backend = self._locked(db_path)
        try:
            backend.delete("a")
            backend.clear()
        finally:
            self._release(holder, backend)
        time.sleep(0.02)
        other = SQLiteBackend(db_path)  # another worker, before backend reopens
        other.set("a", make_entry("a"))  # replaces the row the delete was asked for
        other.set("late", make_entry("late"))
        assert backend.get("a") is not None
        assert backend.get("late") is not None
        assert backend.get("control") is None  # what existed for the clear is gone
        assert backend.get("b") is None

    def test_without_a_lock_nothing_is_queued(self, db_path):
        backend = SQLiteBackend(db_path)
        backend.set("a", make_entry("a"))
        backend.delete("a")
        backend.clear()
        assert not backend._pending


class TestDeletesThatTimeOutOnAnOpenFile:
    """Two WAL connections: worker B holds ``BEGIN IMMEDIATE``, so worker A's
    writes time out after 20 ms while its reads still work."""

    @pytest.fixture(autouse=True)
    def short_waits(self, monkeypatch):
        import headroom.cache.backends.sqlite as sqlite_mod

        monkeypatch.setattr(sqlite_mod, "_REOPEN_BUSY_TIMEOUT_MS", 20)

    @staticmethod
    def _workers(db_path, *seeded, expired=()):
        a, b = SQLiteBackend(db_path), SQLiteBackend(db_path)
        for key in seeded:
            assert b.set(key, make_entry(key)) is True
        for key in expired:
            old = make_entry(key, ttl=1)
            old.created_at -= 100
            assert b.set(key, old) is True
        return a, b

    @staticmethod
    def _lock(b):
        b._conn.execute("BEGIN IMMEDIATE")

    @staticmethod
    def _release(a, b):
        b._conn.rollback()
        a._pending._retry_at = 0.0  # the backoff slot has come

    @staticmethod
    def _busy(backend, ms):
        backend._conn.execute(f"PRAGMA busy_timeout={ms}")

    def test_an_expiry_cleanup_that_times_out_does_not_remove_a_replacement(self, db_path):
        a, b = self._workers(db_path, "y", expired=("x",))
        store_a = CompressionStore(backend=a)
        self._busy(a, 20)
        self._lock(b)
        try:
            assert store_a.get_entry_status("x", clean_expired=True)["status"] == "expired"
            assert a.live("y") is True  # two probes of an unrelated live entry
            assert a.live("y") is True
        finally:
            self._release(a, b)
        assert b.set("x", make_entry("x")) is True  # worker B replaces x
        assert b.live("x") is True
        assert a.live("y") is True  # worker A reads y: nothing runs that removes x
        assert a.live("x") is True
        assert store_a.retrieve("x") is not None

    def test_a_full_store_that_cannot_remove_an_expired_row_refuses_and_keeps_live_originals(
        self, db_path
    ):
        a, b = self._workers(db_path)
        older = make_entry("old", ttl=1800)
        older.created_at -= 200  # the oldest row, still live
        assert b.set("old", older) is True
        assert b.set("x", _expired_entry("x")) is True  # newer, expired
        store_a = CompressionStore(backend=a, max_entries=2, enable_feedback=False)
        self._busy(a, 20)
        self._lock(b)
        try:
            with pytest.raises(StorageError):  # the producer keeps the original
                store_a.store("n" * 600, "c", explicit_hash="ab12")
            assert len(a._pending) == 0  # no delete of the live row was queued
        finally:
            self._release(a, b)
        assert a.live("old") is True
        assert store_a.retrieve("old") is not None
        assert a.exists("ab12") is False  # refused, nothing half-written
        # The lock is gone: the expired row is removed and the entry admitted.
        assert store_a.store("n" * 600, "c", explicit_hash="ab12") == "ab12"
        assert a.live("ab12") is True
        assert a.live("old") is True
        assert a.exists("x") is False

    def test_an_expiry_cleanup_deletes_only_a_row_that_is_still_expired(self, db_path):
        a, b = self._workers(db_path, expired=("x",))
        b.set("x", make_entry("x"))  # replaced after a saw it expired
        assert a.delete_expired("x") is False
        assert a.live("x") is True
        b.set("old", _expired_entry("old"))
        assert a.delete_expired("old") is True
        assert a.exists("old") is False

    def test_reads_do_not_wait_on_the_lock_for_a_pending_delete(self, db_path):
        a, b = self._workers(db_path, "a", "control")
        self._busy(a, 20)
        self._lock(b)
        try:
            assert a.delete("a") is False  # times out: kept for later
            assert len(a._pending) == 1
            self._busy(a, 5000)  # as in production: a read that waited would wait 5 s
            flushes = []
            real = a._apply_pending
            a._apply_pending = lambda conn: (flushes.append(1), real(conn))[1]
            a._pending._retry_at = 0.0  # its backoff slot has come: one short attempt
            start = time.monotonic()
            for _ in range(30):
                assert a.get("control") is not None
                assert a.live("control") is True
                assert a.exists("control") is True
                assert a.count() == 1
                assert time.monotonic() - start < 1.5
            assert len(flushes) == 1  # the attempt waited 20 ms, not the 5 s busy timeout
            assert a._conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        finally:
            self._release(a, b)

    def test_a_failed_flush_backs_off(self, db_path):
        a, b = self._workers(db_path, "a", "control")
        self._busy(a, 20)
        self._lock(b)
        try:
            a.delete("a")
            tries = []
            real = a._apply_pending
            a._apply_pending = lambda conn: (tries.append(1), real(conn))[1]
            a._pending._retry_at = 0.0  # the slot has come
            for _ in range(5):
                a.get("control")
            assert len(tries) == 1
            assert a._pending._retry_at > time.monotonic()
            first = a._pending._backoff
            a._pending._retry_at = 0.0
            a.get("control")
            assert a._pending._backoff == min(first * 2, 60.0)
        finally:
            self._release(a, b)
        assert a.get("a") is None and a.count() == 1  # flushed once the lock is gone
        assert not a._pending

    def test_every_read_path_masks_the_key_and_serves_the_others(self, db_path):
        a, b = self._workers(db_path, "a", "control")
        store_a = CompressionStore(backend=a)
        self._busy(a, 20)
        self._lock(b)
        try:
            a.delete("a")
            assert a.get("a") is None
            assert a.exists("a") is False
            assert a.live("a") is False
            assert a.keys() == ["control"]
            assert [k for k, _ in a.items()] == ["control"]
            assert a.count() == 1
            assert a.get_stats()["entry_count"] == 1
            assert store_a.export_entries(["a", "control"])[0]["hash"] == "control"
            assert a.get("control") is not None
        finally:
            self._release(a, b)

    def test_a_later_put_of_a_masked_key_is_visible_and_not_removed_by_the_old_delete(
        self, db_path
    ):
        a, b = self._workers(db_path, "a", "control")
        self._busy(a, 20)
        self._lock(b)
        try:
            a.delete("a")
        finally:
            self._release(a, b)
        time.sleep(0.02)
        b.set("a", make_entry("a", content="new" * 200))  # another process, after the delete
        assert a.get("a").original_content.startswith("new")  # the mask tells them apart
        assert a.exists("a") and a.live("a") and "a" in a.keys() and a.count() == 2
        assert a.get("control") is not None  # this read runs the queued delete
        assert not a._pending
        assert a.get("a").original_content.startswith("new")  # and it kept the new row
        a.set("a", make_entry("a", content="own" * 200))  # a put from this worker too
        assert a.get("a").original_content.startswith("own")

    def test_a_clear_that_times_out_removes_only_what_existed_when_it_was_asked(self, db_path):
        a, b = self._workers(db_path, "a", "control")
        self._busy(a, 20)
        self._lock(b)
        try:
            a.clear()
            assert a.get("control") is None and a.count() == 0
        finally:
            self._release(a, b)
        time.sleep(0.02)
        b.set("late", make_entry("late"))
        assert a.get("late") is not None
        assert a.get("control") is None
        assert a.count() == 1 and not a._pending
        assert b.count() == 1

    def test_a_delete_that_fails_on_an_open_file_still_applies_once_the_lock_is_gone(self, db_path):
        a, b = self._workers(db_path, "a", "control")
        self._busy(a, 20)
        self._lock(b)
        try:
            a.delete("a")
        finally:
            self._release(a, b)
        assert a.get("a") is None
        assert a.get("control") is not None
        assert b.get("a") is None  # gone from the file, not only hidden from a


def _expired_entry(key):
    entry = make_entry(key, ttl=1)
    entry.created_at -= 100
    return entry


class TestPendingInvalidations:
    @staticmethod
    def _pending():
        from headroom.cache.backends.sqlite import PendingInvalidations

        return PendingInvalidations("t", "k", "stamp")

    def test_a_queued_delete_hides_rows_up_to_its_bound_only(self):
        p = self._pending()
        p.add("key", "a", 10.0)
        p.add("prefix", "ns:", 20.0)
        assert p.masks("a", 10.0) and not p.masks("a", 10.5)
        assert p.masks("ns:x", 20.0) and not p.masks("ns:x", 21.0)
        assert not p.masks("other", 1.0)
        assert p.covers("a") and p.covers("ns:y") and not p.covers("other")

    def test_a_clear_covers_the_other_deletes_and_the_queue_is_bounded(self):
        import headroom.cache.backends.sqlite as sqlite_mod

        p = self._pending()
        p.add("key", "a", 10.0)
        p.add("all", "", 20.0)
        assert len(p) == 1 and p.masks("zzz", 20.0) and not p.masks("zzz", 21.0)
        q = self._pending()
        for i in range(sqlite_mod.MAX_PENDING_INVALIDATIONS + 5):
            q.add("key", f"k{i}", float(i))
        assert len(q) < 10 and q.masks("unrelated", 1.0)  # collapsed to clear-all: cold, safe

    def test_a_repeat_keeps_the_latest_bound_and_the_sql_carries_it(self):
        p = self._pending()
        p.add("key", "a", 5.0)
        p.add("key", "a", 9.0)
        assert p.statements() == [
            ("DELETE FROM t WHERE k = ? AND (stamp IS NULL OR stamp <= ?)", ("a", 9.0))
        ]
