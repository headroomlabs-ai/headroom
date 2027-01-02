"""SQLite tier behind the content router's in-memory compression cache.

The router keeps recent results in a byte-budgeted LRU; this file holds the rest,
so an entry the budget evicted comes back from disk instead of being compressed
again (which costs a Kompress pass and can give different bytes, rewriting a
cached prompt prefix). It also survives a restart and is shared by worker
processes (WAL), like the CCR store; WAL needs a local filesystem.

Each router reads and writes under its own namespace (a digest of its config and
the headroom version), so routers configured differently, or a restart with
other settings, never serve each other's output. Results carrying a CCR marker
are not written here: their originals live in the CCR store, on its own clock.

The file holds compressed tool output, so it follows the CCR store's rules:
owner-only, ``workspace_dir()/compression_cache.db`` (``HEADROOM_COMPRESSION_CACHE_PATH``
to move it), expired rows deleted on open, never opened in stateless mode, and
``HEADROOM_COMPRESSION_CACHE_DISK=0`` keeps the cache in memory only. A database
error is a miss, never a failed request.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

from ..fileperms import connect_private_sqlite
from .backends.sqlite import PendingInvalidations, is_lock_error

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    k TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    ratio REAL NOT NULL,
    strategy TEXT NOT NULL,
    expires REAL NOT NULL,
    written REAL
);
CREATE INDEX IF NOT EXISTS idx_results_expires ON results (expires);
"""
#: When a value was written (never when it was refreshed or read). A queued delete
#: removes only rows written up to the time it was asked. ``NULL``: a row an
#: older release wrote, older than any delete.
_ADD_WRITTEN = "ALTER TABLE results ADD COLUMN written REAL"
#: Expired rows are deleted every this many writes, and on open.
_PURGE_EVERY = 1000
#: While another process holds the file at startup, retry the open after this
#: many seconds, doubling per failure up to the cap.
_OPEN_RETRY_INITIAL = 1.0
_OPEN_RETRY_MAX = 60.0
#: How long an operation waits on another writer's lock (``busy_timeout``).
_BUSY_TIMEOUT_MS = 5000
#: The same wait for a retried open. It runs inline in the cache lookup that
#: found the retry due, so it gives up quickly and the lookup misses instead.
_RETRY_BUSY_TIMEOUT_MS = 250


class ResultStore:
    """Compressed results by key; an entry expires ``ttl_seconds`` after it was
    last read or written. Thread-safe; several processes may share the file."""

    def __init__(self, path: Path, ttl_seconds: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._writes = 0
        self._warned = False
        self._retry_in = _OPEN_RETRY_INITIAL
        self._retry_at = 0.0
        self._db: sqlite3.Connection | None = None
        # Deletes (and puts, which leave the old row stale) the file did not take
        # (not open, or its write lock held); see PendingInvalidations.
        self._pending = PendingInvalidations("results", "k", "written")
        try:
            self._db = self._open()
        except sqlite3.OperationalError as exc:
            if not is_lock_error(exc):
                raise
            # Another process holds the file (typically the previous revision
            # during a rolling deploy): run memory-only for now and retry the
            # open with backoff instead of giving up on disk for good.
            self._schedule_retry(time.monotonic(), exc)

    def _open(self, busy_timeout_ms: int = _BUSY_TIMEOUT_MS) -> sqlite3.Connection:
        db = connect_private_sqlite(
            self._path, what="compression cache", check_same_thread=False, isolation_level=None
        )
        try:
            db.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.executescript(_SCHEMA)
            self._add_written_column(db)
            # Sessions that ended while the proxy was down go now.
            db.execute("DELETE FROM results WHERE expires <= ?", (time.time(),))
            self._apply_pending(db)
            db.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        except BaseException:
            db.close()
            raise
        return db

    @staticmethod
    def _add_written_column(db: sqlite3.Connection) -> None:
        """Add ``written`` to a file an older release created. A lock error
        propagates (the normal retry); another process may add it first."""
        if any(row[1] == "written" for row in db.execute("PRAGMA table_info(results)")):
            return
        try:
            db.execute(_ADD_WRITTEN)
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc).lower():
                raise

    def _apply_pending(self, db: sqlite3.Connection) -> None:
        if not len(self._pending):
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            for sql, args in self._pending.statements():
                db.execute(sql, args)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        self._pending.clear()

    def _forget(self, kind: str, value: str, asked: float) -> None:
        self._pending.add(kind, value, asked)
        self._pending.failed()

    def _schedule_retry(self, now: float, exc: Exception) -> None:
        self._retry_at = now + self._retry_in
        logger.warning(
            "compression cache: cannot open %s yet (%s); keeping results in memory "
            "and retrying in %.0fs.",
            self._path,
            exc,
            self._retry_in,
        )
        self._retry_in = min(self._retry_in * 2, _OPEN_RETRY_MAX)

    def _connection(self) -> sqlite3.Connection | None:
        """The open database, opening it if a retry is due; ``None`` (a miss)
        while it is not open. Caller holds ``_lock``."""
        if self._db is None:
            now = time.monotonic()
            if now < self._retry_at:
                return None
            try:
                self._db = self._open(_RETRY_BUSY_TIMEOUT_MS)
            except (OSError, sqlite3.Error) as exc:
                # From when the open gave up: it can wait out busy_timeout first.
                self._schedule_retry(time.monotonic(), exc)
                return None
            logger.warning("compression cache: opened %s; results go to disk again.", self._path)
        db = self._db
        self._pending.flush(db, lambda: self._apply_pending(db), _RETRY_BUSY_TIMEOUT_MS)
        return db

    def get(self, key: str) -> tuple[str, float, str] | None:
        now = time.time()
        try:
            with self._lock:
                db = self._connection()
                if db is None:
                    return None
                row = db.execute(
                    "SELECT text, ratio, strategy, expires, written FROM results "
                    "WHERE k = ? AND expires > ?",
                    (key, now),
                ).fetchone()
                if row is not None and self._pending.masks(key, row[4]):
                    return None
                # Keep what a live session still reads; refresh at most every half ttl.
                if row is not None and row[3] - now < self._ttl / 2:
                    db.execute("UPDATE results SET expires = ? WHERE k = ?", (now + self._ttl, key))
        except sqlite3.Error as exc:
            self._failed("read", exc)
            return None
        return None if row is None else (row[0], row[1], row[2])

    def put(self, key: str, text: str, ratio: float, strategy: str) -> None:
        with self._lock:
            now = time.time()
            try:
                db = self._connection()
                if db is not None:
                    db.execute(
                        "INSERT OR REPLACE INTO results "
                        "(k, text, ratio, strategy, expires, written) VALUES (?, ?, ?, ?, ?, ?)",
                        (key, text, ratio, strategy, now + self._ttl, now),
                    )
                    self._writes += 1
                    if self._writes % _PURGE_EVERY == 0:
                        db.execute("DELETE FROM results WHERE expires <= ?", (now,))
                    return
            except sqlite3.Error as exc:
                self._failed("write", exc)
            # Not written: a row already under this key is now stale.
            self._forget("key", key, now)

    def touch(self, key: str) -> None:
        """Keep ``key`` for another ttl (it is in use from memory)."""
        with self._lock:
            self._run("UPDATE results SET expires = ? WHERE k = ?", (time.time() + self._ttl, key))

    def delete(self, key: str) -> None:
        self._invalidate("key", key, "DELETE FROM results WHERE k = ?", (key,))

    def clear_prefix(self, prefix: str) -> None:
        """Delete every row whose key starts with ``prefix`` (a router's namespace)."""
        self._invalidate(
            "prefix", prefix, "DELETE FROM results WHERE substr(k, 1, ?) = ?", (len(prefix), prefix)
        )

    def _invalidate(self, kind: str, value: str, sql: str, args: tuple[object, ...]) -> None:
        with self._lock:
            asked = time.time()
            if not self._run(sql, args):
                self._forget(kind, value, asked)  # replayed when the file takes it

    def _run(self, sql: str, args: tuple[object, ...]) -> bool:
        """Run ``sql``; whether the file took it. Caller holds ``_lock``."""
        try:
            db = self._connection()
            if db is not None:
                db.execute(sql, args)
                return True
        except sqlite3.Error as exc:
            self._failed("write", exc)
        return False

    def _failed(self, what: str, exc: sqlite3.Error) -> None:
        if not self._warned:
            self._warned = True
            logger.warning(
                "compression cache: %s of %s failed (%s); treating it as a miss. "
                "Check the disk, or set HEADROOM_COMPRESSION_CACHE_DISK=0.",
                what,
                self._path,
                exc,
            )


def open_result_store(ttl_seconds: float) -> ResultStore | None:
    """The disk tier, or ``None`` (memory only) in stateless mode, with
    ``HEADROOM_COMPRESSION_CACHE_DISK=0``, or when the file cannot be opened."""
    from ..paths import persistence_allowed, workspace_dir

    if os.environ.get("HEADROOM_COMPRESSION_CACHE_DISK", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    if not persistence_allowed("compression result cache (compression_cache.db)"):
        return None
    configured = os.environ.get("HEADROOM_COMPRESSION_CACHE_PATH", "").strip()
    path = Path(configured).expanduser() if configured else workspace_dir() / "compression_cache.db"
    try:
        return ResultStore(path, ttl_seconds)
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "compression cache: cannot open %s (%s); keeping results in memory only. "
            "Set HEADROOM_COMPRESSION_CACHE_PATH to a writable file or "
            "HEADROOM_COMPRESSION_CACHE_DISK=0.",
            path,
            exc,
        )
        return None
