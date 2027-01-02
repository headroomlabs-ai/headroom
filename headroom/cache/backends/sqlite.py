"""SQLite storage backend for CompressionStore.

Default backend for the CCR store. Two properties the in-memory backend
cannot provide, both load-bearing for the no-accuracy-loss guarantee:

- **Restart survival.** A proxy restart no longer destroys every
  retrievable original mid-session. With the session-scale 30-minute
  TTL, entries are expected to outlive any single process.
- **Multi-worker sharing.** The database file (WAL mode) is shared
  across worker processes, so a `headroom_retrieve` call served by a
  different worker than the one that compressed still finds the entry.
  This closes the largest of the documented multi-worker gaps.

Set ``HEADROOM_CCR_BACKEND=memory`` to opt back into the in-memory
backend, or ``HEADROOM_CCR_SQLITE_PATH`` to relocate the database file
(default ``workspace_dir()/ccr_store.db``).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...fileperms import ensure_private_file
from ...log_safety import WarnOnce, safe_id

if TYPE_CHECKING:
    from ..compression_store import CompressionEntry

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ccr_entries (
    hash TEXT PRIMARY KEY,
    entry_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    ttl INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ccr_expiry_deadline ON ccr_entries (created_at + ttl);
-- Superseded by idx_ccr_expiry_deadline: no query searches or orders by bare
-- created_at, so the old index only cost writes. Drop it from existing files.
DROP INDEX IF EXISTS idx_ccr_expiry;
"""

# Purge expired rows at most this often (seconds). Purging is hygiene,
# not correctness — CompressionStore checks TTL on every get().
_PURGE_INTERVAL = 60.0
# items() decodes every row on each eviction pass, so an unreadable row warns
# once per hash per hour (WarnOnce's window), for at most this many hashes per
# hour; further ones log at debug only. A row that stays broken warns again
# about once an hour, which keeps it visible without flooding.
_MAX_REPORTED_UNREADABLE = 1000
# After a failed reopen, retry on the next operation once this many seconds
# have passed, doubling per consecutive failure up to the cap. Bounded so a
# store whose filesystem problem has cleared comes back on its own, without
# hammering a still-broken path on every call.
_REOPEN_BACKOFF_INITIAL = 1.0
_REOPEN_BACKOFF_MAX = 60.0
#: How long an operation waits on another writer's lock (``busy_timeout``).
_BUSY_TIMEOUT_MS = 5000
#: The same wait for a reopen. It runs inline in whatever read or write found
#: the retry due, possibly on the event loop, so it gives up quickly and the
#: store stays down until the next attempt instead of stalling the caller.
_REOPEN_BUSY_TIMEOUT_MS = 250


class StoreUnavailableError(sqlite3.OperationalError):
    """The connection is down after a failed reopen and the retry is not due.

    Subclasses ``sqlite3.OperationalError`` so every existing
    ``except sqlite3.DatabaseError`` path degrades it to a miss.
    """


def is_lock_error(error: BaseException) -> bool:
    """``database is locked`` (SQLITE_BUSY/LOCKED) or ``locking protocol``
    (SQLITE_PROTOCOL): another process holds the file. Transient, unlike a
    permission or path error, so opening it again later can succeed."""
    msg = str(error).lower()
    return "locked" in msg or "locking protocol" in msg


#: Deletes kept for a store that could not run them; past this many, see
#: :meth:`PendingInvalidations.add`.
MAX_PENDING_INVALIDATIONS = 4096
#: A queued delete that still cannot run is retried after this many seconds,
#: doubling per failure up to the cap.
_FLUSH_BACKOFF_INITIAL = 1.0
_FLUSH_BACKOFF_MAX = 60.0


class PendingInvalidations:
    """Deletes (of one key, a key prefix, or everything) that a store could not
    run because it was down or its file was write-locked.

    Each is kept with a ``bound``: the last value of the rows' write-time column
    (``stamp_col``) it may remove. The bound is what tells the row the delete was
    asked about from a row written later, by this process or another: the later
    row has a newer stamp, so the delete, when it runs, does not remove it, and
    :meth:`masks` does not hide it while the delete waits. The column must be set
    only when a value is written, never by a refresh. A row with no stamp (a file
    an older release wrote) counts as older than any bound.

    Bounded: past :data:`MAX_PENDING_INVALIDATIONS`, or after a clear, it
    collapses to one delete of everything up to the bound. What the file holds
    may include a value that was deleted, and a cold cache is safe where a stale
    hit is not.
    """

    def __init__(self, table: str, key_col: str, stamp_col: str) -> None:
        self._table, self._key_col, self._stamp_col = table, key_col, stamp_col
        self._keys: dict[str, float] = {}
        self._prefixes: dict[str, float] = {}
        self._all: float | None = None
        self._retry_at = 0.0
        self._backoff = _FLUSH_BACKOFF_INITIAL

    def __len__(self) -> int:
        return len(self._keys) + len(self._prefixes) + (self._all is not None)

    def add(self, kind: str, value: str, bound: float) -> None:
        """Queue a delete: ``kind`` is ``"key"``, ``"prefix"`` or ``"all"``."""
        known = self._keys if kind == "key" else self._prefixes
        if kind == "all" or (len(self) >= MAX_PENDING_INVALIDATIONS and value not in known):
            self._keys.clear()
            self._prefixes.clear()
            self._all = bound
        else:
            known[value] = max(bound, known.get(value, bound))

    def masks(self, key: str, stamp: float | None) -> bool:
        """Whether a row is one a queued delete will remove, so readers must not see it."""
        if stamp is None:
            return self.covers(key)
        if self._all is not None and stamp <= self._all:
            return True
        if stamp <= self._keys.get(key, -1.0):
            return True
        return any(stamp <= b for p, b in self._prefixes.items() if key.startswith(p))

    def covers(self, key: str) -> bool:
        return (
            self._all is not None
            or key in self._keys
            or any(key.startswith(p) for p in self._prefixes)
        )

    def statements(self) -> list[tuple[str, tuple[object, ...]]]:
        t, k = self._table, self._key_col
        s = self._stamp_col
        older = f"({s} IS NULL OR {s} <= ?)"
        out: list[tuple[str, tuple[object, ...]]] = []
        if self._all is not None:
            out.append((f"DELETE FROM {t} WHERE {older}", (self._all,)))
        out += [
            (f"DELETE FROM {t} WHERE {k} = ? AND {older}", (v, b)) for v, b in self._keys.items()
        ]
        out += [
            (f"DELETE FROM {t} WHERE substr({k}, 1, ?) = ? AND {older}", (len(v), v, b))
            for v, b in self._prefixes.items()
        ]
        return out

    def clear(self) -> None:
        self._keys.clear()
        self._prefixes.clear()
        self._all = None
        self._retry_at = 0.0
        self._backoff = _FLUSH_BACKOFF_INITIAL

    def failed(self) -> None:
        """A run just failed: the next try waits out the backoff (once per slot)."""
        if time.monotonic() >= self._retry_at:
            self._retry_at = time.monotonic() + self._backoff
            self._backoff = min(self._backoff * 2, _FLUSH_BACKOFF_MAX)

    def flush(self, conn: sqlite3.Connection, run: Callable[[], None], timeout_ms: int) -> None:
        """Run the queue (``run`` applies it and clears it) on an open connection.

        Only when the backoff allows, and waiting at most ``timeout_ms`` for the
        lock, so a read that finds a retry due is held up briefly, once, and the
        ones after it not at all. A lock that is still held keeps the queue and
        doubles the wait; any other error is raised.
        """
        if not len(self) or time.monotonic() < self._retry_at:
            return
        previous = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        conn.execute(f"PRAGMA busy_timeout={timeout_ms}")
        try:
            run()
        except sqlite3.OperationalError as e:
            if not is_lock_error(e):
                raise
            self.failed()
            logger.warning(
                "%s: %d delete(s) still waiting for the write lock (%s); next try in %.0fs.",
                self._table,
                len(self),
                e,
                max(self._retry_at - time.monotonic(), 0.0),
            )
        finally:
            conn.execute(f"PRAGMA busy_timeout={previous}")


def default_db_path() -> Path:
    """Resolve the database path (env override, else workspace root)."""
    env = os.environ.get("HEADROOM_CCR_SQLITE_PATH", "").strip()
    if env:
        return Path(env).expanduser()
    from ...paths import workspace_dir

    return workspace_dir() / "ccr_store.db"


class SQLiteBackend:
    """Thread-safe SQLite storage backend (WAL mode).

    Entries are serialized as one JSON blob per row; ``created_at`` and
    ``ttl`` are duplicated into columns so expired rows can be purged
    with one DELETE. TTL *enforcement* on reads stays in
    CompressionStore, matching the backend protocol contract.

    Deserialization is field-filtered: unknown keys in stored JSON are
    dropped (forward-compatible with newer versions that add fields).
    Missing keys load cleanly only when the corresponding
    ``CompressionEntry`` field has a default; a blob missing a required
    field (one without a default) raises ``TypeError`` on construction.
    """

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._path = Path(db_path).expanduser() if db_path else default_db_path()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_purge = 0.0
        self._unreadable_warned = WarnOnce(
            _MAX_REPORTED_UNREADABLE, "unreadable CCR SQLite entries"
        )
        self._reopen_backoff = _REOPEN_BACKOFF_INITIAL
        self._next_reopen_at = 0.0
        self._conn: sqlite3.Connection | None = None
        # Deletes and clears the file did not take (store down, or its write lock
        # held); see PendingInvalidations.
        self._pending = PendingInvalidations("ccr_entries", "hash", "created_at")
        try:
            self._conn = self._open()
        except sqlite3.OperationalError as e:
            if not is_lock_error(e):
                raise
            # Another process holds the file (typically the previous revision
            # during a rolling deploy). Start down and let ``_connection()``
            # retry with backoff instead of giving up on disk for the life of
            # the process; writes report False meanwhile, so producers keep
            # their originals.
            logger.warning(
                "CCR SQLite store %s is locked by another process (%s); starting "
                "without it and retrying the open with backoff.",
                self._path,
                e,
            )
            self._schedule_reopen(time.monotonic())

    @staticmethod
    def _ensure_private(path: Path) -> None:
        """Make the database file 0600 *before* sqlite opens it, failing CLOSED.

        The originals stored here can contain sensitive tool output (file
        contents, command output). ``mkdir`` created the parent at the umask
        default and sqlite would create the db at the umask default too, so the
        file is created (or an existing one narrowed) through
        :func:`headroom.fileperms.ensure_private_file`, which is symlink-race
        resistant and raises :class:`PermissionError` rather than opening a
        wide file. See that function for the exact guarantee per platform.
        """
        ensure_private_file(path, what="CCR store")

    def _open(self, busy_timeout_ms: int = _BUSY_TIMEOUT_MS) -> sqlite3.Connection:
        self._ensure_private(self._path)
        conn = sqlite3.connect(self._path, check_same_thread=False)
        try:
            # Wait for competing writers instead of failing with SQLITE_BUSY —
            # multiple proxy workers share this file, and writes are frequent
            # but tiny, so contention resolves in milliseconds.
            conn.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            # Without this a DELETE only unlinks the row: the original's bytes stay
            # in the file's free pages. Per-connection, so it covers every delete.
            conn.execute("PRAGMA secure_delete=ON")
            conn.executescript(_SCHEMA)
            # Startup hygiene: expired rows are only purged opportunistically
            # on writes, so a quiet store could otherwise hold expired
            # originals (which may contain sensitive tool output) on disk
            # indefinitely. Sweep them on every open.
            conn.execute(
                "DELETE FROM ccr_entries WHERE created_at + ttl < ?",
                (time.time(),),
            )
            self._apply_pending(conn)
            conn.commit()
            conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        except BaseException:
            # Close a half-set-up handle now, not at GC: a locked store is
            # retried with backoff, and each failed open would leak one.
            conn.close()
            raise
        # Originals can contain sensitive tool output (file contents,
        # command output) — keep the database private to the user.
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self._path) + suffix)
            if p.exists():
                try:
                    p.chmod(0o600)
                except OSError:
                    pass
        return conn

    def _connection(self) -> sqlite3.Connection:
        """Return the live connection, reopening it if a retry is due.

        Caller holds ``_lock``. Raises :class:`StoreUnavailableError` while the
        store is down: reads degrade to a miss and ``set()`` returns ``False``
        to the producer.
        """
        if self._conn is not None:
            conn = self._conn
            self._pending.flush(conn, lambda: self._apply_pending(conn), _REOPEN_BUSY_TIMEOUT_MS)
            return conn
        now = time.monotonic()
        if now < self._next_reopen_at:
            raise StoreUnavailableError(f"CCR SQLite store {self._path} is unavailable")
        try:
            self._conn = self._open(_REOPEN_BUSY_TIMEOUT_MS)
        except Exception as e:  # noqa: BLE001 - any open failure keeps the store down
            delay = self._reopen_backoff
            # From when the open gave up, not when it started: it can wait out
            # busy_timeout first, which would leave a deadline already past.
            self._schedule_reopen(time.monotonic())
            logger.warning(
                "CCR SQLite store %s reopen failed (%s); next attempt in %.0fs.",
                self._path,
                e,
                delay,
            )
            raise StoreUnavailableError(f"CCR SQLite store {self._path} reopen failed: {e}") from e
        self._reopen_backoff = _REOPEN_BACKOFF_INITIAL
        self._next_reopen_at = 0.0
        logger.warning("CCR SQLite store %s reopened; storage is available again.", self._path)
        return self._conn

    def _apply_pending(self, conn: sqlite3.Connection) -> None:
        if not len(self._pending):
            return
        try:
            for sql, args in self._pending.statements():
                conn.execute(sql, args)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        self._pending.clear()

    def _forget(self, kind: str, value: str, asked: float) -> None:
        self._pending.add(kind, value, asked)
        self._pending.failed()

    def _schedule_reopen(self, now: float) -> None:
        self._next_reopen_at = now + self._reopen_backoff
        self._reopen_backoff = min(self._reopen_backoff * 2, _REOPEN_BACKOFF_MAX)

    @staticmethod
    def _is_corruption(error: Exception) -> bool:
        """Only genuine file corruption justifies recreating the database.

        ``sqlite3.OperationalError`` (a DatabaseError subclass) also covers
        transient conditions like ``database is locked`` under multi-worker
        write contention — misclassifying those as corruption would delete
        live data while sibling workers still hold handles to the unlinked
        inode (split-brain). Match the corruption messages explicitly.
        """
        msg = str(error).lower()
        return "malformed" in msg or "not a database" in msg

    def _handle_db_error(self, error: sqlite3.DatabaseError, op: str) -> None:
        """Corruption → fail closed (loud). Anything else (busy/locked/io) →
        log and treat the operation as a miss; never destroy data."""
        if self._conn is not None:
            # A write that failed leaves the implicit transaction open; the next
            # read would pin its snapshot, and stay blind to other workers' commits.
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass
        if isinstance(error, StoreUnavailableError):
            logger.warning(
                "CCR SQLite %s skipped: %s (nothing was read or persisted; "
                "will retry the connection)",
                op,
                error,
            )
            return
        if not self._is_corruption(error):
            logger.warning(
                "CCR SQLite %s failed on %s (transient, no reset): %s", op, self._path, error
            )
            return
        logger.warning(
            "CCR SQLite store at %s is corrupt (%s); going offline without "
            "touching the file. The database and its -wal/-shm sidecars are "
            "preserved for offline recovery: sibling workers may still hold "
            "live handles, so an online recreate would split-brain their "
            "reads/writes or discard committed originals from old WAL state. "
            "A later operation retries the connection after the backoff; the "
            "retry succeeds once the file has been repaired or removed offline. "
            "Until then nothing is read or persisted through this instance.",
            self._path,
            error,
        )
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:  # noqa: BLE001 - best-effort close on corrupt handle
            pass
        self._conn = None
        self._unreadable_warned = WarnOnce(
            _MAX_REPORTED_UNREADABLE, "unreadable CCR SQLite entries"
        )
        # Reopen on the next operation once the backoff allows it. Reopening a
        # still-corrupt file raises again inside ``_open()`` (schema run hits
        # the corruption), which re-enters the fail-closed state; recovery is
        # always offline, by the operator.
        self._schedule_reopen(time.monotonic())

    def _report_unreadable(self, hash_key: str, reason: object) -> None:
        first = self._unreadable_warned.first(hash_key, logger)
        logger.log(
            logging.WARNING if first else logging.DEBUG,
            "CCR SQLite entry %s in %s is unreadable (%s); treating as a miss",
            safe_id(hash_key),
            self._path,
            reason,
        )

    def _entry_from_json(self, raw: str, hash_key: str) -> CompressionEntry | None:
        from ..compression_store import CompressionEntry

        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as e:
            self._report_unreadable(hash_key, type(e).__name__)
            return None
        if not isinstance(data, dict):
            self._report_unreadable(hash_key, "not a JSON object")
            return None
        known = {f.name for f in fields(CompressionEntry)}
        try:
            return CompressionEntry(**{k: v for k, v in data.items() if k in known})
        except (TypeError, ValueError) as e:
            # A blob that parses as JSON but is missing a required field (schema
            # drift across an upgrade, a partially written row) must degrade to a
            # miss, not raise. Otherwise a single bad row crashes get() — and,
            # via items(), _clean_expired() runs it on every store's eviction, so
            # one poison row would break all reads, evictions, and stores.
            self._report_unreadable(hash_key, type(e).__name__)
            return None

    def _purge_expired(self, now: float) -> int:
        """Delete expired rows using metadata; caller holds ``_lock``."""
        conn = self._connection()
        cursor = conn.execute(
            "DELETE FROM ccr_entries WHERE created_at + ttl < ?",
            (now,),
        )
        conn.commit()
        self._last_purge = now
        return cursor.rowcount

    def purge_expired(self, now: float | None = None) -> int:
        """Delete expired rows without deserializing their payloads."""
        with self._lock:
            try:
                return self._purge_expired(time.time() if now is None else now)
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "purge")
                return 0

    def _maybe_purge(self) -> None:
        """Delete expired rows; called opportunistically under the lock."""
        now = time.time()
        if now - self._last_purge < _PURGE_INTERVAL:
            return
        self._purge_expired(now)

    def get(self, hash_key: str) -> CompressionEntry | None:
        with self._lock:
            try:
                conn = self._connection()
                row = conn.execute(
                    "SELECT entry_json, created_at FROM ccr_entries WHERE hash = ?",
                    (hash_key,),
                ).fetchone()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, f"get {safe_id(hash_key)}")
                return None
            if row is not None and self._pending.masks(hash_key, row[1]):
                return None
        if row is None:
            return None
        return self._entry_from_json(row[0], hash_key)

    def set(self, hash_key: str, entry: CompressionEntry) -> bool | None:
        """Persist ``entry``; return ``False`` if it was not.

        Unlike reads, a failed write must not look like success: the caller
        is about to hand out ``hash_key`` in place of the original, so it has
        to learn that the original is not retrievable and keep it instead.
        ``CompressionStore.store`` turns the ``False`` into ``StorageError``.
        """
        payload = json.dumps(asdict(entry), ensure_ascii=False)
        with self._lock:
            try:
                conn = self._connection()
                conn.execute(
                    "INSERT OR REPLACE INTO ccr_entries "
                    "(hash, entry_json, created_at, ttl) VALUES (?, ?, ?, ?)",
                    (hash_key, payload, entry.created_at, entry.ttl),
                )
                conn.commit()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, f"set {safe_id(hash_key)}")
                logger.warning(
                    "CCR SQLite write of %s was not persisted; the producer "
                    "must keep the original content",
                    safe_id(hash_key),
                )
                return False
            try:
                self._maybe_purge()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "purge")
                if self._is_corruption(e):
                    # The store went offline mid-write; whether the row just
                    # committed is still readable is unknown, so report the
                    # write as lost rather than hand out its hash.
                    logger.warning(
                        "CCR SQLite write of %s was lost when the store went "
                        "offline during the post-write purge",
                        safe_id(hash_key),
                    )
                    return False
        return True

    def delete(self, hash_key: str) -> bool:
        """Delete ``hash_key``. A delete the file does not take is kept and run
        later; until then the row is hidden from readers (see
        :class:`PendingInvalidations`)."""
        with self._lock:
            asked = time.time()
            try:
                conn = self._connection()
                cur = conn.execute(
                    "DELETE FROM ccr_entries WHERE hash = ?",
                    (hash_key,),
                )
                conn.commit()
                return cur.rowcount > 0
            except sqlite3.DatabaseError as e:
                self._forget("key", hash_key, asked)
                self._handle_db_error(e, f"delete {safe_id(hash_key)}")
                return False

    def delete_expired(self, hash_key: str) -> bool:
        """Delete ``hash_key`` only if its row is expired when the delete runs.

        The caller saw the entry expired some time ago; another worker may have
        stored the same original since (same hash), and that row must stay. Not
        queued when the file does not take it: the row is expired already, and
        the purge (on open, and on writes) removes it.
        """
        with self._lock:
            try:
                conn = self._connection()
                cur = conn.execute(
                    "DELETE FROM ccr_entries WHERE hash = ? AND created_at + ttl < ?",
                    (hash_key, time.time()),
                )
                conn.commit()
                return cur.rowcount > 0
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, f"delete_expired {safe_id(hash_key)}")
                return False

    def available(self) -> bool:
        """Whether reads can reach the database right now (False = unknown).

        ``get``/``exists`` degrade a read failure to a miss, so a caller that
        would delete data on a miss needs this to tell an outage from a real
        absence. A held handle is not proof: a read error that is not file
        corruption keeps it open, so this can only disagree with
        :meth:`live` returning ``None``, which is the authoritative signal.
        """
        with self._lock:
            return self._conn is not None

    def live(self, hash_key: str) -> bool | None:
        """Whether the entry is there and unexpired; ``None`` when unknown.

        ``get`` deserializes the whole original, which is megabytes for a large
        tool output; the liveness check only needs the row and its TTL, both of
        which are columns.

        A failed probe answers ``None``, never ``False``: a transient read error
        keeps the handle (``_handle_db_error`` does not close it for anything
        but corruption), so ``available()`` stays True and the caller could not
        otherwise tell "gone" from "could not ask".
        """
        with self._lock:
            try:
                conn = self._connection()
                row = conn.execute(
                    "SELECT created_at FROM ccr_entries WHERE hash = ? AND created_at + ttl >= ?",
                    (hash_key, time.time()),
                ).fetchone()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, f"live {safe_id(hash_key)}")
                return None
            return row is not None and not self._pending.masks(hash_key, row[0])

    def exists(self, hash_key: str) -> bool:
        with self._lock:
            try:
                conn = self._connection()
                row = conn.execute(
                    "SELECT created_at FROM ccr_entries WHERE hash = ?",
                    (hash_key,),
                ).fetchone()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, f"exists {safe_id(hash_key)}")
                return False
            return row is not None and not self._pending.masks(hash_key, row[0])

    def clear(self) -> None:
        with self._lock:
            asked = time.time()
            try:
                conn = self._connection()
                conn.execute("DELETE FROM ccr_entries")
                conn.commit()
            except sqlite3.DatabaseError as e:
                self._forget("all", "", asked)
                self._handle_db_error(e, "clear")

    def _count(self, conn: sqlite3.Connection) -> int:
        """Rows readers may see; caller holds ``_lock``."""
        if not len(self._pending):
            return int(conn.execute("SELECT COUNT(*) FROM ccr_entries").fetchone()[0])
        rows = conn.execute("SELECT hash, created_at FROM ccr_entries").fetchall()
        return sum(not self._pending.masks(h, c) for h, c in rows)

    def count(self) -> int:
        with self._lock:
            try:
                return self._count(self._connection())
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "count")
                return 0

    def external_revision(self) -> int | None:
        """Return a token that changes when another connection commits."""
        with self._lock:
            try:
                conn = self._connection()
                row = conn.execute("PRAGMA data_version").fetchone()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "revision")
                return None
        return int(row[0])

    def keys(self) -> list[str]:
        with self._lock:
            try:
                conn = self._connection()
                rows = conn.execute("SELECT hash, created_at FROM ccr_entries").fetchall()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "keys")
                return []
            return [h for h, c in rows if not self._pending.masks(h, c)]

    def items(self) -> list[tuple[str, CompressionEntry]]:
        with self._lock:
            try:
                conn = self._connection()
                rows = conn.execute(
                    "SELECT hash, entry_json, created_at FROM ccr_entries"
                ).fetchall()
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "items")
                return []
            rows = [r for r in rows if not self._pending.masks(r[0], r[2])]
        out: list[tuple[str, CompressionEntry]] = []
        for hash_key, raw, _ in rows:
            entry = self._entry_from_json(raw, hash_key)
            if entry is not None:
                out.append((hash_key, entry))
        return out

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            try:
                conn = self._connection()
                entry_count = self._count(conn)
            except sqlite3.DatabaseError as e:
                self._handle_db_error(e, "stats")
                entry_count = 0
        try:
            bytes_used = self._path.stat().st_size
        except OSError:
            bytes_used = 0
        return {
            "backend_type": "sqlite",
            "entry_count": entry_count,
            "bytes_used": bytes_used,
            "db_path": str(self._path),
        }
