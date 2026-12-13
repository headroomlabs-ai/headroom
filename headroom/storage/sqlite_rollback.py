"""Restore legacy whole-second timestamp spelling before downgrading SQLite storage."""

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path, PurePath


def _sqlite_rw_uri(path: PurePath) -> str:
    """Keep UNC hosts in the path: SQLite commonly rejects URI authorities."""
    uri = path.as_uri()
    if uri.startswith("file://") and not uri.startswith("file:///"):
        uri = "file:////" + uri[len("file://") :]
    return uri + "?mode=rw"


def rollback_timestamps(db_path: str | Path) -> int:
    """Restore legacy whole seconds and invalidate the upgrade marker atomically.

    All Headroom processes must be stopped and the database backed up first.
    The database must already exist and have been opened by the upgraded code.
    """
    uri = _sqlite_rw_uri(Path(db_path).resolve())
    conn = sqlite3.connect(uri, uri=True, isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        reader = conn.execute(
            "SELECT id, timestamp FROM requests NOT INDEXED "
            "WHERE length(timestamp) = 27 AND substr(timestamp, 20) = '.000000Z'"
        )
        changed = 0
        while batch := reader.fetchmany(512):
            updates = []
            for request_id, timestamp in batch:
                try:
                    datetime.fromisoformat(timestamp[:-1])
                except (ValueError, OverflowError):
                    continue
                updates.append((timestamp[:19] + "Z", request_id))
            conn.executemany("UPDATE requests SET timestamp = ? WHERE id = ?", updates)
            changed += len(updates)
        conn.execute(
            "DELETE FROM headroom_sqlite_migrations WHERE name = ?",
            ("utc_timestamp_microseconds_v1",),
        )
        conn.commit()
        return changed
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "db_path", help="Existing metrics SQLite database (stop Headroom and back it up first)"
    )
    args = parser.parse_args()
    changed = rollback_timestamps(args.db_path)
    print(f"Restored {changed} whole-second timestamps; migration marker cleared.")


if __name__ == "__main__":
    main()
