# Rolling back a migrated SQLite metrics database

The UTC timestamp migration rewrites stored `requests.timestamp` values. An
older Headroom release compares timestamp text using a different spelling for
whole seconds, so reverting code alone can exclude an exact start boundary.

1. Stop every Headroom process and other writer using the metrics database.
2. Back up the database with SQLite's backup command, using a new backup path
   that does not already exist. For example, with the SQLite CLI installed:
   `sqlite3 /path/metrics.db ".backup '/path/metrics-before-rollback.db'"`.
   Check that the backup completed before proceeding. A SQLite backup includes
   committed WAL contents; do not copy only the main file while writers run.
3. While the newer Headroom version is still installed, run
   `python -m headroom.storage.sqlite_rollback /path/metrics.db`. This restores
   the older spelling for whole seconds and clears the migration marker in one
   transaction. It requires an existing, migrated database; if it fails, the
   transaction is rolled back. Keep the backup until rollback is verified.
4. Install the older version and restart it. On a later upgrade the cleared
   marker causes the newer version to normalize the timestamps again.

This preserves the old reader's inclusive whole-second boundary behavior. It
does not restore original offset spellings or fix the older reader's preexisting
ordering limitations for fractional seconds. Do not run both versions against
the same database concurrently during the rollback.
