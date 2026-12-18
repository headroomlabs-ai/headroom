"""Closing the public CCR store releases its SQLite backend."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

import headroom.cache.backends.sqlite as sqlite_backend
import headroom.cache.compression_store as stores
from headroom.cache.backends.sqlite import SQLiteBackend
from headroom.cache.compression_store import CompressionStore
from headroom.ccr.marker_resolution import resolve_markers_in_response
from headroom.exceptions import StorageError


def test_store_close_releases_connection_and_database_file(tmp_path: Path) -> None:
    path = tmp_path / "ccr.db"
    backend = SQLiteBackend(path)
    store = CompressionStore(backend=backend, enable_feedback=False)
    store.store("Original result", "Short result")
    connection = backend._conn
    try:
        store.close()
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")
        path.rename(tmp_path / "renamed.db")
    finally:
        connection.close()


def test_close_is_idempotent_and_does_not_reopen_on_later_use(tmp_path: Path) -> None:
    path = tmp_path / "ccr.db"
    backend = SQLiteBackend(path)
    store = CompressionStore(backend=backend, enable_feedback=False)
    key = store.store("Original result", "Short result")
    try:
        store.close()
        store.close()
        assert store.retrieve(key) is None
        with pytest.raises(StorageError):
            store.store("Another result", "Another short result")
        assert backend._conn is None
    finally:
        if backend._conn is not None:
            backend._conn.close()


def test_closing_one_store_preserves_sibling_and_persisted_entries(tmp_path: Path) -> None:
    path = tmp_path / "ccr.db"
    backend = SQLiteBackend(path)
    sibling_backend = SQLiteBackend(path)
    store = CompressionStore(backend=backend, enable_feedback=False)
    sibling = CompressionStore(backend=sibling_backend, enable_feedback=False)
    key = store.store("Original result", "Short result")
    try:
        store.close()
        assert sibling.retrieve(key).original_content == "Original result"
        sibling.close()
        replacement_backend = SQLiteBackend(path)
        try:
            replacement = CompressionStore(backend=replacement_backend, enable_feedback=False)
            assert replacement.retrieve(key).original_content == "Original result"
        finally:
            replacement_backend._conn.close()
    finally:
        for item in (backend, sibling_backend):
            if item._conn is not None:
                item._conn.close()


def test_global_lookup_replaces_closed_store_and_keeps_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(stores, "_compression_store", None)
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    path = tmp_path / "explicit.db"
    backend = SQLiteBackend(path)
    original = stores.get_compression_store(backend=backend)
    key = original.store("Persisted result", "Short result")
    connection = backend._conn
    try:
        original.close()
        replacement = stores.get_compression_store()
        assert replacement is not original
        assert replacement.retrieve(key).original_content == "Persisted result"
        new_key = replacement.store("Another result", "Another short result")
        assert replacement.retrieve(new_key).original_content == "Another result"
        original.close()
        assert stores.get_compression_store() is replacement
        assert replacement.retrieve(key).original_content == "Persisted result"
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")
        assert backend._conn is None
    finally:
        stores.get_compression_store().close()
        if backend._conn is not None:
            backend._conn.close()


@pytest.fixture
def isolated_global_store(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(stores, "_compression_store", None)
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    yield
    stores.reset_compression_store()


def test_global_reopen_retries_unavailable_database_for_inline_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_global_store: None
) -> None:
    path = tmp_path / "ccr.db"
    original = stores.get_compression_store(backend=SQLiteBackend(path))
    key = original.store("Original result", "Short result")
    marker = f"<<ccr:{key},string,15B>>"
    response = {"content": [marker]}
    original.close()

    now = 1000.0
    monkeypatch.setattr(sqlite_backend.time, "monotonic", lambda: now)
    delay = sqlite_backend._REOPEN_BACKOFF_INITIAL
    saved = path.rename(tmp_path / "saved.db")
    path.mkdir()
    try:
        resolved = resolve_markers_in_response(response)
        assert resolved["content"][0].startswith(f"{marker} [unresolved:")
        replacement = stores.get_compression_store()
        assert replacement.retrieve(key) is None
        assert replacement.all_live([key]) is None
        with pytest.raises(StorageError):
            replacement.store("During outage", "Short result")

        now += delay
        assert replacement.retrieve(key) is None  # Second open still fails.
    finally:
        path.rmdir()
        saved.rename(path)

    now += delay
    assert replacement.retrieve(key) is None  # The second delay doubled.
    now += delay
    assert resolve_markers_in_response(response) == {"content": ["Original result"]}
    assert stores.get_compression_store() is replacement
    assert original.retrieve(key) is None


@pytest.mark.parametrize("reset_while_down", [False, True])
def test_reset_during_reopen_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_global_store: None,
    reset_while_down: bool,
) -> None:
    path = tmp_path / "ccr.db"
    original = stores.get_compression_store(backend=SQLiteBackend(path))
    key = original.store("Original result", "Short result")
    original.close()
    monkeypatch.setattr(sqlite_backend.time, "monotonic", lambda: 1000.0)
    saved = path.rename(tmp_path / "saved.db")
    path.mkdir()
    try:
        replacement = stores.get_compression_store()
        assert replacement.retrieve(key) is None
        if reset_while_down:
            with pytest.raises(sqlite3.OperationalError):
                stores.reset_compression_store()
            assert stores.get_compression_store() is replacement
    finally:
        path.rmdir()
        saved.rename(path)

    stores.reset_compression_store()
    with closing(SQLiteBackend(path)) as fresh:
        assert fresh.get(key) is None


@pytest.mark.parametrize("path", [":memory:", "./:memory:", Path(":memory:")])
def test_sqlite_memory_databases_are_isolated_without_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str | Path
) -> None:
    monkeypatch.chdir(tmp_path)
    with closing(SQLiteBackend(path)) as first, closing(SQLiteBackend(path)) as second:
        original = CompressionStore(backend=first, enable_feedback=False)
        key = original.store("Original in memory", "Short result")
        assert original.retrieve(key).original_content == "Original in memory"
        assert second.get(key) is None
        assert first.get_stats()["db_path"] == ":memory:"
        assert first.get_stats()["bytes_used"] == 0
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path", [":memory:", "./:memory:"])
def test_sqlite_memory_env_reopens_empty_without_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_global_store: None, path: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "sqlite")
    monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", path)
    original = stores.get_compression_store()
    key = original.store("Original in memory", "Short result")
    assert original.get_stats()["backend"]["backend_type"] == "sqlite"
    original.close()
    assert original.retrieve(key) is None

    replacement = stores.get_compression_store()
    assert replacement is not original
    assert replacement.get_stats()["backend"]["backend_type"] == "sqlite"
    assert replacement.retrieve(key) is None
    second_key = replacement.store("New original in memory", "Short result")
    assert replacement.retrieve(second_key).original_content == "New original in memory"
    replacement.close()
    stores.reset_compression_store()
    assert list(tmp_path.iterdir()) == []


def test_global_reopen_keeps_relative_database_at_its_original_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, isolated_global_store: None
) -> None:
    original_dir = tmp_path / "original"
    next_dir = tmp_path / "next"
    original_dir.mkdir()
    next_dir.mkdir()
    monkeypatch.chdir(original_dir)
    original = stores.get_compression_store(backend=SQLiteBackend("ccr.db"))
    key = original.store("Original result", "Short result")
    original.close()

    monkeypatch.chdir(next_dir)
    replacement = stores.get_compression_store()
    assert not (next_dir / "ccr.db").exists()
    assert replacement is not original
    assert replacement.retrieve(key).original_content == "Original result"


def test_global_sqlite_reopen_preserves_capacity_and_ttl(
    tmp_path: Path, isolated_global_store: None
) -> None:
    original = stores.get_compression_store(
        max_entries=1001, default_ttl=7200, backend=SQLiteBackend(tmp_path / "ccr.db")
    )
    keys = [original.store(f"Original result {index}", "Short result") for index in range(1000)]
    original.close()

    replacement = stores.get_compression_store()
    new_key = replacement.store("One more result", "Short result")
    assert replacement.retrieve(keys[0]).original_content == "Original result 0"
    assert replacement.get_entry_status(new_key)["ttl_seconds"] == 7200
    assert replacement.get_stats()["entry_count"] == 1001

    replacement.close()
    overridden = stores.get_compression_store(max_entries=1000, default_ttl=600)
    assert overridden.get_stats()["max_entries"] == 1000
    assert overridden.default_ttl_seconds == 600
    assert overridden.get_entry_status(new_key)["ttl_seconds"] == 7200


def test_reset_clears_the_database_of_a_closed_global_store(
    tmp_path: Path, isolated_global_store: None
) -> None:
    path = tmp_path / "ccr.db"
    original = stores.get_compression_store(backend=SQLiteBackend(path))
    key = original.store("Original result", "Short result")
    original.close()

    stores.reset_compression_store()

    with closing(SQLiteBackend(path)) as backend:
        assert backend.get(key) is None


def test_global_lookup_keeps_memory_entries_after_close(isolated_global_store: None) -> None:
    original = stores.get_compression_store()
    key = original.store("Original result", "Short result")
    original.close()

    replacement = stores.get_compression_store()
    assert replacement.retrieve(key).original_content == "Original result"
