"""Tests must never open the developer's real CCR retrieval store.

``reset_compression_store()`` empties the store it resets, so a suite that
used ``~/.headroom/ccr_store.db`` (or an exported ``HEADROOM_CCR_SQLITE_PATH``)
would delete a live proxy's entries. These checks never reset or clear a
store, so they cannot wipe one either.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from headroom.cache.backends.sqlite import SQLiteBackend, default_db_path
from headroom.cache.compression_store import get_compression_store


def _assert_isolated(path: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    path = path.resolve()
    assert path.is_relative_to(tmp_path_factory.getbasetemp().resolve())
    assert not path.is_relative_to((Path.home() / ".headroom").resolve())


@pytest.fixture(scope="module")
def path_seen_by_a_module_fixture() -> Path:
    # Module-scoped fixtures (a proxy polling /stats) run before any
    # function-scoped fixture, so they must already see the temp store.
    return default_db_path()


def test_a_module_fixture_resolves_the_temp_store(
    path_seen_by_a_module_fixture: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    _assert_isolated(path_seen_by_a_module_fixture, tmp_path_factory)


def test_the_global_store_opens_the_temp_store(tmp_path_factory: pytest.TempPathFactory) -> None:
    _assert_isolated(default_db_path(), tmp_path_factory)
    # The file a default backend's connection actually has open, even when
    # this test runs alone.
    _assert_isolated(_opened_file(SQLiteBackend()), tmp_path_factory)
    # The global store: opened here if no earlier test did. An earlier test may
    # have installed a non-SQLite backend, which has no file to check.
    backend = get_compression_store()._backend
    if isinstance(backend, SQLiteBackend):
        _assert_isolated(_opened_file(backend), tmp_path_factory)


def _opened_file(backend: SQLiteBackend) -> Path:
    assert backend._conn is not None
    return Path(backend._conn.execute("PRAGMA database_list").fetchone()[2])
