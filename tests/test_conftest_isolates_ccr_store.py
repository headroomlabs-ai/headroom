"""Tests must never open the developer's real CCR retrieval store.

``reset_compression_store()`` empties the store it resets, so a suite that
used ``~/.headroom/ccr_store.db`` (or an exported ``HEADROOM_CCR_SQLITE_PATH``)
would delete a live proxy's entries. These checks only resolve paths: they
never create or reset a store, so they cannot wipe one either.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from headroom.cache import compression_store
from headroom.cache.backends.sqlite import default_db_path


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


def test_a_test_resolves_the_temp_store(tmp_path_factory: pytest.TempPathFactory) -> None:
    _assert_isolated(default_db_path(), tmp_path_factory)
    store = compression_store._compression_store
    db_path = getattr(getattr(store, "_backend", None), "_path", None)
    if db_path is not None:
        _assert_isolated(Path(db_path), tmp_path_factory)
