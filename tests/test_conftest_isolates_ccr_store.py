"""Tests must never open the developer's real CCR retrieval store.

``reset_compression_store()`` empties the store it resets, so a suite that
used ``~/.headroom/ccr_store.db`` would delete a live proxy's entries.
"""

from __future__ import annotations

from pathlib import Path

from headroom.cache.compression_store import get_compression_store, reset_compression_store


def test_the_ccr_store_lives_in_the_session_temp_dir(tmp_path_factory) -> None:
    reset_compression_store()
    try:
        path = Path(get_compression_store()._backend._path).resolve()
    finally:
        reset_compression_store()
    assert path.is_relative_to(tmp_path_factory.getbasetemp().resolve())
    assert not path.is_relative_to(Path.home() / ".headroom")
