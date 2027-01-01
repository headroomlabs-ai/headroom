"""Regression tests for the AUTO vector-backend selection order."""

from __future__ import annotations

from pathlib import Path

import pytest

from headroom.memory import factory
from headroom.memory.adapters import hnsw as hnsw_mod
from headroom.memory.adapters import sqlite_vector as sqlite_vector_mod
from headroom.memory.config import MemoryConfig


def test_auto_prefers_sqlite_vec_without_probing_hnsw(monkeypatch, tmp_path) -> None:
    import headroom.memory.adapters as adapters

    monkeypatch.setitem(adapters.__dict__, "_SQLITE_VEC_AVAILABLE", True)
    monkeypatch.setitem(adapters.__dict__, "_HNSW_AVAILABLE", None)
    monkeypatch.delitem(adapters.__dict__, "SQLITE_VEC_AVAILABLE", raising=False)
    monkeypatch.delitem(adapters.__dict__, "HNSW_AVAILABLE", raising=False)
    monkeypatch.setattr(
        hnsw_mod,
        "_check_hnswlib_available",
        lambda: pytest.fail("HNSW probe must not run when sqlite-vec is available"),
    )
    sentinel = object()
    monkeypatch.setattr(sqlite_vector_mod, "SQLiteVectorIndex", lambda **kwargs: sentinel)

    config = MemoryConfig(db_path=Path(tmp_path) / "memory.db")

    assert factory._create_vector_index(config) is sentinel
