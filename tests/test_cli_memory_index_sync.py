"""Tests for memory CLI index synchronization (issue #2856).

Verifies that headroom memory delete/prune/purge/edit remove stale entries
from the FTS5 and vector search indexes, not just from the primary store, and
that import adds the memories it restores to both.

Vector index tests require sqlite-vec and are skipped when it is not installed.
They exercise the real SQLiteVectorIndex schema (vec0 virtual table) so that
the extension-aware connection path in _remove_from_search_indexes and
_clear_all_search_indexes is exercised rather than a plain-table stand-in.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from click.testing import CliRunner

import headroom.cli.memory as memory_cli
import headroom.memory.adapters as memory_adapters
import headroom.memory.factory as memory_factory
from headroom.cli.main import main
from headroom.cli.memory import (
    _clear_all_search_indexes,
    _remove_from_search_indexes,
)
from headroom.memory.adapters.fts5 import FTS5TextIndex
from headroom.memory.adapters.sqlite import SQLiteMemoryStore
from headroom.memory.config import MemoryConfig
from headroom.memory.models import Memory
from headroom.memory.ports import VectorFilter

# ---------------------------------------------------------------------------
# sqlite-vec availability guard
# ---------------------------------------------------------------------------

try:
    from headroom.memory.adapters.sqlite_vector import (
        SQLiteVectorIndex,
        is_sqlite_vec_available,
    )

    SQLITE_VEC_AVAILABLE = is_sqlite_vec_available()
except ImportError:
    SQLITE_VEC_AVAILABLE = False
    SQLiteVectorIndex = None  # type: ignore[assignment,misc]

requires_sqlite_vec = pytest.mark.skipif(
    not SQLITE_VEC_AVAILABLE, reason="sqlite-vec not available"
)

_VEC_DIM = 4  # small dimension keeps test seeding fast


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_memory(memory_id: str, content: str = "test content") -> Memory:
    return Memory(
        id=memory_id,
        content=content,
        user_id="test-user",
    )


def _seed_fts(db_path: Path, memories: list[Memory]) -> None:
    """Index memories into the FTS5 table."""
    fts = FTS5TextIndex(db_path=str(db_path))
    for mem in memories:
        asyncio.run(fts.index_memory(mem))


def _seed_vector(db_path: Path, memory_ids: list[str]) -> None:
    """Seed the vector DB using the real SQLiteVectorIndex (requires sqlite-vec).

    Creates the true vec0 virtual-table schema so the helpers under test
    exercise the extension-aware connection path.
    """
    vector_db = db_path.parent / f"{db_path.stem}_vectors.db"
    index = SQLiteVectorIndex(dimension=_VEC_DIM, db_path=str(vector_db))
    for mid in memory_ids:
        embedding = list(
            np.random.default_rng(abs(hash(mid))).standard_normal(_VEC_DIM).astype(float)
        )
        mem = Memory(id=mid, content="test", user_id="u", embedding=embedding)
        asyncio.run(index.index(mem))


def _fts_count(db_path: Path) -> int:
    with sqlite3.connect(str(db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM memory_fts").fetchone()[0]


def _fts_ids(db_path: Path) -> set[str]:
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute("SELECT memory_id FROM memory_fts").fetchall()
    return {r[0] for r in rows}


def _vector_ids(db_path: Path) -> set[str]:
    """Read surviving memory_ids from the metadata table (regular, no extension needed)."""
    vector_db = db_path.parent / f"{db_path.stem}_vectors.db"
    if not vector_db.exists():
        return set()
    with sqlite3.connect(str(vector_db)) as conn:
        rows = conn.execute("SELECT memory_id FROM vec_metadata").fetchall()
    return {r[0] for r in rows}


# ---------------------------------------------------------------------------
# _remove_from_search_indexes — FTS5 (no sqlite-vec required)
# ---------------------------------------------------------------------------


def test_remove_from_search_indexes_clears_fts_entries(tmp_path):
    db_path = tmp_path / "memory.db"
    mems = [_make_memory(f"id-{i}") for i in range(3)]
    _seed_fts(db_path, mems)
    assert _fts_count(db_path) == 3

    _remove_from_search_indexes(str(db_path), ["id-0", "id-2"])

    assert _fts_ids(db_path) == {"id-1"}


def test_remove_from_search_indexes_no_vector_db_is_noop(tmp_path):
    db_path = tmp_path / "memory.db"
    mems = [_make_memory("id-0")]
    _seed_fts(db_path, mems)

    # No vector DB → should not raise
    _remove_from_search_indexes(str(db_path), ["id-0"])

    assert _fts_count(db_path) == 0


def test_remove_from_search_indexes_empty_list_is_noop(tmp_path):
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [_make_memory("id-0")])
    assert _fts_count(db_path) == 1

    _remove_from_search_indexes(str(db_path), [])

    assert _fts_count(db_path) == 1


def test_remove_from_search_indexes_absent_optional_indexes_is_noop(tmp_path):
    """A primary-only store must not fail after its mutation already succeeded."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    asyncio.run(store.save(_make_memory("id-0")))

    assert _remove_from_search_indexes(str(db_path), ["id-0"]) is True
    assert _clear_all_search_indexes(str(db_path)) is True


def test_empty_uninitialized_vector_database_is_noop_without_sqlite_vec(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    asyncio.run(store.save(_make_memory("id-0")))
    (tmp_path / "memory_vectors.db").touch()
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)

    assert _remove_from_search_indexes(str(db_path), ["id-0"]) is True
    assert _clear_all_search_indexes(str(db_path)) is True


# ---------------------------------------------------------------------------
# _remove_from_search_indexes — vector index (real vec0 schema, requires sqlite-vec)
# ---------------------------------------------------------------------------


@requires_sqlite_vec
def test_remove_from_search_indexes_clears_vector_entries(tmp_path):
    """Exercise the real vec0 virtual-table schema so the extension-aware
    connection path in _remove_from_search_indexes is covered."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [])  # ensure memory.db exists
    _seed_vector(db_path, ["id-0", "id-1", "id-2"])
    assert _vector_ids(db_path) == {"id-0", "id-1", "id-2"}

    _remove_from_search_indexes(str(db_path), ["id-0", "id-2"])

    assert _vector_ids(db_path) == {"id-1"}


@requires_sqlite_vec
def test_remove_from_search_indexes_no_vector_rows_to_delete_is_noop(tmp_path):
    """IDs not present in the vector index must be silently skipped."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [])
    _seed_vector(db_path, ["id-0"])
    assert _vector_ids(db_path) == {"id-0"}

    _remove_from_search_indexes(str(db_path), ["id-99"])  # not in index

    assert _vector_ids(db_path) == {"id-0"}


# ---------------------------------------------------------------------------
# _clear_all_search_indexes — FTS5 (no sqlite-vec required)
# ---------------------------------------------------------------------------


def test_clear_all_search_indexes_removes_all_fts_entries(tmp_path):
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [_make_memory(f"id-{i}") for i in range(5)])
    assert _fts_count(db_path) == 5

    _clear_all_search_indexes(str(db_path))

    assert _fts_count(db_path) == 0


def test_clear_all_search_indexes_no_vector_db_is_noop(tmp_path):
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [_make_memory("id-0")])

    _clear_all_search_indexes(str(db_path))

    assert _fts_count(db_path) == 0  # FTS cleared; no vector DB is fine


# ---------------------------------------------------------------------------
# _clear_all_search_indexes — vector index (real vec0 schema, requires sqlite-vec)
# ---------------------------------------------------------------------------


@requires_sqlite_vec
def test_clear_all_search_indexes_removes_all_vector_entries(tmp_path):
    """Exercise the real vec0 virtual-table schema so the extension-aware
    connection path in _clear_all_search_indexes is covered."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [])
    _seed_vector(db_path, ["id-0", "id-1"])
    assert _vector_ids(db_path) == {"id-0", "id-1"}

    _clear_all_search_indexes(str(db_path))

    assert _vector_ids(db_path) == set()


# ---------------------------------------------------------------------------
# Integration: CLI commands wire up index sync correctly
# ---------------------------------------------------------------------------


def test_delete_command_removes_from_fts(tmp_path):
    """Simulate delete command: delete_batch then _remove_from_search_indexes."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    mem = _make_memory("abc123")
    asyncio.run(store.save(mem))
    _seed_fts(db_path, [mem])
    assert _fts_count(db_path) == 1

    asyncio.run(store.delete_batch(["abc123"]))
    _remove_from_search_indexes(str(db_path), ["abc123"])

    assert _fts_count(db_path) == 0


@requires_sqlite_vec
def test_delete_command_removes_from_vector_index(tmp_path):
    """Simulate delete command end-to-end with the real vec0 schema."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    mem = _make_memory("abc123")
    asyncio.run(store.save(mem))
    _seed_fts(db_path, [mem])
    _seed_vector(db_path, ["abc123"])
    assert _vector_ids(db_path) == {"abc123"}

    asyncio.run(store.delete_batch(["abc123"]))
    _remove_from_search_indexes(str(db_path), ["abc123"])

    assert _fts_count(db_path) == 0
    assert _vector_ids(db_path) == set()


def test_purge_command_clears_fts(tmp_path):
    """Simulate purge command: clear_all then _clear_all_search_indexes."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    for i in range(3):
        asyncio.run(store.save(_make_memory(f"id-{i}")))
    _seed_fts(db_path, [_make_memory(f"id-{i}") for i in range(3)])
    assert _fts_count(db_path) == 3

    asyncio.run(store.clear_all())
    _clear_all_search_indexes(str(db_path))

    assert _fts_count(db_path) == 0


@requires_sqlite_vec
def test_purge_command_clears_vector_index(tmp_path):
    """Simulate purge command end-to-end with the real vec0 schema."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    for i in range(3):
        asyncio.run(store.save(_make_memory(f"id-{i}")))
    _seed_fts(db_path, [_make_memory(f"id-{i}") for i in range(3)])
    _seed_vector(db_path, [f"id-{i}" for i in range(3)])
    assert _vector_ids(db_path) == {"id-0", "id-1", "id-2"}

    asyncio.run(store.clear_all())
    _clear_all_search_indexes(str(db_path))

    assert _fts_count(db_path) == 0
    assert _vector_ids(db_path) == set()


# ---------------------------------------------------------------------------
# import command
# ---------------------------------------------------------------------------


def _embedded_memory(memory_id: str, content: str, *, dimension: int = 384, **fields) -> Memory:
    embedding = np.random.default_rng(len(content)).standard_normal(dimension).astype(np.float32)
    return Memory(id=memory_id, content=content, user_id="u", embedding=embedding, **fields)


def _export_then_import(tmp_path: Path, db_path: Path, memories: list[Memory]):
    """Back up *memories* with the real export command and restore them into *db_path*."""
    source = tmp_path / "source.db"
    backup = tmp_path / "backup.json"
    asyncio.run(SQLiteMemoryStore(str(source)).save_batch(memories))
    exported = CliRunner().invoke(
        main, ["memory", "export", "--db-path", str(source), "--output", str(backup)]
    )
    assert exported.exit_code == 0, exported.output
    return CliRunner().invoke(
        main, ["memory", "import", str(backup), "--force", "--db-path", str(db_path)]
    )


def _import_records(tmp_path: Path, db_path: Path, records: list[Memory | dict]):
    """Import a backup holding *records* in exactly this order."""
    backup = tmp_path / "backup.json"
    data = [record if isinstance(record, dict) else record.to_dict() for record in records]
    backup.write_text(json.dumps(data), encoding="utf-8")
    return CliRunner().invoke(
        main, ["memory", "import", str(backup), "--force", "--db-path", str(db_path)]
    )


def _seed_embedded(db_path: Path, memories: list[Memory]) -> None:
    index = SQLiteVectorIndex(
        dimension=len(memories[0].embedding),
        db_path=db_path.parent / f"{db_path.stem}_vectors.db",
    )
    asyncio.run(index.index_batch(memories))
    asyncio.run(index.close())


def _vector_search(db_path: Path, memory: Memory) -> list[str]:
    """Return the contents the proxy's vector index finds for *memory*'s own embedding."""
    index = SQLiteVectorIndex(
        dimension=len(memory.embedding), db_path=db_path.parent / f"{db_path.stem}_vectors.db"
    )
    found = asyncio.run(
        index.search(VectorFilter(query_vector=memory.embedding, top_k=1, user_id="u"))
    )
    asyncio.run(index.close())
    return [result.memory.content for result in found]


@requires_sqlite_vec
def test_import_command_makes_memories_searchable(tmp_path):
    db_path = tmp_path / "memory.db"
    memories = [_embedded_memory("m1", "uses pnpm"), _embedded_memory("m2", "staging on 5433")]

    result = _export_then_import(tmp_path, db_path, memories)

    assert result.exit_code == 0, result.output
    assert _fts_ids(db_path) == {"m1", "m2"}
    assert _vector_ids(db_path) == {"m1", "m2"}
    assert _vector_search(db_path, memories[1]) == ["staging on 5433"]


@requires_sqlite_vec
def test_import_command_replaces_stale_index_entries(tmp_path):
    """An overwritten memory serves its new content; a superseded one leaves both indexes."""
    db_path = tmp_path / "memory.db"
    before = [_embedded_memory("m1", "uses npm"), _embedded_memory("m2", "old staging host")]
    _seed_embedded(db_path, before)
    _seed_fts(db_path, before)

    changed = _embedded_memory("m1", "uses pnpm now")
    superseded = _embedded_memory("m2", "old staging host", valid_until=datetime(2026, 1, 1))
    result = _export_then_import(tmp_path, db_path, [changed, superseded])

    assert result.exit_code == 0, result.output
    assert {memory_id: row[0] for memory_id, row in _fts_rows(db_path).items()} == {
        "m1": "uses pnpm now"
    }
    assert _vector_ids(db_path) == {"m1"}
    assert _vector_search(db_path, changed) == ["uses pnpm now"]


@pytest.mark.skipif(not memory_adapters.HNSW_AVAILABLE, reason="hnswlib not available")
def test_import_command_reaches_hnsw_when_the_runtime_uses_it(tmp_path, monkeypatch):
    """Without sqlite-vec the runtime searches HNSW, which it builds from the store."""
    monkeypatch.setattr(memory_adapters, "_SQLITE_VEC_AVAILABLE", False)
    monkeypatch.setattr(memory_factory, "_create_embedder", lambda _config: None)
    db_path = tmp_path / "memory.db"

    def runtime_search(*memories: Memory) -> set[str]:
        """Contents a newly started runtime finds for the memories' own embeddings."""
        config = MemoryConfig(db_path=db_path)
        _store, index, *_rest = asyncio.run(memory_factory.create_memory_system(config))
        queries = [VectorFilter(query_vector=m.embedding, user_id="u") for m in memories]
        found = [result for query in queries for result in asyncio.run(index.search(query))]
        return {result.memory.content for result in found}

    before = [_embedded_memory("m1", "uses npm"), _embedded_memory("m2", "old staging host")]
    result = _import_records(tmp_path, db_path, before)

    assert result.exit_code == 0, result.output
    assert "Restart a running Headroom proxy" in result.output
    assert runtime_search(*before) == {"uses npm", "old staging host"}

    changed = _embedded_memory("m1", "uses pnpm now")
    superseded = _embedded_memory("m2", "old staging host", valid_until=datetime(2026, 1, 1))
    for memory in (changed, superseded):
        result = _import_records(tmp_path, db_path, [memory])

        assert result.exit_code == 0, result.output
        # A running proxy still holds what either import replaced.
        assert "Restart a running Headroom proxy" in result.output
    assert runtime_search(changed, *before) == {"uses pnpm now"}


def test_import_command_reports_memories_without_embedding(tmp_path):
    db_path = tmp_path / "memory.db"

    result = _export_then_import(tmp_path, db_path, [_make_memory("m1", "never embedded")])

    assert result.exit_code == 0, result.output
    assert _fts_ids(db_path) == {"m1"}
    assert "1 imported memory(ies) have no embedding" in result.output


def test_import_command_indexes_text_without_numpy(tmp_path, monkeypatch):
    """The base install has no NumPy and so no vector index, but it has keyword search."""
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "headroom.memory.adapters.sqlite_vector", raising=False)
    monkeypatch.setattr(memory_adapters, "_SQLITE_VEC_AVAILABLE", None)
    db_path = tmp_path / "memory.db"

    result = _import_records(tmp_path, db_path, [_make_memory("m1", "never embedded")])

    assert result.exit_code == 0, result.output
    assert _fts_ids(db_path) == {"m1"}


def test_import_command_does_not_create_index_for_another_embedding_size(tmp_path):
    """An index of the wrong size would make every later memory save and search fail."""
    db_path = tmp_path / "memory.db"

    result = _export_then_import(
        tmp_path, db_path, [_embedded_memory("m1", "openai vector", dimension=1536)]
    )

    assert result.exit_code == 1
    assert "index sync incomplete" in result.output
    assert not (tmp_path / "memory_vectors.db").exists()
    assert asyncio.run(SQLiteMemoryStore(str(db_path)).get("m1")).content == "openai vector"


@requires_sqlite_vec
@pytest.mark.parametrize("other_size_first", [False, True])
@pytest.mark.parametrize("existing_index", [False, True])
def test_import_command_indexes_only_embeddings_that_fit(
    tmp_path, existing_index, other_size_first
):
    """The destination sets the vector size, whatever order the backup is in."""
    db_path = tmp_path / "memory.db"
    if existing_index:
        _seed_embedded(db_path, [_embedded_memory("m0", "already here")])
    memories = [_embedded_memory("m1", "fits"), _embedded_memory("m2", "other", dimension=768)]

    result = _import_records(tmp_path, db_path, memories[:: -1 if other_size_first else 1])

    assert result.exit_code == 1
    assert "1 embedding(s) are not valid vectors with the 384 dimensions" in " ".join(
        result.output.split()
    )
    assert _vector_ids(db_path) == ({"m0", "m1"} if existing_index else {"m1"})
    assert _fts_ids(db_path) >= {"m1", "m2"}


@requires_sqlite_vec
@pytest.mark.parametrize("malformed_first", [False, True])
@pytest.mark.parametrize(
    "embedding",
    [1.0, [[0.5]] * 384, [0.5] * 383 + [None], [1e39] * 384, [0.0] * 384],
    ids=["number", "nested", "null inside", "too large", "all zero"],
)
def test_import_command_reports_a_malformed_embedding_and_indexes_the_rest(
    tmp_path, embedding, malformed_first
):
    """One unusable vector must not cost the valid memories beside it their search."""
    db_path = tmp_path / "memory.db"
    before = [_embedded_memory("m1", "uses npm"), _embedded_memory("m2", "old staging host")]
    _seed_embedded(db_path, before)
    valid = _embedded_memory("m1", "uses pnpm now")
    malformed = {**_embedded_memory("m2", "new staging host").to_dict(), "embedding": embedding}

    result = _import_records(
        tmp_path, db_path, [malformed, valid] if malformed_first else [valid, malformed]
    )

    assert result.exit_code == 1
    assert "1 embedding(s) are not valid vectors" in " ".join(result.output.split())
    assert _vector_ids(db_path) == {"m1"}
    assert _vector_search(db_path, valid) == ["uses pnpm now"]
    assert {row[0] for row in _fts_rows(db_path).values()} == {"uses pnpm now", "new staging host"}


@requires_sqlite_vec
@pytest.mark.parametrize(
    ("field", "value", "indexed"),
    [
        ("id", None, {"m1"}),
        ("id", 5, {"m1", "5"}),
        ("importance", None, {"m1"}),
        ("metadata", "not an object", {"m1", "m2"}),
    ],
)
def test_import_command_indexes_the_rest_beside_a_malformed_field(tmp_path, field, value, indexed):
    db_path = tmp_path / "memory.db"
    valid = _embedded_memory("m1", "uses pnpm")
    odd = {**_embedded_memory("m2", "staging on 5433").to_dict(), field: value}

    result = _import_records(tmp_path, db_path, [odd, valid])

    assert result.exit_code == 0, result.output
    assert ("Skipped 1 malformed" in result.output) == (len(indexed) == 1)
    assert _vector_ids(db_path) == _fts_ids(db_path) == indexed
    assert _vector_search(db_path, valid) == ["uses pnpm"]


@requires_sqlite_vec
def test_import_command_does_not_size_an_empty_index_file_from_the_backup(tmp_path):
    db_path = tmp_path / "memory.db"
    vector_db = tmp_path / "memory_vectors.db"
    vector_db.touch()

    result = _export_then_import(
        tmp_path, db_path, [_embedded_memory("m1", "openai vector", dimension=768)]
    )

    assert result.exit_code == 1
    with sqlite3.connect(vector_db) as conn:
        assert conn.execute("SELECT count(*) FROM sqlite_master").fetchone() == (0,)


@requires_sqlite_vec
def test_import_command_uses_the_size_of_an_existing_index(tmp_path):
    """Stores built with another embedding model keep accepting their own backups."""
    db_path = tmp_path / "memory.db"
    _seed_embedded(db_path, [_embedded_memory("m1", "old", dimension=768)])
    changed = _embedded_memory("m1", "new text", dimension=768)

    result = _export_then_import(tmp_path, db_path, [changed])

    assert result.exit_code == 0, result.output
    assert _vector_search(db_path, changed) == ["new text"]


@requires_sqlite_vec
@pytest.mark.parametrize("reason", ["other size", "write fails"])
def test_import_command_drops_old_content_it_could_not_replace(tmp_path, monkeypatch, reason):
    """Semantic search must miss an overwritten memory rather than serve its old text."""
    db_path = tmp_path / "memory.db"
    before = _embedded_memory("m1", "staging is on 5432")
    _seed_embedded(db_path, [before])
    if reason == "write fails":

        async def fail(*_args):
            raise sqlite3.OperationalError("disk I/O error")

        monkeypatch.setattr(SQLiteVectorIndex, "index_batch", fail)
    dimension = 768 if reason == "other size" else 384
    changed = _embedded_memory("m1", "staging is on 5433", dimension=dimension)

    result = _export_then_import(tmp_path, db_path, [changed])

    assert result.exit_code == 1
    assert "index sync incomplete" in result.output
    assert _vector_search(db_path, before) == []
    assert _fts_rows(db_path)["m1"][0] == "staging is on 5433"


@requires_sqlite_vec
def test_import_command_indexes_last_record_of_repeated_id(tmp_path):
    """The indexes must agree with the primary store, where the last record wins."""
    db_path = tmp_path / "memory.db"
    first, last = _embedded_memory("m1", "first"), _embedded_memory("m1", "last one")

    result = _import_records(tmp_path, db_path, [first, last])

    assert result.exit_code == 0, result.output
    assert asyncio.run(SQLiteMemoryStore(str(db_path)).get("m1")).content == "last one"
    assert _fts_rows(db_path)["m1"][0] == "last one"
    assert _vector_search(db_path, last) == ["last one"]


def test_import_command_exits_nonzero_when_index_sync_fails(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    monkeypatch.setattr(memory_cli, "_remove_from_search_indexes", lambda *_args: False)

    result = _export_then_import(tmp_path, db_path, [_make_memory("m1")])

    assert result.exit_code == 1
    assert "index sync incomplete" in result.output
    assert asyncio.run(SQLiteMemoryStore(str(db_path)).get("m1")) is not None


# ---------------------------------------------------------------------------
# Failure-path: return value and exit-code impact
# ---------------------------------------------------------------------------


def test_remove_from_search_indexes_fts_failure_returns_false(tmp_path):
    """When FTS5 delete raises, the function returns False (not True)."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [_make_memory("id-0")])

    # sqlite3 is imported locally inside the helper so we patch the global module.
    original_connect = sqlite3.connect
    call_count = [0]

    def failing_connect(path, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:  # first call is the FTS5 db open
            raise sqlite3.OperationalError("simulated FTS5 failure")
        return original_connect(path, **kwargs)

    with patch("sqlite3.connect", side_effect=failing_connect):
        result = _remove_from_search_indexes(str(db_path), ["id-0"])

    assert result is False


def test_remove_from_search_indexes_sqlite_vec_missing_returns_false(tmp_path):
    """When sqlite_vec is absent and a vector DB exists, returns False."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [])
    # Create a non-empty vector DB file so the code doesn't short-circuit.
    vector_db = tmp_path / "memory_vectors.db"
    vector_db.write_bytes(b"placeholder")

    # Remove sqlite_vec from sys.modules so `import sqlite_vec` raises ImportError.
    with patch.dict(sys.modules, {"sqlite_vec": None}):
        result = _remove_from_search_indexes(str(db_path), ["id-0"])

    assert result is False


def test_clear_all_search_indexes_fts_failure_returns_false(tmp_path):
    """When FTS5 DELETE raises, _clear_all_search_indexes returns False."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [_make_memory("id-0")])

    original_connect = sqlite3.connect
    call_count = [0]

    def failing_connect(path, **kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            raise sqlite3.OperationalError("simulated FTS5 failure")
        return original_connect(path, **kwargs)

    with patch("sqlite3.connect", side_effect=failing_connect):
        result = _clear_all_search_indexes(str(db_path))

    assert result is False


def test_clear_all_search_indexes_sqlite_vec_missing_returns_false(tmp_path):
    """When sqlite_vec is absent and a vector DB exists, returns False."""
    db_path = tmp_path / "memory.db"
    _seed_fts(db_path, [])
    vector_db = tmp_path / "memory_vectors.db"
    vector_db.write_bytes(b"placeholder")

    with patch.dict(sys.modules, {"sqlite_vec": None}):
        result = _clear_all_search_indexes(str(db_path))

    assert result is False


def test_reindex_replaces_stale_entries_with_current_memories(tmp_path):
    """Reindex replaces outdated text and fills missing entries."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    memories = [_make_memory(f"id-{i}", f"content {i}") for i in range(5)]
    memories[0].content = "current rollout"
    for memory in memories:
        asyncio.run(store.save(memory))
    _seed_fts(db_path, [_make_memory(memories[0].id, "outdated rollout"), memories[1]])
    fts = FTS5TextIndex(db_path)
    assert [hit.memory_id for hit in fts.search("outdated")] == [memories[0].id]

    result = CliRunner().invoke(main, ["memory", "reindex", "--db-path", str(db_path)])

    assert result.exit_code == 0, result.output
    assert _fts_ids(db_path) == {memory.id for memory in memories}
    assert not fts.search("outdated")
    assert [hit.memory_id for hit in fts.search("current")] == [memories[0].id]
    assert "Re-indexed 5/5 memories" in result.output


@requires_sqlite_vec
def test_reindex_keeps_valid_vectors_and_removes_orphans(tmp_path):
    """Complete primary IDs, not one page, determine vector orphans."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    memories = [_make_memory(f"id-{i}", f"content {i}") for i in range(5)]
    for memory in memories:
        asyncio.run(store.save(memory))
    _seed_vector(db_path, [memory.id for memory in memories] + ["orphan"])

    result = CliRunner().invoke(main, ["memory", "reindex", "--db-path", str(db_path)])

    assert result.exit_code == 0, result.output
    assert _vector_ids(db_path) == {memory.id for memory in memories}


def test_delete_command_exits_nonzero_when_index_sync_fails(tmp_path, monkeypatch):
    """The real Click command must not report a partially synced delete as success."""
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    memory = _make_memory("abc123")
    asyncio.run(store.save(memory))
    monkeypatch.setattr(memory_cli, "_remove_from_search_indexes", lambda *_args: False)

    result = CliRunner().invoke(
        main,
        ["memory", "delete", memory.id, "--force", "--db-path", str(db_path)],
    )

    assert result.exit_code == 1
    assert asyncio.run(store.get(memory.id)) is None
    assert "index sync incomplete" in result.output


def test_edit_command_exits_nonzero_when_index_sync_fails(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    memory = _make_memory("abc123", "before")
    asyncio.run(store.save(memory))
    monkeypatch.setattr(memory_cli, "_remove_from_search_indexes", lambda *_args: False)

    result = CliRunner().invoke(
        main,
        [
            "memory",
            "edit",
            memory.id,
            "--content",
            "after",
            "--db-path",
            str(db_path),
        ],
    )

    assert result.exit_code == 1
    assert asyncio.run(store.get(memory.id)).content == "after"
    assert "index sync incomplete" in result.output


def test_prune_command_exits_nonzero_when_index_sync_fails(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    memory = _make_memory("abc123")
    asyncio.run(store.save(memory))
    monkeypatch.setattr(memory_cli, "_remove_from_search_indexes", lambda *_args: False)

    result = CliRunner().invoke(
        main,
        [
            "memory",
            "prune",
            "--low-importance",
            "1.0",
            "--force",
            "--db-path",
            str(db_path),
        ],
    )

    assert result.exit_code == 1
    assert asyncio.run(store.get(memory.id)) is None
    assert "index sync incomplete" in result.output


def test_purge_command_exits_nonzero_when_index_sync_fails(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    memory = _make_memory("abc123")
    asyncio.run(store.save(memory))
    monkeypatch.setattr(memory_cli, "_clear_all_search_indexes", lambda *_args: False)

    result = CliRunner().invoke(
        main,
        ["memory", "purge", "--confirm", "--db-path", str(db_path)],
        input="y\n",
    )

    assert result.exit_code == 1
    assert asyncio.run(store.get(memory.id)) is None
    assert "index sync incomplete" in result.output


# ---------------------------------------------------------------------------
# reindex batching
# ---------------------------------------------------------------------------


def _fts_rows(db_path: Path) -> dict[str, tuple[str, str, str, str]]:
    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT memory_id, content, user_id, session_id, category FROM memory_fts"
        ).fetchall()
    return {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}


def _seeded_store(db_path: Path, count: int) -> list[Memory]:
    store = SQLiteMemoryStore(str(db_path))
    memories = []
    for i in range(count):
        mem = _make_memory(f"id-{i}", f"content {i}")
        mem.session_id = f"session-{i % 3}"
        memories.append(mem)
        asyncio.run(store.save(mem))
    return memories


def test_reindex_matches_normal_indexing_for_active_memories(tmp_path):
    db_path = tmp_path / "memory.db"
    expected_db = tmp_path / "expected.db"
    store = SQLiteMemoryStore(str(db_path))
    first = _make_memory("first", "project rollout notes")
    second = _make_memory("second", "rollout notes")
    second.session_id = "active-session"
    old = _make_memory("old", "rollout drafts")
    old.valid_until = datetime.now(timezone.utc)
    for memory in (first, second, old):
        asyncio.run(store.save(memory))
    _seed_fts(db_path, [old])
    _seed_fts(expected_db, [first, second])

    result = CliRunner().invoke(main, ["memory", "reindex", "--db-path", str(db_path)])

    assert result.exit_code == 0, result.output
    assert _fts_rows(db_path) == _fts_rows(expected_db)
    assert "Re-indexed 2/2 memories" in result.output


def test_reindex_empty_store_indexes_nothing_and_succeeds(tmp_path):
    db_path = tmp_path / "memory.db"
    SQLiteMemoryStore(str(db_path))

    result = CliRunner().invoke(main, ["memory", "reindex", "--db-path", str(db_path)])

    assert result.exit_code == 0, result.output
    assert _fts_ids(db_path) == set()
    assert "Re-indexed 0/0 memories" in result.output


def test_reindex_preserves_utc_order_for_tied_matches(tmp_path):
    db_path = tmp_path / "memory.db"
    store = SQLiteMemoryStore(str(db_path))
    earlier = _make_memory("alpha", "rollout alpha")
    earlier.created_at = datetime(2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=2)))
    later = _make_memory("bravo", "rollout bravo")
    later.created_at = datetime(2026, 1, 1, 11, tzinfo=timezone.utc)
    for memory in (later, earlier):
        asyncio.run(store.save(memory))
    _seed_fts(db_path, [earlier, later])
    fts = FTS5TextIndex(db_path)
    assert [hit.memory_id for hit in fts.search("rollout", k=1)] == [earlier.id]

    result = CliRunner().invoke(main, ["memory", "reindex", "--db-path", str(db_path)])

    assert result.exit_code == 0, result.output
    with closing(sqlite3.connect(str(db_path))) as connection:
        order = connection.execute("SELECT memory_id FROM memory_fts ORDER BY rowid").fetchall()
    assert order == [(earlier.id,), (later.id,)]
    assert [hit.memory_id for hit in fts.search("rollout", k=1)] == [earlier.id]


def test_failed_reindex_preserves_previous_search_results(tmp_path, monkeypatch):
    db_path = tmp_path / "memory.db"
    previous, _ = _seeded_store(db_path, 2)
    _seed_fts(db_path, [previous])
    connect = sqlite3.connect

    class FailingIndexWrite(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            if sql.lstrip().startswith("INSERT INTO memory_fts"):
                raise sqlite3.OperationalError("simulated index write failure")
            return super().execute(sql, parameters)

        def executemany(self, sql, parameters):
            if sql.lstrip().startswith("INSERT INTO memory_fts"):
                raise sqlite3.OperationalError("simulated index write failure")
            return super().executemany(sql, parameters)

    def connect_with_failure(*args, **kwargs):
        return connect(*args, factory=FailingIndexWrite, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect_with_failure)
        result = CliRunner().invoke(main, ["memory", "reindex", "--db-path", str(db_path)])

    assert result.exit_code == 1
    assert "simulated index write failure" in result.output
    hits = FTS5TextIndex(db_path).search("content")
    assert [hit.memory_id for hit in hits] == [previous.id]
