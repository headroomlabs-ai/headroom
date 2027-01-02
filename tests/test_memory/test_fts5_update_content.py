"""Regression tests for FTS5TextIndex.update_content()."""

from __future__ import annotations

import contextlib
from pathlib import Path

from headroom.memory.adapters.fts5 import FTS5TextIndex


async def test_update_content_uses_single_connection_and_preserves_metadata(
    tmp_path: Path,
) -> None:
    index = FTS5TextIndex(tmp_path / "memory.db")
    index.index_raw("m1", "initial content", {"user_id": "u1", "session_id": "s1"})
    with index._get_conn() as conn:
        conn.execute("UPDATE memory_fts SET category = 'notes' WHERE memory_id = 'm1'")
        conn.commit()

    opens = 0
    max_depth = 0
    depth = 0
    original_get_conn = index._get_conn

    @contextlib.contextmanager
    def tracking_get_conn():
        nonlocal opens, max_depth, depth
        opens += 1
        depth += 1
        max_depth = max(max_depth, depth)
        try:
            with original_get_conn() as conn:
                yield conn
        finally:
            depth -= 1

    index._get_conn = tracking_get_conn  # type: ignore[method-assign]

    updated = await index.update_content("m1", "updated content")

    assert updated is True
    assert opens == 1
    assert max_depth == 1
    results = index.search("updated", k=5)
    assert len(results) == 1
    assert results[0].memory_id == "m1"
    assert results[0].content == "updated content"
    assert results[0].metadata == {
        "user_id": "u1",
        "session_id": "s1",
        "category": "notes",
    }
    assert index.search("initial", k=5) == []


async def test_update_content_returns_false_for_missing_id(tmp_path: Path) -> None:
    index = FTS5TextIndex(tmp_path / "memory.db")
    assert await index.update_content("missing", "new content") is False


async def test_update_content_begins_immediate_before_lookup(tmp_path: Path) -> None:
    index = FTS5TextIndex(tmp_path / "memory.db")
    index.index_raw("m1", "initial content", {"user_id": "u1", "session_id": "s1"})
    statements: list[str] = []
    original_get_conn = index._get_conn

    @contextlib.contextmanager
    def tracing_get_conn():
        with original_get_conn() as conn:
            conn.set_trace_callback(statements.append)
            yield conn

    index._get_conn = tracing_get_conn  # type: ignore[method-assign]

    assert await index.update_content("m1", "updated content") is True

    normalized = [statement.strip().upper() for statement in statements]
    begin = normalized.index("BEGIN IMMEDIATE")
    select = next(
        i for i, statement in enumerate(normalized) if statement.startswith("SELECT USER_ID")
    )
    delete = next(
        i
        for i, statement in enumerate(normalized)
        if statement.startswith("DELETE FROM MEMORY_FTS")
    )
    assert begin < select < delete
