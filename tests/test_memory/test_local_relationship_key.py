"""The local backend reads the relationship key the memory_save schema advertises.

`memory_save`'s plain `relationships[]` schema (headroom/memory/tools.py) names the
relationship key `relation`. LocalBackend.save_memory read only `type`, so every
relationship saved through the tool was stored as the default `related_to`.
See https://github.com/headroomlabs-ai/headroom/issues/4362 (item 7).
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from threading import Barrier, get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from headroom.memory.adapters.fts5 import FTS5TextIndex
from headroom.memory.adapters.sqlite import SQLiteMemoryStore
from headroom.memory.adapters.sqlite_graph import SQLiteGraphStore
from headroom.memory.backends.local import LocalBackend
from headroom.memory.config import MemoryConfig
from headroom.memory.core import HierarchicalMemory
from headroom.memory.models import Memory
from headroom.memory.tools import MEMORY_TOOLS


def _backend() -> tuple[LocalBackend, AsyncMock]:
    backend = LocalBackend()
    backend._initialized = True

    async def fake_add(**kwargs: object) -> Memory:
        return Memory(
            id="m1",
            content=str(kwargs["content"]),
            user_id=str(kwargs["user_id"]),
            entity_refs=list(kwargs["entity_refs"]),  # type: ignore[arg-type]
        )

    async def fake_add_entity(entity: object) -> object:
        return entity

    add_relationship = AsyncMock()
    backend._hierarchical_memory = SimpleNamespace(add=AsyncMock(side_effect=fake_add))
    backend._graph = SimpleNamespace(
        get_entity_by_name=AsyncMock(side_effect=lambda user_id, name: None),
        add_entity=AsyncMock(side_effect=fake_add_entity),
        add_relationship=add_relationship,
    )
    return backend, add_relationship


def _persistent_backend(path):
    db_path = path / "memory.db"
    backend = LocalBackend()
    backend._hierarchical_memory = HierarchicalMemory(
        SQLiteMemoryStore(db_path),
        SimpleNamespace(dimension=3, index=AsyncMock(), remove=AsyncMock()),
        FTS5TextIndex(db_path),
        SimpleNamespace(embed=AsyncMock(return_value=np.array([1, 0, 0], dtype=np.float32))),
        config=MemoryConfig(auto_bubble=False, vector_dimension=3),
    )
    backend._graph = SQLiteGraphStore(path / "graph.db")
    backend._initialized = True
    return backend


@pytest.mark.asyncio
async def test_concurrent_saves_keep_shared_graph_links_after_delete(tmp_path, monkeypatch):
    first, second = (_persistent_backend(tmp_path) for _ in range(2))
    graph = await first.get_graph()
    simultaneous_writers = Barrier(2, timeout=10)
    writers = []

    def synchronize_first_write(open_connection):
        pending = True

        @contextmanager
        def connect():
            with open_connection() as connection:

                def trace(sql):
                    nonlocal pending
                    if pending and sql == "BEGIN IMMEDIATE":
                        pending = False
                        writers.append((get_ident(), connection))
                        simultaneous_writers.wait()

                connection.set_trace_callback(trace)
                yield connection

        return connect

    for backend in (first, second):
        store = await backend.get_graph()
        monkeypatch.setattr(store, "_get_conn", synchronize_first_write(store._get_conn))

    def save(backend, source, target):
        return asyncio.run(
            backend.save_memory(
                content=f"{source} uses {target}",
                user_id="dev",
                entities=[source, target],
                relationships=[{"source": source, "relation": "uses", "target": target}],
            )
        )

    blue, green = await asyncio.gather(
        asyncio.to_thread(save, first, "Release", "Blue"),
        asyncio.to_thread(save, second, "release", "Green"),
    )

    assert not simultaneous_writers.broken
    assert len({thread for thread, _ in writers}) == 2
    assert len({connection for _, connection in writers}) == 2
    assert blue.id != green.id
    entities = await graph.get_entities_for_user("dev")
    assert sorted(entity.name.lower() for entity in entities) == ["blue", "green", "release"]
    release = await graph.get_entity_by_name("dev", "Release")
    assert release is not None
    creator = release.metadata["source_memory_id"]
    survivor, target = (green, "green") if creator == blue.id else (blue, "blue")

    assert await first.delete_memory(creator)
    assert await first.get_memory(survivor.id) is not None
    remaining = await first.query_subgraph(["Release"], "dev", max_hops=1)
    assert {entity.name.lower() for entity in remaining.entities} == {"release", target}
    assert [edge.metadata["source_memory_id"] for edge in remaining.relationships] == [survivor.id]

    # Two notes can also contribute distinct edges between the same nodes.
    duplicate = await first.save_memory(
        content="Write down the same relationship again",
        user_id="dev",
        entities=["Release", target],
        relationships=[{"source": "Release", "relation": "uses", "target": target}],
    )
    assert await first.delete_memory(duplicate.id)
    remaining = await first.query_subgraph(["Release"], "dev", max_hops=1)
    assert [edge.metadata["source_memory_id"] for edge in remaining.relationships] == [survivor.id]

    assert await first.delete_memory(survivor.id)
    assert await graph.get_entities_for_user("dev") == []


@pytest.mark.asyncio
async def test_delete_keeps_entity_referenced_by_another_note_without_an_edge(tmp_path):
    backend = _persistent_backend(tmp_path)
    first = await backend.save_memory("First sighting", user_id="dev", entities=['München "Ops"'])
    second = await backend.save_memory("Second sighting", user_id="dev", entities=['MÜNCHEN "OPS"'])
    graph = await backend.get_graph()

    assert await backend.delete_memory(first.id)
    entity = await graph.get_entity_by_name("dev", 'München "Ops"')
    assert entity is not None
    assert entity.metadata["source_memory_id"] == second.id

    assert await backend.delete_memory(second.id)
    assert await graph.get_entities_for_user("dev") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("delete_first_fact", [True, False])
async def test_fact_batch_edge_survives_until_all_facts_are_deleted(tmp_path, delete_first_fact):
    backend = _persistent_backend(tmp_path)
    await backend.save_memory("Dana and Acme are known", user_id="dev", entities=["Dana", "Acme"])
    first = await backend.save_memory(
        "Notes about Dana",
        user_id="dev",
        facts=["Prefers dark mode", "Dana works at Acme"],
        extracted_entities=[{"entity": "Dana"}, {"entity": "Acme"}],
        extracted_relationships=[
            {"source": "Dana", "relationship": "works_at", "destination": "Acme"},
        ],
    )
    second = next(
        memory
        for memory in await backend.get_user_memories("dev")
        if memory.content == "Dana works at Acme"
    )
    target, survivor = (first, second) if delete_first_fact else (second, first)
    original = await backend.query_subgraph(["Dana"], "dev", max_hops=1)
    assert len(original.relationships) == 1

    assert await backend.delete_memory(target.id)
    assert await backend.get_memory(survivor.id) is not None
    remaining = await backend.query_subgraph(["Dana"], "dev", max_hops=1)
    assert {entity.name for entity in remaining.entities} == {"Dana", "Acme"}
    assert [edge.id for edge in remaining.relationships] == [original.relationships[0].id]
    assert remaining.relationships[0].metadata["source_memory_id"] == survivor.id

    assert await backend.delete_memory(survivor.id)
    graph = await backend.get_graph()
    assert {entity.name for entity in await graph.get_entities_for_user("dev")} == {"Dana", "Acme"}
    assert (await backend.query_subgraph(["Dana"], "dev", max_hops=1)).relationships == []


@pytest.mark.asyncio
async def test_save_with_explicit_null_entity_type_uses_the_default(tmp_path):
    backend = _persistent_backend(tmp_path)
    saved = await backend.save_memory(
        "Release uses the blue pool",
        user_id="dev",
        extracted_entities=[{"entity": "Release", "entity_type": None}],
    )

    assert await backend.get_memory(saved.id) is not None
    graph = await backend.get_graph()
    entity = await graph.get_entity_by_name("dev", "Release")
    assert entity is not None
    assert entity.entity_type == "unknown"


def test_schema_names_the_key_relation() -> None:
    """Pins the premise: the advertised schema uses `relation`, not `type`."""
    save = next(t for t in MEMORY_TOOLS if t["function"]["name"] == "memory_save")
    item = save["function"]["parameters"]["properties"]["relationships"]["items"]
    assert "relation" in item["required"]
    assert "type" not in item["properties"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        ({"source": "Alice", "relation": "works_with", "target": "Bob"}, "works_with"),
        ({"source": "Alice", "type": "manages", "target": "Bob"}, "manages"),
        ({"source": "Alice", "target": "Bob"}, "related_to"),
    ],
)
async def test_relationship_type_is_read_from_relation_or_type(
    rel: dict[str, str], expected: str
) -> None:
    backend, add_relationship = _backend()

    await backend.save_memory(
        content="Alice works with Bob",
        user_id="alice",
        entities=["Alice", "Bob"],
        relationships=[rel],
    )

    add_relationship.assert_awaited_once()
    stored = add_relationship.await_args.args[0]
    assert stored.relation_type == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_relationships",
    [
        ["Alice works_with Bob"],
        [{"source": None, "target": "Bob", "relation": "knows"}],
        [{"source": "Alice", "target": ["Bob"]}],
        [None, 7],
    ],
)
async def test_malformed_relationships_are_skipped_before_the_row_is_stored(
    bad_relationships: list[object],
) -> None:
    """LLM junk must not raise after the write (a retry would duplicate the row)."""
    backend, add_relationship = _backend()

    memory = await backend.save_memory(
        content="Alice works with Bob",
        user_id="alice",
        entities=["Alice", "Bob"],
        relationships=bad_relationships,  # type: ignore[arg-type]
    )

    assert memory.id == "m1"
    assert backend._hierarchical_memory.add.await_count == 1
    add_relationship.assert_not_awaited()


@pytest.mark.asyncio
async def test_malformed_item_does_not_drop_the_well_formed_ones() -> None:
    backend, add_relationship = _backend()

    await backend.save_memory(
        content="Alice works with Bob",
        user_id="alice",
        entities=["Alice", "Bob"],
        relationships=[
            "Alice works_with Bob",  # type: ignore[list-item]
            {"source": "Alice", "relation": "works_with", "target": "Bob"},
        ],
    )

    add_relationship.assert_awaited_once()
    assert add_relationship.await_args.args[0].relation_type == "works_with"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_entities",
    [[{"entity": ["X"]}], [{"entity": 7}], ["X"], [None]],
)
async def test_malformed_extracted_entities_are_skipped(bad_entities: list[object]) -> None:
    backend, _ = _backend()

    memory = await backend.save_memory(
        content="x",
        user_id="alice",
        extracted_entities=bad_entities,  # type: ignore[arg-type]
        extracted_relationships=["junk"],  # type: ignore[arg-type]
    )

    assert memory.entity_refs == []
    assert backend._hierarchical_memory.add.await_count == 1


@pytest.mark.asyncio
async def test_well_formed_extracted_entities_and_relationships_unchanged() -> None:
    backend, add_relationship = _backend()

    memory = await backend.save_memory(
        content="x",
        user_id="alice",
        extracted_entities=[
            {"entity": "Alice", "entity_type": "person"},
            {"entity": "Bob", "entity_type": "person"},
        ],
        extracted_relationships=[
            {"source": "Alice", "relationship": "manages", "destination": "Bob"}
        ],
    )

    assert memory.entity_refs == ["Alice", "Bob"]
    add_relationship.assert_awaited_once()
    assert add_relationship.await_args.args[0].relation_type == "manages"
