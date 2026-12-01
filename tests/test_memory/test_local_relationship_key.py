"""The local backend reads the relationship key the memory_save schema advertises.

`memory_save`'s plain `relationships[]` schema (headroom/memory/tools.py) names the
relationship key `relation`. LocalBackend.save_memory read only `type`, so every
relationship saved through the tool was stored as the default `related_to`.
See https://github.com/headroomlabs-ai/headroom/issues/4362 (item 7).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from headroom.memory.adapters.sqlite_graph import SQLiteGraphStore
from headroom.memory.backends.local import LocalBackend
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


@pytest.mark.asyncio
async def test_concurrent_saves_share_the_same_graph_entity(tmp_path, monkeypatch):
    first, _ = _backend()
    second, _ = _backend()
    db_path = tmp_path / "graph.db"
    stores = [SQLiteGraphStore(db_path), SQLiteGraphStore(db_path)]
    first._graph, second._graph = stores
    both_missed = asyncio.Event()
    misses = 0

    def pause_after_miss(lookup):
        async def find(user_id, name):
            nonlocal misses
            entity = await lookup(user_id, name)
            if name.lower() == "release" and entity is None:
                misses += 1
                if misses == 2:
                    both_missed.set()
                await asyncio.wait_for(both_missed.wait(), timeout=5)
            return entity

        return find

    for store in stores:
        monkeypatch.setattr(store, "get_entity_by_name", pause_after_miss(store.get_entity_by_name))

    await asyncio.gather(
        first.save_memory(
            content="Release uses Blue",
            user_id="dev",
            entities=["Release", "Blue"],
            relationships=[{"source": "Release", "relation": "uses", "target": "Blue"}],
        ),
        second.save_memory(
            content="release uses Green",
            user_id="dev",
            entities=["release", "Green"],
            relationships=[{"source": "release", "relation": "uses", "target": "Green"}],
        ),
    )

    subgraph = await first.query_subgraph(["Release"], "dev", max_hops=1)
    assert {entity.name.lower() for entity in subgraph.entities} == {"release", "blue", "green"}
    entities = await stores[0].get_entities_for_user("dev")
    assert sorted(entity.name.lower() for entity in entities) == ["blue", "green", "release"]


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
