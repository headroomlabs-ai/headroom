"""Mem0SystemAdapter is deprecated in favour of DirectMem0Adapter."""

from __future__ import annotations

import pytest

from headroom.memory.backends import mem0_system_adapter


def test_mem0_system_adapter_warns_deprecated(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mem0Backend's constructor needs no live services, but stub it so the test
    # does not depend on the optional mem0 install.
    monkeypatch.setattr(mem0_system_adapter, "Mem0Backend", lambda config: object())
    with pytest.warns(DeprecationWarning, match="Mem0SystemAdapter is deprecated"):
        mem0_system_adapter.Mem0SystemAdapter()


_ENTITY = [{"entity": "Netflix", "entity_type": "organization"}]
_RELATION = [{"source": "user", "relationship": "works_at", "destination": "Netflix"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "runs_mem0_extraction"),
    [
        ({"facts": ["Works at Netflix"]}, False),
        ({"extracted_entities": _ENTITY}, False),
        ({"extracted_relationships": _RELATION}, False),
        # The legacy names do not select the optimized path.
        ({"entities": ["Netflix"]}, True),
        ({"relationships": _RELATION}, True),
        # Empty pre-extracted inputs do not count either.
        ({"facts": [], "extracted_entities": [], "extracted_relationships": []}, True),
    ],
)
async def test_direct_adapter_skips_mem0_extraction_only_for_pre_extracted_args(
    kwargs: dict, runs_mem0_extraction: bool
) -> None:
    """The deprecation names facts/extracted_entities/extracted_relationships as the
    way to skip Mem0's LLM extraction; entities/relationships alone still run it."""
    from unittest.mock import AsyncMock, MagicMock

    from headroom.memory.backends.direct_mem0 import DirectMem0Adapter, Mem0Config

    adapter = DirectMem0Adapter(Mem0Config(enable_graph=True))
    adapter._ensure_initialized = AsyncMock()  # type: ignore[method-assign]
    mem0_client = MagicMock()
    mem0_client.add.return_value = {"results": [{"id": "m1", "memory": "Works at Netflix"}]}
    adapter._mem0_client = mem0_client
    write_facts = AsyncMock(return_value=["f1"])
    write_graph = AsyncMock()
    adapter._write_facts_to_qdrant = write_facts  # type: ignore[method-assign]
    adapter._write_graph_to_neo4j = write_graph  # type: ignore[method-assign]

    await adapter.save_memory(
        content="I work at Netflix", user_id="u1", importance=0.5, background=False, **kwargs
    )

    assert mem0_client.add.called is runs_mem0_extraction
    assert write_facts.called is not runs_mem0_extraction


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "lookup",
    [
        ValueError("backend rejected the lookup"),
        OSError("backend unreachable"),
        None,
        {"id": "m1", "memory": "x"},
        {"id": "m1", "memory": "x", "user_id": "alice"},
    ],
    ids=["value-error", "os-error", "missing", "no-owner", "other-owner"],
)
async def test_delete_is_refused_unless_the_owner_is_confirmed(
    monkeypatch: pytest.MonkeyPatch, lookup: object
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    client = MagicMock()
    if isinstance(lookup, Exception):
        client.get.side_effect = lookup
    else:
        client.get.return_value = lookup
    backend = MagicMock()
    backend._ensure_client = AsyncMock(return_value=client)
    monkeypatch.setattr(mem0_system_adapter, "Mem0Backend", lambda config: backend)
    with pytest.warns(DeprecationWarning):
        adapter = mem0_system_adapter.Mem0SystemAdapter()

    assert await adapter.delete_memory("m1", user_id="bob") is False
    client.delete.assert_not_called()

    client.get.side_effect = None
    client.get.return_value = {"id": "m1", "memory": "x", "user_id": "bob"}
    assert await adapter.delete_memory("m1", user_id="bob") is True
    client.delete.assert_called_once_with(memory_id="m1")


async def test_trust_metadata_reaches_the_custom_metadata_that_search_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mem0Backend's search decodes caller metadata from ``custom_metadata`` only.

    Save and update must mirror caller metadata there, or trust written through
    this adapter is invisible to ``memory_trust_score`` and ``min_trust``.
    """
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock, MagicMock

    from headroom.memory.backends.mem0 import Mem0Backend
    from headroom.proxy.memory_rank_policy import memory_trust_score

    client = MagicMock()
    client.add.return_value = {"results": [{"id": "m1", "memory": "fact"}]}
    backend = MagicMock()
    backend._ensure_client = AsyncMock(return_value=client)
    monkeypatch.setattr(mem0_system_adapter, "Mem0Backend", lambda config: backend)
    with pytest.warns(DeprecationWarning):
        adapter = mem0_system_adapter.Mem0SystemAdapter()

    await adapter.save_memory(
        content="fact",
        user_id="bob",
        importance=0.5,
        metadata={"source": "sdk", "confidence": 0.9, "verification": ["test_pass"]},
    )
    saved = client.add.call_args.kwargs["metadata"]
    assert saved["custom_metadata"] == {
        "source": "sdk",
        "confidence": 0.9,
        "verification": ["test_pass"],
    }

    client.get.return_value = {
        "id": "m1",
        "memory": "fact",
        "user_id": "bob",
        "metadata": {**saved},
    }
    reset = {"confidence": 0.0, "verification": []}
    await adapter.update_memory("m1", "edited fact", user_id="bob", metadata=reset)
    updated = client.update.call_args.kwargs["metadata"]
    assert updated["custom_metadata"] == {"source": "sdk", **reset}

    # Decode the stored payload the way Mem0Backend's search does.
    decoded = Mem0Backend._mem0_result_to_memory(
        object.__new__(Mem0Backend),
        {"id": "m1", "memory": "edited fact", "user_id": "bob", "metadata": updated},
    )
    now = datetime.now(timezone.utc)
    assert memory_trust_score(metadata=decoded.metadata, now=now) == 0.0
