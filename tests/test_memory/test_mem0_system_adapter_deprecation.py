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


def _mocked_adapter(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    from unittest.mock import AsyncMock, MagicMock

    client = MagicMock()
    client.add.return_value = {"results": [{"id": "m1", "memory": "fact"}]}
    backend = MagicMock()
    backend._ensure_client = AsyncMock(return_value=client)
    monkeypatch.setattr(mem0_system_adapter, "Mem0Backend", lambda config: backend)
    with pytest.warns(DeprecationWarning):
        adapter = mem0_system_adapter.Mem0SystemAdapter()
    return adapter, client


def _decode_memory(metadata: dict):  # type: ignore[type-arg]  # noqa: ANN202
    """Decode a stored payload the way Mem0Backend's search does."""
    from headroom.memory.backends.mem0 import Mem0Backend

    return Mem0Backend._mem0_result_to_memory(
        object.__new__(Mem0Backend),
        {"id": "m1", "memory": "fact", "user_id": "bob", "metadata": metadata},
    )


def _decode(metadata: dict) -> dict:  # type: ignore[type-arg]
    """Decode a stored payload's caller metadata the way Mem0Backend's search does."""
    return _decode_memory(metadata).metadata


async def test_explicit_custom_metadata_decodes_to_its_own_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter, client = _mocked_adapter(monkeypatch)

    await adapter.save_memory(
        content="fact",
        user_id="bob",
        importance=0.5,
        metadata={"custom_metadata": {"source": "sdk"}},
    )
    saved = client.add.call_args.kwargs["metadata"]
    assert _decode(saved) == {"source": "sdk"}

    client.get.return_value = {"id": "m1", "memory": "fact", "user_id": "bob", "metadata": saved}
    await adapter.update_memory(
        "m1", "edited fact", user_id="bob", metadata={"custom_metadata": {"reviewed": True}}
    )
    updated = {**saved, **client.update.call_args.kwargs["metadata"]}
    assert _decode(updated) == {"source": "sdk", "reviewed": True}


async def test_reconfirming_a_legacy_flat_record_keeps_its_half_life(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Records saved before the ``custom_metadata`` mirror hold trust flat only."""
    from datetime import datetime, timedelta, timezone

    from headroom.proxy.memory_rank_policy import memory_trust_score, trust_metadata_for_update

    adapter, client = _mocked_adapter(monkeypatch)
    legacy = {
        "importance": 0.5,
        "session_id": None,
        "entities": [],
        "confidence": 0.9,
        "decay_half_life_days": 7.0,
    }
    client.get.return_value = {"id": "m1", "memory": "fact", "user_id": "bob", "metadata": legacy}

    asserted_at = datetime(2026, 6, 1, tzinfo=timezone.utc)
    trust = trust_metadata_for_update(previous=legacy, args={"confidence": 0.8}, now=asserted_at)
    await adapter.update_memory("m1", "edited fact", user_id="bob", metadata=trust)

    decoded = _decode({**legacy, **client.update.call_args.kwargs["metadata"]})
    assert decoded["decay_half_life_days"] == 7.0
    assert "importance" not in decoded
    later = asserted_at + timedelta(days=7)
    assert memory_trust_score(metadata=decoded, now=later) == pytest.approx(0.4)


async def test_explicit_custom_metadata_never_overwrites_record_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A nested ``importance`` is caller metadata, not the record's importance."""
    adapter, client = _mocked_adapter(monkeypatch)

    await adapter.save_memory(
        content="fact",
        user_id="bob",
        importance=0.5,
        metadata={"custom_metadata": {"importance": 0.2}},
    )
    saved = client.add.call_args.kwargs["metadata"]
    decoded = _decode_memory(saved)
    assert decoded.importance == 0.5
    assert decoded.metadata == {"importance": 0.2}

    client.get.return_value = {"id": "m1", "memory": "fact", "user_id": "bob", "metadata": saved}
    await adapter.update_memory(
        "m1", "edited fact", user_id="bob", metadata={"custom_metadata": {"importance": 0.3}}
    )
    decoded = _decode_memory({**saved, **client.update.call_args.kwargs["metadata"]})
    assert decoded.importance == 0.5
    assert decoded.metadata == {"importance": 0.3}


async def test_sdk_edit_resets_trust_given_only_in_custom_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Search scores the nested copy, so the update's reset check must see it too."""
    from datetime import datetime, timezone

    from headroom.memory.system import MemorySystem
    from headroom.proxy.memory_rank_policy import memory_trust_score

    adapter, client = _mocked_adapter(monkeypatch)
    await adapter.save_memory(
        content="fact",
        user_id="bob",
        importance=0.5,
        metadata={"custom_metadata": {"confidence": 0.9, "verification": ["test_pass"]}},
    )
    saved = client.add.call_args.kwargs["metadata"]
    now = datetime.now(timezone.utc)
    assert memory_trust_score(metadata=_decode(saved), now=now) == pytest.approx(0.95)

    client.get.return_value = {"id": "m1", "memory": "fact", "user_id": "bob", "metadata": saved}
    result = await MemorySystem(adapter, user_id="bob").handle_memory_update(
        memory_id="m1", new_content="edited fact", reason="edit"
    )
    assert result["success"] is True
    assert "Trust reset" in result["message"]

    updated = {**saved, **client.update.call_args.kwargs["metadata"]}
    assert memory_trust_score(metadata=_decode(updated), now=now) == 0.0


async def test_sdk_edit_keeps_a_nested_null_confidence_unscored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A null confidence is unscored to search, so an edit must not score it 0."""
    from datetime import datetime, timezone

    from headroom.memory.system import MemorySystem
    from headroom.proxy.memory_rank_policy import memory_trust_score

    adapter, client = _mocked_adapter(monkeypatch)
    await adapter.save_memory(
        content="fact",
        user_id="bob",
        importance=0.5,
        metadata={"custom_metadata": {"confidence": None}},
    )
    saved = client.add.call_args.kwargs["metadata"]
    now = datetime.now(timezone.utc)
    assert memory_trust_score(metadata=_decode(saved), now=now) is None

    client.get.return_value = {"id": "m1", "memory": "fact", "user_id": "bob", "metadata": saved}
    result = await MemorySystem(adapter, user_id="bob").handle_memory_update(
        memory_id="m1", new_content="edited fact", reason="edit"
    )
    assert result["success"] is True
    assert "Trust reset" not in result["message"]
    assert not client.update.call_args.kwargs.get("metadata")


async def test_dispatched_save_keeps_a_nested_creation_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``process_tool_call`` must not stamp a flat origin over a nested one.

    The adapter merges flat keys over the unwrapped ``custom_metadata``, so a
    dispatcher-side ``created_at_utc`` would reset the caller's backdated age.
    """
    from datetime import datetime, timedelta, timezone

    from headroom.memory.system import MemorySystem
    from headroom.proxy.memory_rank_policy import memory_trust_score

    adapter, client = _mocked_adapter(monkeypatch)
    now = datetime.now(timezone.utc)
    created = (now - timedelta(days=7)).isoformat()

    result = await MemorySystem(adapter, user_id="bob").process_tool_call(
        "memory_save",
        {
            "content": "fact",
            "importance": 0.5,
            "confidence": 0.8,
            "decay_half_life_days": 7,
            "metadata": {"custom_metadata": {"created_at_utc": created}},
        },
    )
    assert result["success"] is True

    decoded = _decode(client.add.call_args.kwargs["metadata"])
    assert decoded["created_at_utc"] == created
    assert "trust_asserted_at_utc" not in decoded
    assert memory_trust_score(metadata=decoded, now=now) == pytest.approx(0.4)
