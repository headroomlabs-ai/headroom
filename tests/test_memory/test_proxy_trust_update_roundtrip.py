"""Proxy save -> update -> search trust round trip on the real local backend.

Trust fields describe the content version they were asserted for: an update that
does not restate them resets the new version to confidence 0, and restating them
reconfirms the new content and restarts its decay clock.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pytest

from headroom.memory.adapters.cache import LRUMemoryCache
from headroom.memory.adapters.fts5 import FTS5TextIndex
from headroom.memory.adapters.sqlite import SQLiteMemoryStore
from headroom.memory.adapters.sqlite_vector import SQLiteVectorIndex, is_sqlite_vec_available
from headroom.memory.backends.local import LocalBackend, LocalBackendConfig
from headroom.memory.config import MemoryConfig
from headroom.memory.core import HierarchicalMemory
from headroom.proxy.memory_handler import MemoryConfig as ProxyMemoryConfig
from headroom.proxy.memory_handler import MemoryHandler

pytestmark = pytest.mark.skipif(not is_sqlite_vec_available(), reason="sqlite-vec unavailable")

USER = "alice"


class _FixedEmbedder:
    async def embed(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [await self.embed(t) for t in texts]


@pytest.fixture
def handler(tmp_path, monkeypatch) -> Any:
    async def create(cls: type, config: MemoryConfig | None = None) -> HierarchicalMemory:
        return HierarchicalMemory(
            SQLiteMemoryStore(tmp_path / "memory.db"),
            SQLiteVectorIndex(dimension=3, db_path=tmp_path / "vectors.db"),
            FTS5TextIndex(tmp_path / "memory.db"),
            _FixedEmbedder(),
            LRUMemoryCache(),
            MemoryConfig(auto_bubble=False, vector_dimension=3),
        )

    monkeypatch.setattr(HierarchicalMemory, "create", classmethod(create))
    backend = LocalBackend(
        LocalBackendConfig(db_path=str(tmp_path / "memory.db"), graph_persist=False)
    )
    memory_handler = MemoryHandler(ProxyMemoryConfig(enabled=False), agent_type="codex")
    memory_handler._backend = backend
    return memory_handler


async def _save(handler: MemoryHandler, content: str, **trust: Any) -> str:
    payload = json.loads(
        await handler._execute_save({"content": content, "importance": 0.5, **trust}, USER)
    )
    assert payload["status"] == "saved", payload
    return payload["memory_id"]


async def _update(handler: MemoryHandler, memory_id: str, content: str, **extra: Any) -> dict:
    return json.loads(
        await handler._execute_update(
            {"memory_id": memory_id, "new_content": content, "reason": "changed", **extra},
            USER,
        )
    )


async def _search(handler: MemoryHandler, query: str, **extra: Any) -> dict:
    return json.loads(await handler._execute_search({"query": query, **extra}, USER))


@pytest.mark.asyncio
async def test_update_without_trust_args_resets_the_new_version(handler: MemoryHandler) -> None:
    memory_id = await _save(
        handler, "deploy target is staging", confidence=0.9, verification=["test_pass"]
    )

    updated = await _update(handler, memory_id, "deploy target is production")
    assert updated["status"] == "updated"
    assert "Trust reset" in updated["note"]

    found = await _search(handler, "deploy target")
    assert [m["content"] for m in found["memories"]] == ["deploy target is production"]
    assert found["memories"][0]["trust"] == 0.0

    dropped = await _search(handler, "deploy target", min_trust=0.5)
    assert dropped["count"] == 0


@pytest.mark.asyncio
async def test_update_with_trust_args_reconfirms_the_new_version(handler: MemoryHandler) -> None:
    memory_id = await _save(
        handler, "deploy target is staging", confidence=0.4, decay_half_life_days=30
    )

    updated = await _update(
        handler,
        memory_id,
        "deploy target is production",
        confidence=0.95,
        verification=["human_review"],
    )
    assert updated["status"] == "updated"
    assert "note" not in updated

    found = await _search(handler, "deploy target")
    hit = found["memories"][0]
    assert hit["content"] == "deploy target is production"
    # 1 - (1 - 0.95) * 0.5**1
    assert hit["trust"] == pytest.approx(0.975, abs=1e-3)

    stored = await handler.backend.get_memory(updated["memory_id"])
    assert stored is not None
    assert stored.metadata["confidence"] == 0.95
    assert stored.metadata["verification"] == ["human_review"]
    # Omitted half-life is inherited from the previous version.
    assert stored.metadata["decay_half_life_days"] == 30.0
    asserted = datetime.fromisoformat(stored.metadata["trust_asserted_at_utc"])
    assert (datetime.now(timezone.utc) - asserted).total_seconds() < 60


@pytest.mark.asyncio
async def test_update_of_a_legacy_memory_stays_unscored(handler: MemoryHandler) -> None:
    memory_id = await _save(handler, "the standup is at 9am")

    updated = await _update(handler, memory_id, "the standup is at 10am")
    assert updated["status"] == "updated"
    assert "note" not in updated

    found = await _search(handler, "standup", min_trust=0.5)
    assert [m["content"] for m in found["memories"]] == ["the standup is at 10am"]
    assert "trust" not in found["memories"][0]


@pytest.mark.asyncio
async def test_update_with_invalid_trust_args_writes_nothing(handler: MemoryHandler) -> None:
    memory_id = await _save(handler, "deploy target is staging", confidence=0.9)

    rejected = await _update(handler, memory_id, "deploy target is production", confidence=2.0)
    assert rejected == {"status": "error", "error": "confidence must be a number between 0 and 1"}

    found = await _search(handler, "deploy target")
    assert [m["content"] for m in found["memories"]] == ["deploy target is staging"]
    assert found["memories"][0]["trust"] == pytest.approx(0.9)
