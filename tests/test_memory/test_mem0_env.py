"""Tests for Mem0 model/embedding-dimension configuration (#4245).

Covers:
- ``HEADROOM_MEM0_*`` env readers and validation
- Both ``Mem0Config`` dataclasses resolving env defaults, explicit args winning
- The config mappings both adapters hand to Mem0's ``from_config``
- ProxyConfig / MemoryConfig / MemoryHandler plumbing
"""

from __future__ import annotations

import logging

import pytest

from headroom.memory.mem0_env import (
    DEFAULT_MEM0_EMBEDDER_MODEL,
    DEFAULT_MEM0_EMBEDDING_DIMS,
    DEFAULT_MEM0_LLM_MODEL,
    mem0_env_embedder_model,
    mem0_env_embedding_dims,
    mem0_env_llm_model,
)

_MEM0_ENV_VARS = (
    "HEADROOM_MEM0_LLM_MODEL",
    "HEADROOM_MEM0_EMBEDDER_MODEL",
    "HEADROOM_MEM0_EMBEDDING_DIMS",
)


@pytest.fixture(autouse=True)
def _clear_mem0_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _MEM0_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_env_readers_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HEADROOM_QDRANT_HOST", raising=False)
    assert mem0_env_llm_model() == DEFAULT_MEM0_LLM_MODEL
    assert mem0_env_embedder_model() == DEFAULT_MEM0_EMBEDDER_MODEL
    assert mem0_env_embedding_dims() == DEFAULT_MEM0_EMBEDDING_DIMS


def test_env_readers_trim_and_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HEADROOM_MEM0_LLM_MODEL", "  gateway/llm  ")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDER_MODEL", "  local-embed  ")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", " 768 ")
    assert mem0_env_llm_model() == "gateway/llm"
    assert mem0_env_embedder_model() == "local-embed"
    assert mem0_env_embedding_dims() == 768


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "1.5"])
def test_env_dims_rejects_invalid(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", raw)
    with pytest.raises(ValueError, match="HEADROOM_MEM0_EMBEDDING_DIMS"):
        mem0_env_embedding_dims()


def test_both_mem0_configs_read_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.memory.backends.direct_mem0 import Mem0Config as DirectMem0Config
    from headroom.memory.backends.mem0 import Mem0Config as LegacyMem0Config

    monkeypatch.setenv("HEADROOM_MEM0_LLM_MODEL", "local/llm")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDER_MODEL", "local/embed")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "384")

    for cls in (DirectMem0Config, LegacyMem0Config):
        cfg = cls()
        assert cfg.llm_model == "local/llm"
        assert cfg.embedder_model == "local/embed"
        assert cfg.embedding_dims == 384


def test_mem0_config_explicit_wins_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.memory.backends.direct_mem0 import Mem0Config as DirectMem0Config
    from headroom.memory.backends.mem0 import Mem0Config as LegacyMem0Config

    monkeypatch.setenv("HEADROOM_MEM0_LLM_MODEL", "env/llm")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDER_MODEL", "env/embed")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "384")

    for cls in (DirectMem0Config, LegacyMem0Config):
        cfg = cls(llm_model="explicit/llm", embedder_model="explicit/embed", embedding_dims=1024)
        assert cfg.llm_model == "explicit/llm"
        assert cfg.embedder_model == "explicit/embed"
        assert cfg.embedding_dims == 1024


def test_legacy_local_mem0_config_mapping_uses_configured_models() -> None:
    from headroom.memory.backends.mem0 import Mem0Config, _build_local_mem0_config

    cfg = Mem0Config(
        llm_model="gateway/llm",
        embedder_model="gateway/embed",
        embedding_dims=768,
        collection_name="custom",
        qdrant_url="https://qdrant.internal:6333",
        enable_graph=False,
    )
    built = _build_local_mem0_config(cfg)

    assert built["llm"] == {"provider": "openai", "config": {"model": "gateway/llm"}}
    assert built["embedder"] == {"provider": "openai", "config": {"model": "gateway/embed"}}
    assert built["vector_store"]["config"] == {
        "collection_name": "custom",
        "embedding_model_dims": 768,
        "url": "https://qdrant.internal:6333",
    }
    assert "graph_store" not in built


def test_direct_mem0_config_mapping_uses_configured_models() -> None:
    from headroom.memory.backends.direct_mem0 import Mem0Config, _build_direct_mem0_config

    cfg = Mem0Config(
        llm_model="gateway/llm",
        embedder_model="gateway/embed",
        embedding_dims=384,
        collection_name="custom",
        qdrant_host="qdrant.internal",
        qdrant_port=7333,
        enable_graph=True,
    )
    built = _build_direct_mem0_config(cfg)

    assert built["llm"] == {"provider": "openai", "config": {"model": "gateway/llm"}}
    assert built["embedder"] == {"provider": "openai", "config": {"model": "gateway/embed"}}
    assert built["vector_store"]["config"] == {
        "collection_name": "custom",
        "embedding_model_dims": 384,
        "host": "qdrant.internal",
        "port": 7333,
    }
    assert built["graph_store"]["provider"] == "neo4j"


def test_proxy_and_memory_configs_read_env_and_bad_dims_fall_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from headroom.proxy.memory_handler import MemoryConfig
    from headroom.proxy.models import ProxyConfig

    monkeypatch.setenv("HEADROOM_MEM0_LLM_MODEL", "gateway/llm")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDER_MODEL", "gateway/embed")
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "768")

    proxy_cfg = ProxyConfig()
    assert proxy_cfg.mem0_llm_model == "gateway/llm"
    assert proxy_cfg.mem0_embedder_model == "gateway/embed"
    assert proxy_cfg.mem0_embedding_dims == 768

    memory_cfg = MemoryConfig()
    assert memory_cfg.mem0_llm_model == "gateway/llm"
    assert memory_cfg.mem0_embedder_model == "gateway/embed"
    assert memory_cfg.mem0_embedding_dims == 768

    # A bad dims value must not crash every ProxyConfig construction while
    # memory is off; the memory backend's own config still rejects it.
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "not-a-number")
    with caplog.at_level(logging.WARNING, logger="headroom.proxy.models"):
        fallback = ProxyConfig()
    assert fallback.mem0_embedding_dims == DEFAULT_MEM0_EMBEDDING_DIMS
    assert "HEADROOM_MEM0_EMBEDDING_DIMS" in caplog.text
    with pytest.raises(ValueError, match="HEADROOM_MEM0_EMBEDDING_DIMS"):
        MemoryConfig()


@pytest.mark.asyncio
async def test_memory_handler_passes_mem0_settings_to_direct_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.memory.backends import direct_mem0
    from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler

    captured: list[direct_mem0.Mem0Config] = []

    class _FakeAdapter:
        def __init__(self, config: direct_mem0.Mem0Config) -> None:
            captured.append(config)

        async def ensure_initialized(self) -> None:
            return None

    monkeypatch.setattr(direct_mem0, "DirectMem0Adapter", _FakeAdapter)
    handler = MemoryHandler(
        MemoryConfig(
            enabled=True,
            backend="qdrant-neo4j",
            mem0_llm_model="gateway/llm",
            mem0_embedder_model="gateway/embed",
            mem0_embedding_dims=384,
        )
    )
    await handler._ensure_initialized()

    assert len(captured) == 1
    assert captured[0].llm_model == "gateway/llm"
    assert captured[0].embedder_model == "gateway/embed"
    assert captured[0].embedding_dims == 384
