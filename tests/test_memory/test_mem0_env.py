"""Tests for Mem0 model/embedding-dimension configuration (#4245).

Covers:
- ``HEADROOM_MEM0_*`` env readers and validation
- Both ``Mem0Config`` dataclasses resolving env defaults, explicit args winning
- The config mappings both adapters hand to Mem0's ``from_config``
- ProxyConfig / MemoryConfig / MemoryHandler plumbing
"""

from __future__ import annotations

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


@pytest.mark.parametrize("raw", ["0", "-1", "abc", "1.5", "768d"])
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
    from headroom.memory.mem0_env import mem0_collection_name

    cfg = Mem0Config(
        llm_model="gateway/llm",
        embedder_model="gateway/embed",
        embedding_dims=768,
        collection_name="custom",
        qdrant_url="https://qdrant.internal:6333",
        enable_graph=False,
    )
    built = _build_local_mem0_config(cfg)

    expected_collection = mem0_collection_name("custom", "gateway/embed", 768)
    assert expected_collection != "custom"
    assert built["llm"] == {"provider": "openai", "config": {"model": "gateway/llm"}}
    assert built["embedder"] == {"provider": "openai", "config": {"model": "gateway/embed"}}
    assert built["vector_store"]["config"] == {
        "collection_name": expected_collection,
        "embedding_model_dims": 768,
        "url": "https://qdrant.internal:6333",
    }
    assert "graph_store" not in built


def test_direct_mem0_config_mapping_uses_configured_models() -> None:
    from headroom.memory.backends.direct_mem0 import Mem0Config, _build_direct_mem0_config
    from headroom.memory.mem0_env import mem0_collection_name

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

    expected_collection = mem0_collection_name("custom", "gateway/embed", 384)
    assert expected_collection != "custom"
    assert built["llm"] == {"provider": "openai", "config": {"model": "gateway/llm"}}
    assert built["embedder"] == {"provider": "openai", "config": {"model": "gateway/embed"}}
    assert built["vector_store"]["config"] == {
        "collection_name": expected_collection,
        "embedding_model_dims": 384,
        "host": "qdrant.internal",
        "port": 7333,
    }
    assert built["graph_store"]["provider"] == "neo4j"


def test_default_embedding_identity_keeps_base_collection_name() -> None:
    from headroom.memory.backends.direct_mem0 import (
        Mem0Config as DirectMem0Config,
    )
    from headroom.memory.backends.direct_mem0 import _build_direct_mem0_config
    from headroom.memory.backends.mem0 import (
        Mem0Config as LegacyMem0Config,
    )
    from headroom.memory.backends.mem0 import _build_local_mem0_config

    legacy = _build_local_mem0_config(
        LegacyMem0Config(collection_name="headroom_memories", enable_graph=False)
    )
    direct = _build_direct_mem0_config(
        DirectMem0Config(collection_name="custom", enable_graph=False)
    )
    assert legacy["vector_store"]["config"]["collection_name"] == "headroom_memories"
    assert direct["vector_store"]["config"]["collection_name"] == "custom"


def test_same_width_model_switch_uses_a_distinct_collection() -> None:
    """A same-dimension embedder model switch must not reuse the old collection."""
    from headroom.memory.backends.direct_mem0 import (
        Mem0Config as DirectMem0Config,
    )
    from headroom.memory.backends.direct_mem0 import _build_direct_mem0_config
    from headroom.memory.backends.mem0 import (
        Mem0Config as LegacyMem0Config,
    )
    from headroom.memory.backends.mem0 import _build_local_mem0_config
    from headroom.memory.mem0_env import mem0_collection_name

    switch_model = "gateway/unrelated-1536-model"
    assert switch_model != DEFAULT_MEM0_EMBEDDER_MODEL

    legacy_before = _build_local_mem0_config(
        LegacyMem0Config(
            embedder_model=DEFAULT_MEM0_EMBEDDER_MODEL,
            embedding_dims=1536,
            collection_name="headroom_memories",
            enable_graph=False,
        )
    )
    legacy_after = _build_local_mem0_config(
        LegacyMem0Config(
            embedder_model=switch_model,
            embedding_dims=1536,
            collection_name="headroom_memories",
            enable_graph=False,
        )
    )
    direct_before = _build_direct_mem0_config(
        DirectMem0Config(
            embedder_model=DEFAULT_MEM0_EMBEDDER_MODEL,
            embedding_dims=1536,
            collection_name="headroom_memories",
            enable_graph=False,
        )
    )
    direct_after = _build_direct_mem0_config(
        DirectMem0Config(
            embedder_model=switch_model,
            embedding_dims=1536,
            collection_name="headroom_memories",
            enable_graph=False,
        )
    )

    for before, after in ((legacy_before, legacy_after), (direct_before, direct_after)):
        before_cfg = before["vector_store"]["config"]
        after_cfg = after["vector_store"]["config"]
        # Same vector width: Qdrant itself cannot detect the model switch.
        assert before_cfg["embedding_model_dims"] == 1536
        assert after_cfg["embedding_model_dims"] == 1536
        assert before_cfg["collection_name"] == "headroom_memories"
        assert after_cfg["collection_name"] == mem0_collection_name(
            "headroom_memories", switch_model, 1536
        )
        assert before_cfg["collection_name"] != after_cfg["collection_name"]

    # Deterministic across processes/replicas, and switching back reuses the
    # original model's collection.
    direct_again = _build_direct_mem0_config(
        DirectMem0Config(
            embedder_model=switch_model,
            embedding_dims=1536,
            collection_name="headroom_memories",
            enable_graph=False,
        )
    )
    assert (
        direct_again["vector_store"]["config"]["collection_name"]
        == direct_after["vector_store"]["config"]["collection_name"]
    )


def test_direct_adapter_uses_same_model_bound_collection_as_mem0_mapping() -> None:
    from headroom.memory.backends.direct_mem0 import (
        DirectMem0Adapter,
        Mem0Config,
        _build_direct_mem0_config,
    )

    cfg = Mem0Config(
        embedder_model="gateway/unrelated-1536-model",
        embedding_dims=1536,
        collection_name="headroom_memories",
        enable_graph=False,
    )
    adapter = DirectMem0Adapter(cfg)
    built = _build_direct_mem0_config(cfg)

    assert (
        adapter._effective_collection_name() == built["vector_store"]["config"]["collection_name"]
    )
    assert adapter._effective_collection_name() != "headroom_memories"


def test_proxy_and_memory_configs_read_env_and_scope_bad_dims(
    monkeypatch: pytest.MonkeyPatch,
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

    # A bad dims value must not crash ProxyConfig / disabled / local-memory
    # construction; only an enabled Qdrant/Mem0 path validates it.
    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "not-a-number")
    fallback = ProxyConfig()
    assert fallback.mem0_embedding_dims is None
    assert MemoryConfig().mem0_embedding_dims is None
    local = MemoryConfig(enabled=True, backend="local")
    assert local.mem0_embedding_dims is None
    with pytest.raises(ValueError, match="HEADROOM_MEM0_EMBEDDING_DIMS"):
        MemoryConfig(enabled=True, backend="qdrant-neo4j")

    # Explicit overrides win even while the environment value is invalid.
    explicit = MemoryConfig(enabled=True, backend="qdrant-neo4j", mem0_embedding_dims=768)
    assert explicit.mem0_embedding_dims == 768
    explicit_proxy = ProxyConfig(mem0_embedding_dims=768)
    assert explicit_proxy.mem0_embedding_dims == 768


@pytest.mark.parametrize("raw", ["768d", "bad"])
def test_local_mem0_configs_reject_invalid_dims_env(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    from headroom.memory.backends.direct_mem0 import (
        Mem0Config as DirectMem0Config,
    )
    from headroom.memory.backends.mem0 import (
        Mem0Config as LegacyMem0Config,
    )

    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", raw)
    for cls in (DirectMem0Config, LegacyMem0Config):
        with pytest.raises(ValueError, match="HEADROOM_MEM0_EMBEDDING_DIMS"):
            cls()
        explicit = cls(embedding_dims=768)
        assert explicit.embedding_dims == 768


def test_cloud_mem0_config_ignores_invalid_local_dims_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.memory.backends.mem0 import (
        Mem0Config as LegacyMem0Config,
    )

    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "bad")
    cfg = LegacyMem0Config(mode="cloud", api_key="example")
    assert cfg.api_key == "example"
    assert cfg.embedding_dims is None
    with pytest.raises(ValueError, match="HEADROOM_MEM0_EMBEDDING_DIMS"):
        LegacyMem0Config(mode="local")


def test_configured_mem0_configs_keep_old_positional_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.memory.backends.direct_mem0 import (
        Mem0Config as DirectMem0Config,
    )
    from headroom.memory.backends.mem0 import (
        Mem0Config as LegacyMem0Config,
    )

    monkeypatch.delenv("HEADROOM_MEM0_EMBEDDING_DIMS", raising=False)

    direct = DirectMem0Config(
        "local",
        "neo4j://localhost:7687",
        "neo4j",
        "pw",
        None,
        "localhost",
        6333,
        None,
        None,
        False,
        6334,
        "custom-embed",
        "my_memories",
        False,
        True,
    )
    assert direct.embedder_model == "custom-embed"
    assert direct.collection_name == "my_memories"
    assert direct.enable_graph is False
    assert direct.async_writes is True
    assert direct.llm_model == DEFAULT_MEM0_LLM_MODEL
    assert direct.embedding_dims == DEFAULT_MEM0_EMBEDDING_DIMS

    direct_kw = DirectMem0Config(
        "local",
        "neo4j://localhost:7687",
        "neo4j",
        "pw",
        None,
        "localhost",
        6333,
        None,
        None,
        False,
        6334,
        collection_name="my_memories",
        enable_graph=False,
    )
    assert direct_kw.collection_name == "my_memories"
    assert direct_kw.enable_graph is False
    assert direct_kw.embedder_model == DEFAULT_MEM0_EMBEDDER_MODEL

    legacy = LegacyMem0Config(
        "local",
        None,
        "neo4j://localhost:7687",
        "neo4j",
        "pw",
        None,
        "localhost",
        6333,
        None,
        None,
        False,
        6334,
        "llm-x",
        "embed-x",
        False,
        "my_memories",
    )
    assert legacy.llm_model == "llm-x"
    assert legacy.embedder_model == "embed-x"
    assert legacy.enable_graph is False
    assert legacy.collection_name == "my_memories"
    assert legacy.embedding_dims == DEFAULT_MEM0_EMBEDDING_DIMS

    legacy_kw = LegacyMem0Config(
        "local",
        None,
        "neo4j://localhost:7687",
        "neo4j",
        "pw",
        None,
        "localhost",
        6333,
        None,
        None,
        False,
        6334,
        collection_name="my_memories",
        enable_graph=False,
    )
    assert legacy_kw.llm_model == DEFAULT_MEM0_LLM_MODEL
    assert legacy_kw.embedder_model == DEFAULT_MEM0_EMBEDDER_MODEL
    assert legacy_kw.enable_graph is False
    assert legacy_kw.collection_name == "my_memories"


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


def test_enabled_qdrant_proxy_construction_rejects_invalid_dims_before_qdrant_init(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Complete proxy construction path rejects 768d typo before Qdrant init."""
    from headroom.proxy import server as proxy_server
    from headroom.proxy.models import ProxyConfig

    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "768d")
    monkeypatch.setenv("HEADROOM_REQUIRE_RUST_CORE", "false")
    monkeypatch.setattr(proxy_server, "_check_rust_core", lambda: ("disabled", "test-python-only"))
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        memory_enabled=True,
        memory_backend="qdrant-neo4j",
        memory_db_path=str(tmp_path / "memory.db"),
    )
    assert config.mem0_embedding_dims is None
    with pytest.raises(ValueError, match="HEADROOM_MEM0_EMBEDDING_DIMS"):
        proxy_server.create_app(config)


def test_local_proxy_construction_ignores_invalid_dims_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from headroom.proxy import server as proxy_server
    from headroom.proxy.models import ProxyConfig

    monkeypatch.setenv("HEADROOM_MEM0_EMBEDDING_DIMS", "bad")
    monkeypatch.setenv("HEADROOM_REQUIRE_RUST_CORE", "false")
    monkeypatch.setattr(proxy_server, "_check_rust_core", lambda: ("disabled", "test-python-only"))
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        memory_enabled=True,
        memory_backend="local",
        memory_db_path=str(tmp_path / "memory.db"),
    )
    app = proxy_server.create_app(config)
    assert app.state.proxy.memory_handler is not None
    assert app.state.proxy.memory_handler.config.mem0_embedding_dims is None
