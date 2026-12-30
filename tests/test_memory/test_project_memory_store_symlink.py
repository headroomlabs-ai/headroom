"""Project .headroom memory stores must not follow repository symlinks."""

from __future__ import annotations

from pathlib import Path

import pytest

from headroom.memory.backends.local import LocalBackendConfig
from headroom.memory.storage_paths import guard_memory_db_path
from headroom.memory.storage_router import (
    BackendRouter,
    BackendRouterConfig,
    MemoryStorageMode,
    RequestContext,
)
from tests._mcp_stub import import_module_with_mcp_stub

mcp_server_mod = import_module_with_mcp_stub("headroom.memory.mcp_server")


def _symlink_or_skip(target: Path, link: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"cannot create symlink fixture here: {exc}")


def test_guard_refuses_symlinked_headroom_dir(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / ".headroom", target_is_directory=True)

    with pytest.raises(OSError, match="symlink"):
        guard_memory_db_path(project / ".headroom" / "memory.db", create_parent=True, cwd=project)

    assert list(outside.iterdir()) == []


def test_guard_refuses_symlinked_graph_db(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".headroom").mkdir(parents=True)
    outside = tmp_path / "outside-graph.db"
    outside.write_text("keep\n")
    _symlink_or_skip(outside, project / ".headroom" / "memory_graph.db")

    with pytest.raises(OSError, match="symlink"):
        guard_memory_db_path(project / ".headroom" / "memory.db", create_parent=True, cwd=project)

    assert outside.read_text() == "keep\n"


def test_guard_normal_project_store(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    db_path = guard_memory_db_path(
        project / ".headroom" / "memory.db", create_parent=True, cwd=project
    )

    assert (project / ".headroom").is_dir()
    assert db_path == project.resolve() / ".headroom" / "memory.db"


def test_guard_leaves_global_path_unchanged(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    custom = tmp_path / "shared" / "memory.db"

    assert guard_memory_db_path(custom, create_parent=True, cwd=project) == custom


def test_guard_creates_parent_of_store_outside_the_project(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    db_path = tmp_path / "operator-store" / "nested" / "memory.db"

    assert guard_memory_db_path(db_path, create_parent=True, cwd=project) == db_path
    assert db_path.parent.is_dir()


def test_guard_creates_fresh_headroom_store_under_a_missing_directory(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    db_path = tmp_path / "new-workspace" / ".headroom" / "stores" / "memory.db"

    guarded = guard_memory_db_path(db_path, create_parent=True, cwd=project)

    assert guarded == db_path.resolve()
    assert db_path.parent.is_dir()


def test_storage_router_refuses_symlinked_project_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / ".headroom", target_is_directory=True)
    monkeypatch.chdir(project)

    class FakeBackend:
        def __init__(self, cfg: LocalBackendConfig) -> None:
            self.cfg = cfg

    monkeypatch.setattr("headroom.memory.storage_router.LocalBackend", FakeBackend)
    router = BackendRouter(
        BackendRouterConfig(
            mode=MemoryStorageMode.PROJECT,
            root_dir=project / ".headroom" / "memories",
            global_db_path=project / ".headroom" / "memory.db",
            backend_config_template=LocalBackendConfig(
                db_path=str(project / ".headroom" / "memory.db")
            ),
        )
    )
    ctx = RequestContext(
        headers={"x-headroom-cwd": str(project)}, system_prompt="", base_user_id="alice"
    )

    with pytest.raises(OSError, match="symlink"):
        router.backend_for(ctx)

    assert list(outside.iterdir()) == []


def test_create_memory_server_refuses_symlinked_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / ".headroom", target_is_directory=True)
    monkeypatch.chdir(project)

    with pytest.raises(OSError, match="symlink"):
        mcp_server_mod.create_memory_server(str(project / ".headroom" / "memory.db"))

    assert list(outside.iterdir()) == []


def test_mcp_main_refuses_symlinked_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / ".headroom", target_is_directory=True)
    monkeypatch.chdir(project)
    monkeypatch.setattr(mcp_server_mod.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(mcp_server_mod.sys, "argv", ["memory-mcp"])
    monkeypatch.setattr(mcp_server_mod.asyncio, "run", lambda payload: None)

    with pytest.raises(SystemExit, match="symlink"):
        mcp_server_mod.main()

    assert list(outside.iterdir()) == []


def test_mcp_main_reports_a_store_parent_that_is_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocker = tmp_path / ".headroom"
    blocker.write_text("keep\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcp_server_mod.logging, "basicConfig", lambda **kwargs: None)
    monkeypatch.setattr(mcp_server_mod.sys, "argv", ["memory-mcp"])

    with pytest.raises(SystemExit, match="cannot use memory store"):
        mcp_server_mod.main()

    assert blocker.read_text(encoding="utf-8") == "keep\n"


def test_guard_refuses_symlinked_ancestor_above_nested_headroom(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "alias", target_is_directory=True)
    db_path = project / "alias" / ".headroom" / "memory.db"

    with pytest.raises(OSError, match="symlink"):
        guard_memory_db_path(db_path, create_parent=True, cwd=project)

    assert list(outside.iterdir()) == []


def test_guard_refuses_symlinked_component_above_nested_headroom(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "nested").mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / "nested" / "alias", target_is_directory=True)
    db_path = project / "nested" / "alias" / "deep" / ".headroom" / "memory.db"

    with pytest.raises(OSError, match="symlink"):
        guard_memory_db_path(db_path, create_parent=True, cwd=tmp_path)

    assert list(outside.iterdir()) == []


def test_proxy_local_memory_symlink_disables_memory_not_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app

    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / ".headroom", target_is_directory=True)
    monkeypatch.chdir(project)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        memory_enabled=True,
        memory_backend="local",
    )
    app = create_app(config)
    assert app.state.proxy.memory_handler is None
    with TestClient(app) as client:
        assert client.get("/livez").status_code == 200
        data = client.get("/readyz").json()
    assert data["checks"]["memory"]["enabled"] is False
    assert list(outside.iterdir()) == []


def test_proxy_starts_without_memory_when_explicit_db_parent_is_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app

    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    blocker = tmp_path / ".headroom"
    blocker.write_text("keep\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        memory_enabled=True,
        memory_backend="local",
        memory_db_path=str(blocker / "memory.db"),
    )
    app = create_app(config)

    assert app.state.proxy.memory_handler is None
    with TestClient(app) as client:
        assert client.get("/livez").status_code == 200
        data = client.get("/readyz").json()
    assert data["checks"]["memory"]["enabled"] is False
    # `headroom wrap --memory` reads this to decide whether it can reuse the proxy.
    with TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8787") as client:
        assert client.get("/health").json()["config"]["memory"] is False
    assert blocker.read_text(encoding="utf-8") == "keep\n"


def test_proxy_qdrant_memory_unaffected_by_symlinked_headroom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from headroom.memory.backends import direct_mem0
    from headroom.proxy.models import ProxyConfig
    from headroom.proxy.server import create_app

    monkeypatch.setenv("HEADROOM_SKIP_UPSTREAM_CHECK", "1")
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(outside, project / ".headroom", target_is_directory=True)
    monkeypatch.chdir(project)

    class FakeDirectMem0Adapter:
        def __init__(self, config):
            self.config = config

        async def ensure_initialized(self):
            return None

    monkeypatch.setattr(direct_mem0, "DirectMem0Adapter", FakeDirectMem0Adapter)
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        memory_enabled=True,
        memory_backend="qdrant-neo4j",
    )
    app = create_app(config)
    assert app.state.proxy.memory_handler is not None
    with TestClient(app) as client:
        data = client.get("/readyz").json()
    assert data["checks"]["memory"]["backend"] == "qdrant-neo4j"
    assert list(outside.iterdir()) == []


def test_guard_refuses_symlink_dotdot_escape_before_normalizing(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    store = tmp_path / "store"
    active = store / "active"
    active.mkdir(parents=True)
    _symlink_or_skip(active, project / "link", target_is_directory=True)
    db_path = project / "link" / ".." / ".headroom" / "memory.db"

    with pytest.raises(OSError, match="symlink"):
        guard_memory_db_path(db_path, create_parent=True, cwd=project)

    assert not (project / ".headroom").exists()
    assert not (store / ".headroom").exists()
