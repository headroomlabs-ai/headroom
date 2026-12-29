"""Where per-project memory stores land, driven through the real CLI (GH #4712 review).

The proxy help advertised ``--memory-storage-root`` before the flag existed, and
git keying never set ``MemoryConfig.storage_root``: an explicit
``--memory-db-path`` was silently dropped and the store landed in
``~/.headroom/memory`` regardless. These tests exercise the
CLI → ``ProxyConfig`` → ``MemoryHandler`` path rather than constructing
``MemoryConfig`` directly.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli.main import main
from headroom.memory.storage_router import MemoryStorageMode, ProjectKeyStrategy
from headroom.proxy.helpers import memory_storage_root_from_config
from headroom.proxy.memory_handler import MemoryConfig, MemoryHandler


def _invoke_proxy(*args: str) -> object:
    calls: list[object] = []
    with (
        patch("headroom.proxy.server.run_server", lambda config, **kw: calls.append(config)),
        patch("headroom.cli.port_discovery.probe_headroom_proxy", return_value=False),
    ):
        result = CliRunner().invoke(main, ["proxy", "--port", "8799", *args])
    assert result.exit_code == 0, result.output
    assert calls, result.output
    return calls[-1]


def _router_root(config: object) -> Path:
    """Root the handler would use, built the way ``ProxyServer`` builds it."""
    memory_config = MemoryConfig(
        enabled=True,
        db_path=getattr(config, "memory_db_path", "") or "headroom_memory.db",
        storage_root=memory_storage_root_from_config(config),
        storage_mode=MemoryStorageMode(getattr(config, "memory_storage_mode", "project")),
        project_key_strategy=ProjectKeyStrategy(
            mode=getattr(config, "memory_project_key_strategy", "cwd")
        ),
    )
    return MemoryHandler(memory_config)._router._config.root_dir


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    return tmp_path


def test_cli_exposes_memory_storage_root(home: Path) -> None:
    config = _invoke_proxy(
        "--memory",
        "--memory-project-key",
        "git",
        "--memory-storage-root",
        str(home / "chosen"),
    )

    assert config.memory_storage_root == str(home / "chosen")
    assert _router_root(config) == home / "chosen"


def test_git_mode_keeps_an_explicit_db_path_as_storage_root_seed(home: Path) -> None:
    db_path = home / "custom" / "memory.db"
    config = _invoke_proxy(
        "--memory",
        "--memory-project-key",
        "git",
        "--memory-db-path",
        str(db_path),
    )

    assert config.memory_storage_root == ""
    # Regression: git mode used to ignore the flag and use ~/.headroom/memory.
    assert _router_root(config) == home / "custom" / "memories"


def test_git_mode_without_a_root_uses_the_host_wide_default(home: Path) -> None:
    config = _invoke_proxy("--memory", "--memory-project-key", "git")

    assert _router_root(config) == home / "home" / ".headroom" / "memory"


def test_configured_paths_keep_their_literal_whitespace(home: Path) -> None:
    """A path with leading/trailing spaces names that directory, never a trimmed one."""
    spacey_root = f" {home / 'stores'} "
    config = _invoke_proxy(
        "--memory",
        "--memory-project-key",
        "git",
        "--memory-storage-root",
        spacey_root,
    )
    assert config.memory_storage_root == spacey_root
    assert memory_storage_root_from_config(config) == spacey_root

    spacey_db = f" {home / 'custom'} /memory.db "
    db_config = _invoke_proxy(
        "--memory",
        "--memory-project-key",
        "git",
        "--memory-db-path",
        spacey_db,
    )
    assert db_config.memory_db_path == spacey_db
    assert memory_storage_root_from_config(db_config) == str(
        Path(spacey_db).resolve().parent / "memories"
    )


def test_proxy_starts_from_a_read_only_launch_dir_with_an_explicit_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only ``--memory-storage-root``: no launch-local ``.headroom`` is created.

    The launch directory is a regular file, so any attempt to create
    ``.headroom`` under it fails the way a read-only checkout does — while the
    explicit memory root stays writable.
    """
    from headroom.proxy.server import HeadroomProxy, ProxyConfig

    launch = tmp_path / "read-only-checkout"
    launch.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(Path, "cwd", lambda: launch)

    root = tmp_path / "stores"
    proxy = HeadroomProxy(
        ProxyConfig(
            memory_enabled=True,
            memory_db_path="",
            memory_storage_root=str(root),
            memory_project_key_strategy="git",
            usage_reporting=False,
            rate_limit_enabled=False,
        )
    )

    handler = proxy.memory_handler
    assert handler is not None
    assert handler._router._config.root_dir == root
    assert Path(handler.config.db_path) == root / "memory.db"
    assert not (launch / ".headroom").exists()


def test_global_mode_keeps_the_launch_local_default_db_with_a_storage_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Global mode stores memories *in* ``db_path``, so a root cannot relocate it.

    Only routed modes (project/user) own a root layout; moving the implicit
    global DB would silently point an existing global deployment at a new,
    empty database.
    """
    from headroom.proxy.server import HeadroomProxy, ProxyConfig

    cwd = tmp_path / "checkout"
    cwd.mkdir()
    monkeypatch.setattr(Path, "cwd", lambda: cwd)

    root = tmp_path / "stores"
    proxy = HeadroomProxy(
        ProxyConfig(
            memory_enabled=True,
            memory_storage_mode="global",
            memory_storage_root=str(root),
            memory_db_path="",
            usage_reporting=False,
            rate_limit_enabled=False,
        )
    )

    handler = proxy.memory_handler
    assert handler is not None
    assert Path(handler.config.db_path) == cwd / ".headroom" / "memory.db"
    assert not (root / "memory.db").exists()
