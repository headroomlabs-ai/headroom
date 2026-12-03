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
