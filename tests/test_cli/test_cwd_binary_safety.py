"""Regression tests: persisted/launched child commands keep cwd off the search path."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main


def _write_exe(path: Path) -> None:
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_require_binary_skips_cwd_and_relative_path(monkeypatch, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_exe(project / "claude")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    real = bindir / "claude"
    _write_exe(real)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(project), str(bindir)]))

    assert wrap_mod._require_binary("claude", install_hint="install claude") == str(real)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_require_binary_refuses_cwd_only_executable(monkeypatch, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_exe(project / "claude")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(project))

    with pytest.raises(click.ClickException, match="not found in PATH"):
        wrap_mod._require_binary("claude", install_hint="install claude")


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_require_binary_refuses_relative_bin_inside_cwd(monkeypatch, tmp_path: Path) -> None:
    project = tmp_path / "project"
    bindir = project / "bin"
    bindir.mkdir(parents=True)
    _write_exe(bindir / "claude")
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", "bin")

    with pytest.raises(click.ClickException, match="not found in PATH"):
        wrap_mod._require_binary("claude", install_hint="install claude")


def test_inject_memory_mcp_config_uses_safe_path(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    config_file = tmp_path / ".codex" / "config.toml"
    config_file.parent.mkdir(parents=True)

    wrap_mod._inject_memory_mcp_config("codex-user")

    import tomllib

    parsed = tomllib.loads(config_file.read_text(encoding="utf-8"))
    args = parsed["mcp_servers"]["headroom_memory"]["args"]
    assert args[:3] == ["-P", "-m", "headroom.memory.mcp_server"]
    assert args[-1] == "codex-user"


def test_wrap_claude_memory_sync_child_uses_safe_path(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HEADROOM_CLAUDE_PROJECT_SETTINGS", raising=False)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([".", "/opt/worktree"]))
    runner = CliRunner()
    completed = SimpleNamespace(returncode=0)
    run_calls: list[list[str]] = []
    run_envs: list[dict[str, str]] = []

    def fake_run(argv, *args, **kwargs):
        run_calls.append(list(argv))
        run_envs.append(dict(kwargs.get("env") or {}))
        return SimpleNamespace(
            returncode=0,
            stdout='{"imported": 0, "exported": 0, "ms": 1}\n',
            stderr="",
        )

    with runner.isolated_filesystem(temp_dir=str(tmp_path)):
        with (
            patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/claude"),
            patch("headroom.cli.wrap._ensure_proxy", return_value=(None, 8787)),
            patch("headroom.cli.wrap._setup_headroom_mcp", return_value=None),
            patch("headroom.cli.wrap._setup_coding_compressor", return_value=None),
            patch("headroom.cli.wrap._write_claude_wrap_base_url", return_value=None),
            patch("headroom.cli.wrap._restore_claude_wrap_base_url"),
            patch("headroom.cli.wrap._write_claude_wrap_tool_search", return_value=None),
            patch("headroom.cli.wrap._restore_claude_wrap_tool_search"),
            patch("headroom.cli.wrap._ensure_claude_wrap_selfheal_hook"),
            patch("headroom.cli.wrap.run", side_effect=fake_run),
            patch("headroom.cli.wrap.subprocess.run", return_value=completed),
        ):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "claude",
                    "--memory",
                    "--no-mcp",
                    "--no-tokensave",
                    "--no-serena",
                ],
            )

    assert result.exit_code == 0, result.output
    sync_argv = next(argv for argv in run_calls if "headroom.memory.sync" in argv)
    assert sync_argv[:4] == [sys.executable, "-P", "-m", "headroom.memory.sync"]
    assert sync_argv[sync_argv.index("--agent") + 1] == "claude"
    sync_env = run_envs[run_calls.index(sync_argv)]
    assert sync_env["PYTHONPATH"] == "/opt/worktree"
