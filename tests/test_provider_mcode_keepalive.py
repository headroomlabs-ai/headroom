from __future__ import annotations

import logging
from pathlib import Path

import pytest
from click.testing import CliRunner

from headroom.cli import init as init_mod
from headroom.cli.main import main
from headroom.providers.mcode import keepalive
from headroom.providers.mcode.hooks import KEEP_ALIVE_COMMAND
from headroom.providers.mcode.state import write_mcode_state

PORT = 8899
UPSTREAM = "https://upstream.example"


def _write_state(tmp_path: Path, *, port: int = PORT, upstream: str = UPSTREAM) -> Path:
    return write_mcode_state(
        port=port,
        upstream=upstream,
        provider="minimax",
        data_dir=tmp_path,
    )


def _capture_spawns(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], Path]]:
    """Record every spawn instead of starting a real proxy."""
    spawned: list[tuple[list[str], Path]] = []

    def _fake_spawn(command: list[str], log_path: Path) -> None:
        spawned.append((command, log_path))

    monkeypatch.setattr(keepalive, "_spawn_detached_proxy", _fake_spawn)
    return spawned


def test_without_state_nothing_is_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy() is False
    assert spawned == []


def test_live_proxy_is_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: True)
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy() is True
    assert spawned == []


def test_foreign_listener_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: False)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: True)
    spawned = _capture_spawns(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="headroom.providers.mcode.keepalive"):
        assert keepalive.ensure_mcode_proxy() is False
    assert spawned == []
    assert "not a Headroom proxy" in caplog.text


def test_missing_proxy_is_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    answers = iter([False, True])
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: next(answers, True))
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy(timeout_seconds=1.0) is True
    assert len(spawned) == 1
    command, log_path = spawned[0]
    assert command[-5:] == [
        "proxy",
        "--port",
        str(PORT),
        "--anthropic-api-url",
        UPSTREAM,
    ]
    assert log_path == tmp_path / keepalive.PROXY_LOG_FILENAME


def test_spawn_failure_returns_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: False)

    def _boom(command: list[str], log_path: Path) -> None:
        raise OSError("cannot spawn the proxy")

    monkeypatch.setattr(keepalive, "_spawn_detached_proxy", _boom)
    assert keepalive.ensure_mcode_proxy(timeout_seconds=0.1) is False


def test_proxy_that_never_becomes_ready_returns_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: False)
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy(timeout_seconds=0.05) is False
    assert len(spawned) == 1


def test_hook_ensure_agent_mcode_reaches_the_keep_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    # No deployment manifest on this machine: the hook must not start one.
    monkeypatch.setattr(init_mod, "load_manifest", lambda profile: None)
    calls: list[bool] = []

    def _fake_ensure(data_dir: Path | None = None, *, timeout_seconds: float = 8.0) -> bool:
        calls.append(True)
        return True

    monkeypatch.setattr(keepalive, "ensure_mcode_proxy", _fake_ensure)
    result = CliRunner().invoke(main, ["init", "hook", "ensure", "--agent", "mcode"])
    assert result.exit_code == 0, result.output
    assert calls == [True]
    assert result.output.strip() == ""


def test_keep_alive_command_targets_the_mcode_agent() -> None:
    assert "headroom" in KEEP_ALIVE_COMMAND
    assert "--agent mcode" in KEEP_ALIVE_COMMAND
