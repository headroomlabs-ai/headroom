from __future__ import annotations

import logging
from pathlib import Path

import pytest
from click.testing import CliRunner

from headroom.cli import init as init_mod
from headroom.cli.main import main
from headroom.providers.mcode import keepalive
from headroom.providers.mcode.hooks import KEEP_ALIVE_COMMAND
from headroom.providers.mcode.state import read_mcode_state, write_mcode_state

PORT = 8899
UPSTREAM = "https://upstream.example"


def _write_state(
    tmp_path: Path,
    *,
    port: int = PORT,
    upstream: str = UPSTREAM,
    memory: bool = False,
    learn: bool = False,
    pid: int | None = None,
    cwd: str = "",
) -> Path:
    return write_mcode_state(
        port=port,
        upstream=upstream,
        provider="minimax",
        memory=memory,
        learn=learn,
        pid=pid,
        cwd=cwd,
        data_dir=tmp_path,
    )


def _capture_spawns(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], Path, str | None]]:
    """Record every spawn instead of starting a real proxy."""
    spawned: list[tuple[list[str], Path, str | None]] = []

    def _fake_spawn(command: list[str], log_path: Path, cwd: str | None = None) -> int:
        spawned.append((command, log_path, cwd))
        return 4242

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
    command, log_path, _cwd = spawned[0]
    assert command[-5:] == [
        "proxy",
        "--port",
        str(PORT),
        "--anthropic-api-url",
        UPSTREAM,
    ]
    assert log_path == tmp_path / keepalive.PROXY_LOG_FILENAME


def test_restart_keeps_the_requested_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A proxy restarted by the hook must behave like the one it replaces.
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path, memory=True, learn=True)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    answers = iter([False, True])
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: next(answers, True))
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy(timeout_seconds=1.0) is True
    command = spawned[0][0]
    assert "--memory" in command
    assert "--learn" in command


def test_managed_deployment_is_restarted_instead_of_a_standalone_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A standalone proxy on the port of a managed deployment would squat it
    # and keep that deployment from binding again.
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: False)
    monkeypatch.setattr(keepalive, "_managed_profile", lambda port: "default")
    ensured: list[str] = []
    monkeypatch.setattr(keepalive, "_ensure_managed_profile", ensured.append)
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy(timeout_seconds=0.1) is False
    assert ensured == ["default"]
    assert spawned == []


def test_started_proxy_pid_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    answers = iter([False, True])
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: next(answers, True))
    monkeypatch.setattr(
        keepalive, "_spawn_detached_proxy", lambda command, log_path, cwd=None: 4242
    )
    assert keepalive.ensure_mcode_proxy(timeout_seconds=1.0) is True
    state = read_mcode_state(tmp_path)
    assert state is not None
    assert state.pid == 4242


def test_restart_runs_in_the_recorded_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The proxy resolves its memory database under its working directory, so
    # the replacement has to run where the original ran.
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path, cwd=str(tmp_path))
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    answers = iter([False, True])
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: next(answers, True))
    spawned = _capture_spawns(monkeypatch)
    assert keepalive.ensure_mcode_proxy(timeout_seconds=1.0) is True
    assert spawned[0][2] == str(tmp_path)


def test_restart_starts_in_the_current_directory_when_the_recorded_one_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # A directory that is gone must not keep the proxy from starting.
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path, memory=True, cwd=str(tmp_path / "moved-away"))
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    answers = iter([False, True])
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: next(answers, True))
    spawned = _capture_spawns(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="headroom.providers.mcode.keepalive"):
        assert keepalive.ensure_mcode_proxy(timeout_seconds=1.0) is True
    assert spawned[0][2] is None
    assert "is gone" in caplog.text


def test_spawn_failure_returns_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    monkeypatch.setattr(keepalive, "_port_has_listener", lambda port: False)
    monkeypatch.setattr(keepalive, "_is_headroom_proxy", lambda port: False)

    def _boom(command: list[str], log_path: Path, cwd: str | None = None) -> int:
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


def test_stop_mcode_proxy_stops_the_recorded_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path, pid=4242)
    monkeypatch.setattr(keepalive, "pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.cli.wrap._is_headroom_proxy_pid", lambda pid, port: True)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "headroom.cli.wrap._kill_proxy_by_pid",
        lambda pid, port: bool(killed.append((pid, port))) or True,
    )
    assert keepalive.stop_mcode_proxy(tmp_path) is True
    assert killed == [(4242, PORT)]


def test_stop_mcode_proxy_refuses_a_process_that_does_not_own_the_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A recycled process id must never make the uninstall kill something else.
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path, pid=4242)
    monkeypatch.setattr(keepalive, "pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.cli.wrap._is_headroom_proxy_pid", lambda pid, port: False)
    assert keepalive.stop_mcode_proxy(tmp_path) is False


def test_stop_mcode_proxy_leaves_a_foreign_process_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path, pid=4242)
    monkeypatch.setattr(keepalive, "pid_alive", lambda pid: False)
    assert keepalive.stop_mcode_proxy(tmp_path) is False


def test_stop_mcode_proxy_without_a_recorded_process_is_a_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    _write_state(tmp_path)
    assert keepalive.stop_mcode_proxy(tmp_path) is False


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
