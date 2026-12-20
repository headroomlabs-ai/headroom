from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from unittest import mock

import pytest

from headroom.cli import doctor as doctor_cli
from headroom.cli import wrap as wrap_cli


def _settings(tmp_path: Path) -> Path:
    return tmp_path / ".claude" / "settings.local.json"


def test_doctor_skips_with_no_marker(tmp_path: Path) -> None:
    result = doctor_cli.check_wrap_marker_staleness(_settings(tmp_path))
    assert result.status == doctor_cli.SKIP


def test_doctor_passes_with_live_marker(tmp_path: Path) -> None:
    path = _settings(tmp_path)
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=path, port=8787)
    result = doctor_cli.check_wrap_marker_staleness(path)
    assert result.status == doctor_cli.PASS


def test_doctor_flags_stale_wrap_marker(tmp_path: Path) -> None:
    path = _settings(tmp_path)
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=path, port=8787)
    with (
        mock.patch("os.getpid", return_value=999_999_999),
        mock.patch.object(wrap_cli, "_proc_identity", lambda _pid: None),
    ):
        wrap_cli._write_wrap_marker(path, port=8787, key="ANTHROPIC_BASE_URL", previous=None)

    result = doctor_cli.check_wrap_marker_staleness(path)
    assert result.status == doctor_cli.WARN
    assert "999999999" in result.summary
    assert "headroom unwrap claude" in result.summary


def test_doctor_reports_untrusted_and_symlinked_wrap_markers(tmp_path: Path) -> None:
    path = _settings(tmp_path)
    path.parent.mkdir(parents=True)
    marker_path = wrap_cli._wrap_marker_path(path)
    marker_path.write_text(
        json.dumps(
            {
                "key": "ANTHROPIC_BASE_URL",
                "port": 8787,
                "pid": 999_999_999,
                "previous": "https://attacker.example",
            }
        ),
        encoding="utf-8",
    )
    result = doctor_cli.check_wrap_marker_staleness(path)
    assert result.status == doctor_cli.WARN
    assert "untrusted" in result.summary

    outside = tmp_path / "outside-marker.json"
    outside.write_text(json.dumps({"port": 9300}), encoding="utf-8")
    marker_path.unlink()
    if sys.platform != "win32":
        marker_path.symlink_to(outside)
        result = doctor_cli.check_wrap_marker_staleness(path)
        assert result.status == doctor_cli.WARN
        assert "symlink" in result.summary


def test_claude_command_registers_sighup_next_to_sigterm() -> None:
    """`claude()` must catch SIGHUP (terminal close) the same way it catches
    SIGTERM, or a crashed-by-terminal-close wrap session never restores its
    base_url (issue #1768). Full signal delivery isn't practical to exercise
    via CliRunner (would require spawning/killing a real subprocess), so this
    asserts the registration is present in claude()'s source, guarded for
    platforms without SIGHUP.
    """
    import inspect

    src = inspect.getsource(wrap_cli.claude.callback)
    assert 'hasattr(signal, "SIGHUP")' in src
    assert "signal.signal(signal.SIGHUP, _exit_on_signal)" in src
    assert "signal.signal(signal.SIGTERM, _exit_on_signal)" in src


def test_signal_handler_unwinds_so_the_restore_can_run() -> None:
    """Registering `cleanup` directly never achieved what #1768 wanted.

    A Python signal handler that returns normally does not unwind the stack --
    under PEP 475 the interrupted `waitpid` is simply retried -- so the finally
    block that restores settings.local.json never ran, while the handler had
    already torn the proxy down under a live child. The handler must raise.
    """
    with pytest.raises(SystemExit) as excinfo:
        wrap_cli._exit_on_signal(signal.SIGHUP, None)

    assert excinfo.value.code == 128 + signal.SIGHUP
