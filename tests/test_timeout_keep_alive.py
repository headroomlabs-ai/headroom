"""Tests for Uvicorn keep-alive timeout configuration (--timeout-keep-alive / HEADROOM_KEEP_ALIVE_TIMEOUT)."""

from __future__ import annotations

import logging
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli import main
from headroom.proxy.server import ProxyConfig, run_server


def _capture_uvicorn_run(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    captured: dict[str, object] = {}

    def fake_uvicorn_run(*args: object, **kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)
    return captured


def test_run_server_passes_default_timeout_keep_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_server() forwards Uvicorn's default timeout_keep_alive=5 when unconfigured."""
    monkeypatch.delenv("HEADROOM_KEEP_ALIVE_TIMEOUT", raising=False)
    captured = _capture_uvicorn_run(monkeypatch)

    run_server(ProxyConfig(), print_banner=False)

    assert captured["timeout_keep_alive"] == 5


def test_run_server_reads_headroom_keep_alive_timeout_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HEADROOM_KEEP_ALIVE_TIMEOUT is forwarded to uvicorn.run()."""
    monkeypatch.setenv("HEADROOM_KEEP_ALIVE_TIMEOUT", "130")
    captured = _capture_uvicorn_run(monkeypatch)

    run_server(ProxyConfig(), print_banner=False)

    assert captured["timeout_keep_alive"] == 130


def test_run_server_explicit_timeout_keep_alive_overrides_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit timeout_keep_alive argument overrides HEADROOM_KEEP_ALIVE_TIMEOUT."""
    monkeypatch.setenv("HEADROOM_KEEP_ALIVE_TIMEOUT", "130")
    captured = _capture_uvicorn_run(monkeypatch)

    run_server(ProxyConfig(), print_banner=False, timeout_keep_alive=150)

    assert captured["timeout_keep_alive"] == 150


@pytest.mark.parametrize("raw_value", ["not-an-int", "-1"])
def test_run_server_invalid_env_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raw_value: str,
) -> None:
    """Invalid HEADROOM_KEEP_ALIVE_TIMEOUT logs a warning and falls back to 5."""
    monkeypatch.setenv("HEADROOM_KEEP_ALIVE_TIMEOUT", raw_value)
    captured = _capture_uvicorn_run(monkeypatch)

    with caplog.at_level(logging.WARNING):
        run_server(ProxyConfig(), print_banner=False)

    assert captured["timeout_keep_alive"] == 5


def test_run_server_rejects_negative_explicit_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative explicit timeout_keep_alive raises ValueError before starting uvicorn."""
    _capture_uvicorn_run(monkeypatch)

    with pytest.raises(ValueError, match="timeout_keep_alive must be >= 0"):
        run_server(ProxyConfig(), print_banner=False, timeout_keep_alive=-1)


def test_cli_proxy_forwards_timeout_keep_alive_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """headroom proxy --timeout-keep-alive forwards timeout_keep_alive to run_server."""
    monkeypatch.delenv("HEADROOM_KEEP_ALIVE_TIMEOUT", raising=False)
    captured: dict[str, object] = {}

    def fake_run_server(config: ProxyConfig, **kwargs: object) -> None:
        captured.update(kwargs)

    with (
        patch("headroom.cli.proxy.ensure_proxy_dependencies"),
        patch("headroom.proxy.server.run_server", fake_run_server),
    ):
        result = CliRunner().invoke(main, ["proxy", "--timeout-keep-alive", "125"])

    assert result.exit_code == 0, result.output
    assert captured["timeout_keep_alive"] == 125


def test_cli_proxy_forwards_timeout_keep_alive_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """HEADROOM_KEEP_ALIVE_TIMEOUT is resolved to uvicorn.run() by `headroom proxy`."""
    monkeypatch.setenv("HEADROOM_KEEP_ALIVE_TIMEOUT", "125")
    captured = _capture_uvicorn_run(monkeypatch)

    with patch("headroom.cli.proxy.ensure_proxy_dependencies"):
        result = CliRunner().invoke(main, ["proxy"])

    assert result.exit_code == 0, result.output
    assert captured["timeout_keep_alive"] == 125


def test_cli_proxy_explicit_five_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit `--timeout-keep-alive 5` overrides a non-default HEADROOM_KEEP_ALIVE_TIMEOUT."""
    monkeypatch.setenv("HEADROOM_KEEP_ALIVE_TIMEOUT", "125")
    captured: dict[str, object] = {}

    def fake_run_server(config: ProxyConfig, **kwargs: object) -> None:
        captured.update(kwargs)

    with (
        patch("headroom.cli.proxy.ensure_proxy_dependencies"),
        patch("headroom.proxy.server.run_server", fake_run_server),
    ):
        result = CliRunner().invoke(main, ["proxy", "--timeout-keep-alive", "5"])

    assert result.exit_code == 0, result.output
    assert captured["timeout_keep_alive"] == 5


@pytest.mark.parametrize("raw_value", ["not-an-int", "-1"])
def test_cli_proxy_invalid_env_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raw_value: str,
) -> None:
    """Invalid HEADROOM_KEEP_ALIVE_TIMEOUT warns and starts `headroom proxy` with 5s."""
    monkeypatch.setenv("HEADROOM_KEEP_ALIVE_TIMEOUT", raw_value)
    captured = _capture_uvicorn_run(monkeypatch)

    with (
        patch("headroom.cli.proxy.ensure_proxy_dependencies"),
        caplog.at_level(logging.WARNING),
    ):
        result = CliRunner().invoke(main, ["proxy"])

    assert result.exit_code == 0, result.output
    assert captured["timeout_keep_alive"] == 5


def test_cli_proxy_rejects_negative_timeout_keep_alive() -> None:
    """headroom proxy --timeout-keep-alive -1 fails Click validation."""
    result = CliRunner().invoke(main, ["proxy", "--timeout-keep-alive", "-1"])
    assert result.exit_code != 0
