from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from headroom.cli.wrap import unwrap, wrap
from headroom.providers.mcode.state import read_mcode_state

CONFIG = """\
logLevel: info
provider:
  minimax:
    name: MiniMax
    npm: '@ai-sdk/anthropic'
    options:
      apiKey: sk-test
      baseURL: https://agent.minimaxi.com/mavis/api/v1/llm/v1
    models:
      MiniMax-M3:
        name: M3
defaultModel: minimax/MiniMax-M3
"""


def _prepare(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(tmp_path))
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")


def test_wrap_mcode_dry_run_shows_provider_block(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--dry-run", "--port", "8787"])
    assert result.exit_code == 0
    assert "minimax-headroom" in result.output
    assert "http://127.0.0.1:8787/v1" in result.output
    # A dry run must not touch the configuration.
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == CONFIG


def test_wrap_mcode_dry_run_masks_the_api_key(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--dry-run", "--port", "8787"])
    assert result.exit_code == 0
    assert "sk-test" not in result.output
    assert "apiKey: ***redacted***" in result.output


def test_wrap_mcode_prepare_only_adds_provider_and_hooks(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert result.exit_code == 0
    config = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "minimax-headroom" in config
    assert "baseURL: http://127.0.0.1:8787/v1" in config
    hooks = json.loads((tmp_path / "hooks.json").read_text(encoding="utf-8"))
    assert "SessionStart" in hooks["hooks"]


def test_wrap_mcode_records_the_proxy_state(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert result.exit_code == 0
    state = read_mcode_state(tmp_path)
    assert state is not None
    assert state.port == 8787
    assert state.upstream == "https://agent.minimaxi.com/mavis/api/v1/llm"
    assert state.provider == "minimax"


def test_wrap_mcode_records_the_requested_features(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787", "--memory"])
    assert result.exit_code == 0
    state = read_mcode_state(tmp_path)
    assert state is not None
    assert state.memory is True
    assert state.learn is False


def test_wrap_mcode_records_the_features_of_the_running_proxy(tmp_path: Path, monkeypatch) -> None:
    # With --no-proxy the listener keeps its own settings, so the restart
    # has to reproduce the proxy it replaces, not the command line.
    _prepare(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "headroom.cli.wrap._query_proxy_health",
        lambda port: {"config": {"memory": False, "learn": True}},
    )
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787", "--memory"])
    assert result.exit_code == 0
    state = read_mcode_state(tmp_path)
    assert state is not None
    assert state.memory is False
    assert state.learn is True


def test_wrap_mcode_records_the_launch_directory(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert result.exit_code == 0
    state = read_mcode_state(tmp_path)
    assert state is not None
    assert state.cwd == str(Path.cwd())


def test_wrap_mcode_no_hooks_skips_hook_install(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787", "--no-hooks"])
    assert result.exit_code == 0
    assert not (tmp_path / "hooks.json").exists()


def test_wrap_mcode_no_proxy_requires_a_headroom_proxy(tmp_path: Path, monkeypatch) -> None:
    # The MCode provider carries the API key, so an unverified listener on
    # the port must never be pointed at.
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787", "--no-proxy"])
    assert result.exit_code != 0
    assert "requires a Headroom proxy" in result.output
    assert "minimax-headroom" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")


def test_unwrap_mcode_restores_the_config(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    result = CliRunner().invoke(unwrap, ["mcode"])
    assert result.exit_code == 0
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == CONFIG
    hooks = json.loads((tmp_path / "hooks.json").read_text(encoding="utf-8"))
    assert "SessionStart" not in hooks["hooks"]


def test_wrap_mcode_changes_nothing_when_the_hooks_file_is_broken(
    tmp_path: Path, monkeypatch
) -> None:
    # The provider and the restart state must not be written when the hooks
    # file is rejected: the proxy the provider points at would be stopped
    # again right away.
    _prepare(tmp_path, monkeypatch)
    (tmp_path / "hooks.json").write_text("{broken", encoding="utf-8")
    before = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert result.exit_code != 0
    assert "not valid JSON" in result.output
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == before
    assert read_mcode_state(tmp_path) is None
    assert (tmp_path / "hooks.json").read_text(encoding="utf-8") == "{broken"


def test_unwrap_mcode_refuses_to_overwrite_a_malformed_hooks_file(
    tmp_path: Path, monkeypatch
) -> None:
    _prepare(tmp_path, monkeypatch)
    CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    (tmp_path / "hooks.json").write_text("{broken", encoding="utf-8")
    result = CliRunner().invoke(unwrap, ["mcode"])
    assert result.exit_code != 0
    assert "not valid JSON" in result.output
    assert (tmp_path / "hooks.json").read_text(encoding="utf-8") == "{broken"


def test_wrap_mcode_reports_a_disabled_hooks_file(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    (tmp_path / "hooks.json").write_text(
        json.dumps({"enabled": False, "hooks": {}}),
        encoding="utf-8",
    )
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert result.exit_code == 0
    assert "hooks file is disabled" in result.output
    data = json.loads((tmp_path / "hooks.json").read_text(encoding="utf-8"))
    assert data["enabled"] is False


def test_unwrap_mcode_stops_the_hook_started_proxy(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    monkeypatch.setattr("headroom.cli.wrap._stop_mcode_proxy", lambda: True)
    result = CliRunner().invoke(unwrap, ["mcode"])
    assert result.exit_code == 0
    assert "Stopped the Headroom proxy" in result.output


def test_unwrap_mcode_removes_the_proxy_state(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert read_mcode_state(tmp_path) is not None
    result = CliRunner().invoke(unwrap, ["mcode"])
    assert result.exit_code == 0
    assert read_mcode_state(tmp_path) is None
