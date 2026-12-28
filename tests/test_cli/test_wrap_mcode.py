from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from headroom.cli.wrap import unwrap, wrap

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


def test_wrap_mcode_prepare_only_adds_provider_and_hooks(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    assert result.exit_code == 0
    config = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert "minimax-headroom" in config
    assert "baseURL: http://127.0.0.1:8787/v1" in config
    hooks = json.loads((tmp_path / "hooks.json").read_text(encoding="utf-8"))
    assert "SessionStart" in hooks["hooks"]


def test_wrap_mcode_no_hooks_skips_hook_install(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    result = CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787", "--no-hooks"])
    assert result.exit_code == 0
    assert not (tmp_path / "hooks.json").exists()


def test_unwrap_mcode_restores_the_config(tmp_path: Path, monkeypatch) -> None:
    _prepare(tmp_path, monkeypatch)
    CliRunner().invoke(wrap, ["mcode", "--prepare-only", "--port", "8787"])
    result = CliRunner().invoke(unwrap, ["mcode"])
    assert result.exit_code == 0
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == CONFIG
    hooks = json.loads((tmp_path / "hooks.json").read_text(encoding="utf-8"))
    assert "SessionStart" not in hooks["hooks"]
