"""`headroom init claude` and Claude Code's Remote Control gate (#4950).

Claude Code 2.1.196+ turns Remote Control off while ``ANTHROPIC_BASE_URL``
names a host other than api.anthropic.com. ``init claude`` writes the proxy
URL into Claude's settings, so it must say so, and it must offer a way to
install the hooks and MCP tools without that routing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from tests.test_cli.test_init_cli import _load_init_module

GATED = (2, 1, 325)
OLD = (2, 1, 100)


@pytest.fixture
def init_env(monkeypatch, tmp_path: Path):
    init_cli, fake_main = _load_init_module(monkeypatch)
    monkeypatch.chdir(tmp_path)
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(init_cli, "_ensure_runtime_manifest", lambda **kwargs: "init-local-demo")
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda scope: None)
    monkeypatch.setattr(init_cli, "_install_headroom_mcp_for_targets", lambda **kwargs: None)
    return init_cli, fake_main, tmp_path / ".claude" / "settings.local.json"


def _set_version(monkeypatch, init_cli, version) -> list[int]:
    calls: list[int] = []

    def fake_detect(claude_bin=None):
        calls.append(1)
        return version

    monkeypatch.setattr(init_cli, "detect_claude_code_version", fake_detect)
    return calls


def test_init_claude_warns_that_routing_disables_remote_control(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)

    result = CliRunner().invoke(fake_main, ["init", "claude"])

    assert result.exit_code == 0, result.output
    assert "Claude Code 2.1.325 disables the /remote-control (/rc) command" in result.output
    assert "headroom init claude --no-routing" in result.output


def test_init_claude_warns_when_version_is_unknown(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, None)

    result = CliRunner().invoke(fake_main, ["init", "claude"])

    assert result.exit_code == 0, result.output
    assert "Claude Code 2.1.196+ disables the /remote-control (/rc) command" in result.output


@pytest.mark.parametrize(
    "auth_env",
    ["ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK"],
)
def test_init_claude_stays_silent_for_auth_without_remote_control(
    init_env, monkeypatch, auth_env
) -> None:
    init_cli, fake_main, _settings = init_env
    monkeypatch.setenv(auth_env, "1")
    calls = _set_version(monkeypatch, init_cli, GATED)

    result = CliRunner().invoke(fake_main, ["init", "claude"])

    assert result.exit_code == 0, result.output
    assert "/remote-control" not in result.output
    assert calls == []  # no `claude --version` subprocess for a warning that cannot fire


def test_init_claude_reads_api_key_from_the_settings_it_writes(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {"ANTHROPIC_API_KEY": "sk-test"}}), encoding="utf-8")
    _set_version(monkeypatch, init_cli, GATED)

    result = CliRunner().invoke(fake_main, ["init", "claude"])

    assert result.exit_code == 0, result.output
    assert "/remote-control" not in result.output


def test_init_claude_stays_silent_before_the_gated_version(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, OLD)

    result = CliRunner().invoke(fake_main, ["init", "claude"])

    assert result.exit_code == 0, result.output
    assert "/remote-control" not in result.output


def test_no_routing_installs_hooks_without_base_url(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    calls = _set_version(monkeypatch, init_cli, GATED)

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    env = payload.get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env
    assert "ENABLE_TOOL_SEARCH" not in env
    assert any(
        "--profile init-local-demo" in hook["command"] and "init hook ensure" in hook["command"]
        for entry in payload["hooks"]["SessionStart"]
        for hook in entry["hooks"]
    )
    assert "/remote-control" not in result.output
    assert "without provider routing" in result.output
    assert calls == []


def test_no_routing_removes_routing_a_previous_init_wrote(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "claude"]).exit_code == 0
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["OTHER"] = "kept"
    settings.write_text(json.dumps(payload), encoding="utf-8")

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert "ANTHROPIC_BASE_URL" not in env
    assert env["OTHER"] == "kept"
    # Left as is: "true" is Claude Code's own behaviour against api.anthropic.com.
    assert env["ENABLE_TOOL_SEARCH"] == "true"


def test_no_routing_keeps_a_base_url_headroom_did_not_write(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "https://gateway.example.com"}}),
        encoding="utf-8",
    )

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "https://gateway.example.com"
