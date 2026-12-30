from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom import paths
from headroom.cli import init as init_cli
from headroom.cli import wrap as wrap_cli
from headroom.cli.main import main
from headroom.providers.claude.vscode import configure_vscode_claude_settings


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _no_persistent_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)


def test_remove_claude_managed_hooks_preserves_unrelated_hooks(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "model": "opus",
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": (
                                        "headroom init hook ensure --marker headroom-init-claude"
                                    ),
                                },
                                {"type": "command", "command": "echo keep"},
                            ],
                        }
                    ],
                    "SessionStart": [
                        {"matcher": "startup", "hooks": [{"type": "command", "command": "keep"}]}
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert wrap_cli._remove_claude_managed_hooks(settings) is True

    payload = json.loads(settings.read_text(encoding="utf-8"))
    pre_tool_hooks = payload["hooks"]["PreToolUse"][0]["hooks"]
    assert pre_tool_hooks == [{"type": "command", "command": "echo keep"}]
    assert payload["hooks"]["SessionStart"][0]["hooks"][0]["command"] == "keep"


def test_unwrap_claude_removes_mcp_purges_retired_hook_and_stops_proxy(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    bin_dir = paths.bin_dir()
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    hooks_dir = claude_dir / "hooks"
    hooks_dir.mkdir()
    hook_script = hooks_dir / "rtk-rewrite.sh"
    hook_script.write_text(f'#!/bin/sh\nexec {bin_dir / "rtk"} "$@"\n', encoding="utf-8")
    settings = claude_dir / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [{"type": "command", "command": str(hook_script)}],
                        }
                    ]
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stopped: list[int] = []
    unregistered: list[str] = []

    class Registrar:
        name = "claude"

        def detect(self) -> bool:
            return True

        def unregister_server(self, server_name: str) -> bool:
            unregistered.append(server_name)
            return True

        def get_server(self, server_name: str):
            return None

    with (
        patch("headroom.mcp_registry.ClaudeRegistrar", return_value=Registrar()),
        patch(
            "headroom.cli.wrap._stop_local_proxy_for_unwrap",
            side_effect=lambda port: stopped.append(port) or "stopped",
        ),
    ):
        result = runner.invoke(main, ["unwrap", "claude", "--port", "9999"])

    assert result.exit_code == 0, result.output
    assert unregistered == ["headroom", "codebase-memory-mcp"]
    assert stopped == [9999]
    assert "Stopped local Headroom proxy on port 9999" in result.output
    # The leftover retired context-tool hook is purged end-to-end by unwrap
    # (via purge_context_tool_artifacts), leaving no hooks behind.
    assert "hooks" not in json.loads(settings.read_text(encoding="utf-8"))


def test_unwrap_claude_preserves_user_managed_serena(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / ".headroom"))
    unregistered: list[str] = []

    class Registrar:
        name = "claude"

        def detect(self) -> bool:
            return True

        def unregister_server(self, server_name: str) -> bool:
            unregistered.append(server_name)
            return True

        def get_server(self, server_name: str):
            if server_name == "serena":
                from headroom.mcp_registry.base import ServerSpec

                return ServerSpec(name="serena", command="/usr/local/bin/custom-serena")
            return None

    with (
        patch("headroom.mcp_registry.ClaudeRegistrar", return_value=Registrar()),
        patch("headroom.cli.wrap._remove_claude_managed_hooks", return_value=False),
        patch("headroom.cli.wrap._stop_local_proxy_for_unwrap"),
    ):
        result = runner.invoke(main, ["unwrap", "claude"])

    assert result.exit_code == 0, result.output
    assert unregistered == ["headroom", "codebase-memory-mcp"]


def test_unwrap_claude_removes_headroom_installed_serena(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / ".headroom"))

    from headroom.mcp_registry import build_serena_spec
    from headroom.mcp_registry.ledger import record_install

    serena_spec = build_serena_spec("claude-code")
    record_install("claude", serena_spec)
    unregistered: list[str] = []

    class Registrar:
        name = "claude"

        def detect(self) -> bool:
            return True

        def unregister_server(self, server_name: str) -> bool:
            unregistered.append(server_name)
            return True

        def get_server(self, server_name: str):
            if server_name == "serena":
                return serena_spec
            return None

    with (
        patch("headroom.mcp_registry.ClaudeRegistrar", return_value=Registrar()),
        patch("headroom.cli.wrap._remove_claude_managed_hooks", return_value=False),
        patch("headroom.cli.wrap._stop_local_proxy_for_unwrap"),
    ):
        result = runner.invoke(main, ["unwrap", "claude"])

    assert result.exit_code == 0, result.output
    assert unregistered == ["headroom", "codebase-memory-mcp", "serena"]
    assert "Removed Headroom-installed Serena MCP server" in result.output


def test_unwrap_claude_removes_project_scoped_serena(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Unwrap must find the Serena entry wherever wrap put it (#2787).

    Wrap now registers Serena under ``projects[<cwd>].mcpServers`` rather than
    the machine-wide map, so this runs against a real registrar and real config
    JSON — a fake registrar would not catch a scope mismatch between the two.
    """
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / ".headroom"))

    from headroom.mcp_registry import build_serena_spec
    from headroom.mcp_registry.claude import ClaudeRegistrar
    from headroom.mcp_registry.ledger import record_install

    project = tmp_path / "proj"
    project.mkdir()
    monkeypatch.chdir(project)

    serena_spec = build_serena_spec("claude-code")
    registrar = ClaudeRegistrar(
        claude_cli=None, home_dir=tmp_path, scope="local", project_dir=project
    )
    record_install(
        "claude",
        serena_spec,
        ownership_key=registrar.ownership_key("serena", scope="local"),
    )
    (tmp_path / ".claude.json").write_text(
        json.dumps(
            {
                "projects": {
                    project.as_posix(): {
                        "mcpServers": {
                            "serena": {
                                "command": serena_spec.command,
                                "args": list(serena_spec.args),
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with (
        patch("headroom.mcp_registry.ClaudeRegistrar", return_value=registrar),
        patch("headroom.cli.wrap._remove_claude_managed_hooks", return_value=False),
        patch("headroom.cli.wrap._stop_local_proxy_for_unwrap"),
    ):
        result = runner.invoke(main, ["unwrap", "claude"])

    assert result.exit_code == 0, result.output
    assert "Removed Headroom-installed Serena MCP server" in result.output
    config = json.loads((tmp_path / ".claude.json").read_text(encoding="utf-8"))
    assert config["projects"][project.as_posix()]["mcpServers"] == {}


def test_unwrap_claude_keep_flags_skip_cleanup(
    runner: CliRunner,
) -> None:
    with (
        patch("headroom.mcp_registry.ClaudeRegistrar") as registrar,
        patch("headroom.cli.wrap._remove_claude_managed_hooks", return_value=False),
        patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_proxy,
    ):
        result = runner.invoke(
            main,
            ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"],
        )

    assert result.exit_code == 0, result.output
    registrar.assert_not_called()
    stop_proxy.assert_not_called()


def test_unwrap_claude_restores_all_base_url_modes(runner: CliRunner) -> None:
    restore_calls: list[dict[str, object]] = []

    def restore_base_url(previous: str | None, **kwargs: object) -> None:
        restore_calls.append({"previous": previous, **kwargs})

    with patch("headroom.cli.wrap._restore_claude_wrap_base_url", side_effect=restore_base_url):
        result = runner.invoke(
            main,
            ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"],
        )

    assert result.exit_code == 0, result.output
    settings_path = Path.cwd() / ".claude" / "settings.local.json"
    assert restore_calls == [
        {
            "previous": None,
            "foundry_mode": False,
            "vertex_mode": False,
            "settings_path": settings_path,
            # unwrap is the user asking for their settings back, so it drops
            # every wrap session's ownership claim instead of deferring to a
            # live sibling and silently doing nothing (#3205).
            "force": True,
        },
        {
            "previous": None,
            "foundry_mode": True,
            "vertex_mode": False,
            "settings_path": settings_path,
            "force": True,
        },
        {
            "previous": None,
            "foundry_mode": False,
            "vertex_mode": True,
            "settings_path": settings_path,
            "force": True,
        },
    ]


def test_unwrap_claude_stops_claude_owned_persistent_deployment(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Manifest:
        profile = "unwrap-2340"
        targets = ["claude"]
        tool_envs = {"claude": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}}
        mutations: list[object] = []
        supervisor_kind = "service"

    stopped: list[str] = []
    deactivated: list[str] = []

    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: Manifest())
    monkeypatch.setattr(
        "headroom.cli.install._deactivate_deployment_mutations",
        lambda manifest: deactivated.append(manifest.profile),
    )
    monkeypatch.setattr(
        "headroom.cli.install._stop_deployment",
        lambda manifest: stopped.append(manifest.profile),
    )

    with (
        patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_local,
    ):
        result = runner.invoke(
            main,
            ["unwrap", "claude", "--keep-mcp", "--port", "8787"],
        )

    assert result.exit_code == 0, result.output
    stop_local.assert_not_called()
    assert deactivated == ["unwrap-2340"]
    assert stopped == ["unwrap-2340"]
    assert "Stopped Claude-owned persistent deployment 'unwrap-2340' on port 8787." in result.output
    assert "Claude is no longer durably wrapped by Headroom." in result.output


def test_unwrap_claude_reports_ambiguous_same_port_persistent_deployment(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Manifest:
        profile = "shared-proxy"
        targets = ["codex"]
        tool_envs = {"codex": {"OPENAI_BASE_URL": "http://127.0.0.1:8787"}}
        mutations: list[object] = []
        supervisor_kind = "service"

    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: Manifest())

    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap") as stop_local:
        result = runner.invoke(
            main,
            ["unwrap", "claude", "--keep-mcp", "--port", "8787"],
        )

    assert result.exit_code == 0, result.output
    stop_local.assert_not_called()
    assert "same-port persistent deployment 'shared-proxy' still owns port 8787" in result.output
    assert "headroom install stop --profile shared-proxy" in result.output
    assert "Claude is no longer durably wrapped by Headroom." not in result.output


def test_unwrap_claude_warns_about_same_port_inherited_env(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8787")

    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(
            main,
            ["unwrap", "claude", "--keep-mcp", "--port", "8787"],
        )

    assert result.exit_code == 0, result.output
    assert "current shell still exports ANTHROPIC_BASE_URL for port 8787" in result.output
    assert "Claude is no longer durably wrapped by Headroom." not in result.output


def test_unwrap_claude_ignores_malformed_inherited_env_port(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:notaport")

    with patch("headroom.cli.wrap._stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(
            main,
            ["unwrap", "claude", "--keep-mcp", "--port", "8787"],
        )

    assert result.exit_code == 0, result.output
    assert "current shell still exports ANTHROPIC_BASE_URL" not in result.output
    assert "Claude is no longer durably wrapped by Headroom." in result.output


def test_remove_claude_managed_hooks_removes_init_hooks_and_env(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "model": "opus",
                "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "FOO": "bar"},
                "hooks": {
                    "SessionStart": [
                        {
                            "matcher": "startup|resume",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": (
                                        "/home/u/.local/bin/headroom init hook ensure "
                                        "--profile init-user --marker headroom-init-claude"
                                    ),
                                    "timeout": 15,
                                }
                            ],
                        }
                    ],
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "headroom init hook ensure --marker headroom-init-claude",
                                },
                                {"type": "command", "command": "echo keep-me"},
                            ],
                        }
                    ],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert wrap_cli._remove_claude_managed_hooks(settings) is True

    payload = json.loads(settings.read_text(encoding="utf-8"))
    # ANTHROPIC_BASE_URL stripped; unrelated env var preserved
    assert payload.get("env") == {"FOO": "bar"}
    # SessionStart removed entirely (its only hook was the init marker)
    assert "SessionStart" not in payload.get("hooks", {})
    # PreToolUse: init-marker hook gone, unrelated hook kept
    assert payload["hooks"]["PreToolUse"][0]["hooks"] == [
        {"type": "command", "command": "echo keep-me"}
    ]
    assert payload["model"] == "opus"


def test_remove_claude_managed_hooks_strips_env_without_hooks(tmp_path: Path) -> None:
    # Regression: unwrap previously returned early when no hooks existed,
    # leaving init's ANTHROPIC_BASE_URL behind in settings.json.
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}}) + "\n",
        encoding="utf-8",
    )

    assert wrap_cli._remove_claude_managed_hooks(settings) is True

    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "env" not in payload  # emptied env dict is dropped


def test_remove_claude_managed_hooks_noop_when_nothing_managed(tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    original = {
        "model": "opus",
        "env": {"FOO": "bar"},
        "hooks": {
            "PreToolUse": [
                {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo hi"}]}
            ]
        },
    }
    settings.write_text(json.dumps(original) + "\n", encoding="utf-8")

    assert wrap_cli._remove_claude_managed_hooks(settings) is False
    # nothing managed -> file untouched
    assert json.loads(settings.read_text(encoding="utf-8")) == original


def test_remove_claude_managed_hooks_strips_enable_tool_search(tmp_path: Path) -> None:
    # unwrap must remove BOTH env vars init writes (ANTHROPIC_BASE_URL +
    # ENABLE_TOOL_SEARCH, GH #746), leaving user-set vars intact.
    settings = tmp_path / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "env": {
                    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8787",
                    "ENABLE_TOOL_SEARCH": "true",
                    "KEEP": "1",
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )

    assert wrap_cli._remove_claude_managed_hooks(settings) is True

    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload["env"] == {"KEEP": "1"}


@pytest.mark.parametrize("user_url", ["https://gateway.example/v1?key=hidden", None])
def test_unwrap_claude_removes_only_headrooms_user_level_route(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    user_url: str | None,
) -> None:
    settings = tmp_path / "home" / ".claude" / "settings.json"
    settings.parent.mkdir(parents=True)
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)
    if user_url is not None:
        payload = json.loads(settings.read_text(encoding="utf-8"))
        payload["env"] = {"ANTHROPIC_BASE_URL": user_url, "ENABLE_TOOL_SEARCH": "false"}
        settings.write_text(json.dumps(payload), encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    remaining = json.loads(settings.read_text(encoding="utf-8"))
    if user_url is None:
        assert remaining == {}
        assert "Kept ANTHROPIC_BASE_URL" not in result.output
    else:
        assert remaining == {"env": {"ANTHROPIC_BASE_URL": user_url, "ENABLE_TOOL_SEARCH": "false"}}
        assert "Kept ANTHROPIC_BASE_URL=https://gateway.example in" in result.output
        assert "hidden" not in result.output


def test_unwrap_claude_then_vscode_then_claude_leaves_no_headroom_route(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The order the "Kept" message gives must not leave init's route behind."""
    settings = tmp_path / "home" / ".claude" / "settings.json"
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)
    configure_vscode_claude_settings(settings, "http://127.0.0.1:8787/p/repo")
    unwrap_claude = ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"]

    first = runner.invoke(main, unwrap_claude)
    assert first.exit_code == 0, first.output
    assert "headroom unwrap vscode-claude`, then `headroom unwrap claude` again" in first.output
    for command in (["unwrap", "vscode-claude"], unwrap_claude):
        result = runner.invoke(main, command)
        assert result.exit_code == 0, result.output

    assert "env" not in json.loads(settings.read_text(encoding="utf-8"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_unwrap_claude_recognises_init_route_recorded_through_config_dir_alias(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / ".claude").symlink_to(dotfiles, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(dotfiles))
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    env = json.loads((dotfiles / "settings.json").read_text(encoding="utf-8")).get("env", {})
    assert "ANTHROPIC_BASE_URL" not in env
    records = init_cli._claude_routing_records(init_cli._GLOBAL_PROFILE)
    assert records == {str(dotfiles / "settings.json"): None}


def test_remove_claude_managed_hooks_default_honors_claude_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.cli import init as init_cli

    relocated = tmp_path / "relocated-claude"
    relocated.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(relocated))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    monkeypatch.setattr(init_cli, "resolve_headroom_command", lambda: ["headroom"])
    init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)

    assert wrap_cli._remove_claude_managed_hooks() is True

    payload = json.loads((relocated / "settings.json").read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert "env" not in payload


def test_remove_claude_managed_hooks_preserves_user_gateway_in_relocated_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relocated = tmp_path / "work-profile"
    relocated.mkdir()
    settings = relocated / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "env": {
                    "ANTHROPIC_BASE_URL": "https://gateway.example",
                    "ENABLE_TOOL_SEARCH": "false",
                    "KEEP": "1",
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(relocated))

    assert wrap_cli._remove_claude_managed_hooks() is False

    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload["env"] == {
        "ANTHROPIC_BASE_URL": "https://gateway.example",
        "ENABLE_TOOL_SEARCH": "false",
        "KEEP": "1",
    }


def test_unwrap_claude_uses_recorded_init_port_without_explicit_port(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Seed settings directly instead of invoking `init -g claude` so the test
    # neither depends on `claude` in PATH nor on sys.modules import order.
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    settings = claude_dir / "settings.json"
    from headroom.cli.init import _GLOBAL_PROFILE, _record_claude_routing

    _record_claude_routing(_GLOBAL_PROFILE, settings, "http://127.0.0.1:9200")
    settings.write_text(
        json.dumps(
            {
                "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200"},
                "hooks": {
                    "PreToolUse": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "headroom init hook ensure --marker headroom-init-claude",
                                }
                            ]
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stopped: list[int] = []
    monkeypatch.setattr(
        wrap_cli,
        "_stop_local_proxy_for_unwrap",
        lambda port: stopped.append(port) or "stopped",
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert stopped == [9200]
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert "env" not in payload


def test_unwrap_claude_explicit_stop_port_still_clears_saved_init_route(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    settings = claude_dir / "settings.json"
    from headroom.cli.init import _GLOBAL_PROFILE, _record_claude_routing

    _record_claude_routing(_GLOBAL_PROFILE, settings, "http://127.0.0.1:9200")
    settings.write_text(
        json.dumps(
            {
                "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200"},
                "hooks": {
                    "PreToolUse": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "headroom init hook ensure --marker headroom-init-claude",
                                }
                            ]
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stopped: list[int] = []
    monkeypatch.setattr(
        wrap_cli,
        "_stop_local_proxy_for_unwrap",
        lambda port: stopped.append(port) or "stopped",
    )

    result = runner.invoke(main, ["unwrap", "claude", "--port", "8787", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert stopped == [8787]
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert "env" not in payload


def test_unwrap_claude_ignores_project_scoped_vscode_url_for_stop_port(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    settings = claude_dir / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8788/p/repo"},
                "hooks": {
                    "PreToolUse": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "headroom init hook ensure --marker headroom-init-claude",
                                }
                            ]
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    stopped: list[int] = []
    monkeypatch.setattr(
        wrap_cli,
        "_stop_local_proxy_for_unwrap",
        lambda port: stopped.append(port) or "stopped",
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert stopped == [8787]
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload["env"] == {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8788/p/repo"}


def test_remove_claude_managed_hooks_preserves_preexisting_tool_search_in_relocated_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from headroom.cli import init as init_cli

    relocated = tmp_path / "work-profile"
    relocated.mkdir()
    settings = relocated / "settings.json"
    settings.write_text(
        json.dumps({"env": {"ENABLE_TOOL_SEARCH": "false", "KEEP": "1"}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(relocated))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    monkeypatch.setattr(init_cli, "resolve_headroom_command", lambda: ["headroom"])
    init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)

    assert wrap_cli._remove_claude_managed_hooks() is True

    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert payload["env"] == {"ENABLE_TOOL_SEARCH": "false", "KEEP": "1"}


def test_unwrap_claude_does_not_self_confirm_loopback_gateway_ownership(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A bare loopback URL on a non-default port with init hooks must not prove
    # its own ownership just because unwrap derived that port from it.
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    settings = claude_dir / "settings.json"
    settings.write_text(
        json.dumps(
            {
                "env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:11434", "KEEP": "1"},
                "hooks": {
                    "PreToolUse": [
                        {
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "headroom init hook ensure --marker headroom-init-claude",
                                }
                            ]
                        }
                    ]
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        wrap_cli,
        "_stop_local_proxy_for_unwrap",
        lambda port: "not_running",
    )
    from headroom.cli.init import _GLOBAL_PROFILE, _record_claude_routing

    _record_claude_routing(_GLOBAL_PROFILE, settings, None)
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload["env"] == {
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:11434",
        "KEEP": "1",
    }


@pytest.fixture
def live_init_cli() -> Any:
    """Current ``headroom.cli.init`` module (``test_init_cli`` reloads it in sys.modules)."""
    import importlib

    return importlib.import_module("headroom.cli.init")


def _init_route_settings_json(url: str) -> str:
    return json.dumps(
        {
            "env": {"ANTHROPIC_BASE_URL": url},
            "hooks": {
                "PreToolUse": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": (
                                    "headroom init hook ensure --marker headroom-init-claude"
                                ),
                            }
                        ]
                    }
                ]
            },
        }
    )


@pytest.mark.parametrize("confirmed", [True, False])
def test_unwrap_claude_legacy_9200_after_shared_manifest_moved(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    confirmed: bool,
) -> None:
    from types import SimpleNamespace

    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    settings = claude_dir / "settings.json"
    settings.write_text(_init_route_settings_json("http://127.0.0.1:9200"), encoding="utf-8")
    # Pre-record global init on 9200, then the shared runtime moves to 9300 and
    # routing records exist without recording this file's 9200 URL.
    live_init_cli._record_claude_routing(
        live_init_cli._GLOBAL_PROFILE,
        tmp_path / "other" / "settings.json",
        "http://127.0.0.1:9300",
    )
    manifest = SimpleNamespace(
        port=9300,
        profile=live_init_cli._GLOBAL_PROFILE,
        targets=["claude"],
        tool_envs={},
    )
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [manifest])
    monkeypatch.setattr(live_init_cli, "_load_manifest_quietly", lambda profile: manifest)
    offers: list[str] = []
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda url, path: (offers.append(url), confirmed)[1],
    )

    result = runner.invoke(main, ["unwrap", "claude", "--port", "9200", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert offers == ["http://127.0.0.1:9200"]
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    if confirmed:
        assert "env" not in payload
    else:
        assert payload["env"] == {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200"}
        assert "interactive terminal to confirm removal" in result.output


def test_unwrap_claude_never_offers_gateway_url_for_confirmation(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir()
    settings = claude_dir / "settings.json"
    settings.write_text(_init_route_settings_json("http://127.0.0.1:11434/v1"), encoding="utf-8")
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, None)
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])
    offers: list[str] = []
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda url, path: (offers.append(url), True)[1],
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert offers == []
    assert "interactive terminal to confirm removal" not in result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert payload["env"] == {"ANTHROPIC_BASE_URL": "http://127.0.0.1:11434/v1"}


def test_remove_claude_managed_hooks_guards_explicit_project_path_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    project_claude = tmp_path / "project" / ".claude"
    project_claude.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text('{"env": {"KEEP": "1"}}', encoding="utf-8")
    link = project_claude / "settings.json"
    link.symlink_to(outside)
    monkeypatch.setattr(live_init_cli, "_claude_routing_records", lambda profile: None)
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])

    assert wrap_cli._remove_claude_managed_hooks(link) is False
    assert json.loads(outside.read_text(encoding="utf-8")) == {"env": {"KEEP": "1"}}
