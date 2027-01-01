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


@pytest.fixture(autouse=True)
def _installed_uvx(monkeypatch):
    monkeypatch.setattr(
        "headroom.mcp_registry.install.which_outside_cwd", lambda name: Path("/usr/bin/uvx")
    )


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
        json.dumps({"env": {"ENABLE_TOOL_SEARCH": "true", "KEEP": "1"}}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(relocated))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    monkeypatch.setattr(init_cli, "resolve_headroom_command", lambda: ["headroom"])
    init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)

    assert wrap_cli._remove_claude_managed_hooks() is True

    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert payload["env"] == {"ENABLE_TOOL_SEARCH": "true", "KEEP": "1"}
    assert "ANTHROPIC_BASE_URL" not in payload["env"]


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


def _init_route_settings_payload(
    url: str, extra_env: dict[str, str] | None = None
) -> dict[str, Any]:
    return {
        "env": {"ANTHROPIC_BASE_URL": url, **(extra_env or {})},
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


def _init_route_settings_json(url: str) -> str:
    return json.dumps(_init_route_settings_payload(url))


def _make_stdin_interactive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``sys.stdin.isatty()`` true inside and outside ``CliRunner.invoke``."""
    from types import SimpleNamespace

    monkeypatch.setattr("click.testing._NamedTextIOWrapper.isatty", lambda self: True)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))


def _seed_legacy_claude_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    payload: dict[str, Any],
) -> Path:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)
    claude_dir = tmp_path / ".claude"
    claude_dir.mkdir(exist_ok=True)
    settings = claude_dir / "settings.json"
    settings.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])
    monkeypatch.setattr(live_init_cli, "_load_manifest_quietly", lambda profile: None)
    return settings


@pytest.mark.parametrize("confirmed", [True, False])
def test_unwrap_claude_legacy_9200_after_shared_manifest_moved(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    confirmed: bool,
) -> None:
    from types import SimpleNamespace

    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload("http://127.0.0.1:9200")
    )
    # Records exist (for another file), but not for this legacy 9200 install.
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

    stopped: list[int] = []
    monkeypatch.setattr(
        wrap_cli, "_stop_local_proxy_for_unwrap", lambda p: stopped.append(p) or "stopped"
    )
    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert offers == []
    assert stopped == []
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "hooks" not in payload
    assert payload["env"] == {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200"}
    assert "interactive terminal to confirm removal" in result.output

    offers.clear()
    _make_stdin_interactive(monkeypatch)
    retry = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert retry.exit_code == 0, retry.output
    assert offers == ["http://127.0.0.1:9200"]
    assert stopped == ([9200] if confirmed else [])
    payload = json.loads(settings.read_text(encoding="utf-8"))
    if confirmed:
        assert "env" not in payload
        records = live_init_cli._claude_routing_records(live_init_cli._GLOBAL_PROFILE)
        assert records is not None and records.get(str(settings)) is None
    else:
        assert payload["env"] == {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200"}
        assert "interactive terminal to confirm removal" in retry.output


def test_unwrap_claude_never_offers_gateway_url_for_confirmation(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    url = "http://127.0.0.1:11434/v1"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload(url)
    )
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, None)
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
    assert payload["env"] == {"ANTHROPIC_BASE_URL": url}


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


@pytest.mark.parametrize(
    ("url", "recorded"),
    [
        # Bare loopback gateway with init hooks from `init --no-routing`.
        ("http://127.0.0.1:11434", None),
        # URL replaced since a legacy route was deferred.
        ("http://127.0.0.1:11434", "deferred"),
    ],
)
def test_unwrap_claude_never_offers_no_routing_or_replaced_gateway(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    url: str,
    recorded: str | None,
) -> None:
    if recorded == "deferred":
        recorded = f"{live_init_cli._LEGACY_ROUTING_PENDING}http://127.0.0.1:9200"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload(url)
    )
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, recorded)
    offers: list[str] = []
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda u, path: (offers.append(u), True)[1],
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert offers == []
    assert "interactive terminal to confirm removal" not in result.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == url


@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("url_changed_concurrently", [False, True])
def test_unwrap_claude_legacy_confirmation_preserves_concurrent_edits(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    confirmed: bool,
    url_changed_concurrently: bool,
) -> None:
    offered_url = "http://127.0.0.1:9200"
    replacement_url = "http://127.0.0.1:11434"
    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        _init_route_settings_payload(offered_url, {"KEEP": "1"}),
    )
    # Routing records exist, but not for this file (legacy pre-record install).
    live_init_cli._record_claude_routing(
        live_init_cli._GLOBAL_PROFILE,
        tmp_path / "other" / "settings.json",
        "http://127.0.0.1:9300",
    )

    def confirm_and_edit_concurrently(url: str, path: Path) -> bool:
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        on_disk["permissions"] = {"allow": ["Bash(ls)"]}
        on_disk["env"]["CONCURRENT"] = "added"
        if url_changed_concurrently:
            on_disk["env"]["ANTHROPIC_BASE_URL"] = replacement_url
        path.write_text(json.dumps(on_disk), encoding="utf-8")
        return confirmed

    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(
        live_init_cli, "_legacy_routing_removal_confirmed", confirm_and_edit_concurrently
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    saved = json.loads(settings.read_text(encoding="utf-8"))
    assert saved["permissions"] == {"allow": ["Bash(ls)"]}
    assert saved["env"]["CONCURRENT"] == "added"
    assert saved["env"]["KEEP"] == "1"
    if url_changed_concurrently:
        assert saved["env"]["ANTHROPIC_BASE_URL"] == replacement_url
    elif confirmed:
        assert "ANTHROPIC_BASE_URL" not in saved["env"]
    else:
        assert saved["env"]["ANTHROPIC_BASE_URL"] == offered_url


@pytest.mark.parametrize(
    ("tool_search", "owned", "expect_kept"),
    [("true", None, True), ("false", "false", False)],
)
def test_unwrap_claude_legacy_confirmation_preserves_unrecorded_tool_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    tool_search: str,
    owned: str | None,
    expect_kept: bool,
) -> None:
    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        _init_route_settings_payload("http://127.0.0.1:9200", {"ENABLE_TOOL_SEARCH": tool_search}),
    )
    if owned is not None:
        live_init_cli._write_claude_init_owned_env(settings, {"ENABLE_TOOL_SEARCH": owned})
    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(live_init_cli, "_legacy_routing_removal_confirmed", lambda url, path: True)

    assert wrap_cli._remove_claude_managed_hooks(settings) is True
    saved_env = json.loads(settings.read_text(encoding="utf-8")).get("env", {})
    assert "ANTHROPIC_BASE_URL" not in saved_env
    if expect_kept:
        assert saved_env["ENABLE_TOOL_SEARCH"] == tool_search
    else:
        assert "ENABLE_TOOL_SEARCH" not in saved_env


def test_unwrap_claude_reset_tool_search_clears_legacy_foundry_false(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    # Older Foundry init wrote ENABLE_TOOL_SEARCH=false without an ownership
    # record. In a shell without CLAUDE_CODE_USE_FOUNDRY, default unwrap must not
    # guess ownership; --reset-tool-search explicitly clears it.
    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        {"env": {"ENABLE_TOOL_SEARCH": "false", "KEEP": "1"}},
    )

    first = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])
    assert first.exit_code == 0, first.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"] == {
        "ENABLE_TOOL_SEARCH": "false",
        "KEEP": "1",
    }
    assert "--reset-tool-search" in first.output

    explicit = runner.invoke(
        main,
        ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--reset-tool-search"],
    )
    assert explicit.exit_code == 0, explicit.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"] == {"KEEP": "1"}


def test_unwrap_claude_alias_no_routing_record_does_not_hide_routed_init(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload("http://127.0.0.1:8787")
    )
    # An earlier --no-routing recorded under the default spelling, then a routed
    # init recorded under a ``..`` alias of the same directory.
    alias_path = tmp_path / ".claude" / ".." / ".claude" / "settings.json"
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, None)
    live_init_cli._record_claude_routing(
        live_init_cli._GLOBAL_PROFILE, alias_path, "http://127.0.0.1:8787"
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert (
        json.loads(settings.read_text(encoding="utf-8")).get("env", {}).get("ANTHROPIC_BASE_URL")
        is None
    )


def test_unwrap_claude_retires_duplicate_alias_route_records(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    url = "http://127.0.0.1:8787"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload(url)
    )
    alias_path = tmp_path / ".claude" / ".." / ".claude" / "settings.json"
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, url)
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, alias_path, url)

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    records = live_init_cli._claude_routing_records(live_init_cli._GLOBAL_PROFILE)
    assert records is not None
    assert records.get(str(settings.resolve())) is None
    assert records.get(str(alias_path.resolve())) is None


def test_unwrap_claude_reset_tool_search_survives_provider_rollback(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    from headroom.install.models import ConfigScope
    from headroom.install.paths import manifest_path
    from headroom.install.state import save_manifest
    from headroom.providers.claude.install import apply_provider_scope

    # User had ENABLE_TOOL_SEARCH=false before a provider-scope install wrote true.
    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        {"env": {"ENABLE_TOOL_SEARCH": "false", "KEEP": "1"}},
    )
    from headroom.install.models import DeploymentManifest

    manifest = DeploymentManifest(
        profile="provider-claude",
        preset="provider",
        runtime_kind="local",
        supervisor_kind="none",
        scope=ConfigScope.PROVIDER.value,
        provider_mode="none",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        tool_envs={"claude": {"ENABLE_TOOL_SEARCH": "true"}},
    )
    mutation = apply_provider_scope(manifest)
    assert mutation is not None
    manifest.mutations = [mutation]
    manifest_path(manifest.profile).parent.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest)

    monkeypatch.setattr("headroom.cli.install._stop_deployment", lambda m: None)
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [manifest])
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: manifest)

    result = runner.invoke(
        main,
        ["unwrap", "claude", "--keep-mcp", "--reset-tool-search"],
    )

    assert result.exit_code == 0, result.output
    # Provider rollback ran (its other saved keys revert) but ENABLE_TOOL_SEARCH stays reset.
    saved_env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert "ENABLE_TOOL_SEARCH" not in saved_env
    assert saved_env["KEEP"] == "1"


def test_unwrap_claude_reset_tool_search_follows_user_settings_symlink(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    # CLAUDE_CONFIG_DIR is user scope even when placed under cwd via a symlink.
    target = tmp_path / "real-profile"
    target.mkdir()
    (target / "settings.json").write_text(
        json.dumps({"env": {"ENABLE_TOOL_SEARCH": "false"}}), encoding="utf-8"
    )
    project = tmp_path / "repo"
    project.mkdir()
    (project / "claude-profile").symlink_to(target, target_is_directory=True)
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "./claude-profile")
    monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)

    result = runner.invoke(
        main,
        ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--reset-tool-search"],
    )

    assert result.exit_code == 0, result.output
    assert json.loads((target / "settings.json").read_text(encoding="utf-8")) == {}


def test_unwrap_claude_alias_routed_init_then_no_routing_preserves_gateway(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    gateway = "http://127.0.0.1:8787"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload(gateway)
    )
    alias_path = tmp_path / ".claude" / ".." / ".claude" / "settings.json"
    # Reverse order: routed init via alias, then --no-routing on direct path.
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, alias_path, gateway)
    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, None)

    records = live_init_cli._claude_routing_records(live_init_cli._GLOBAL_PROFILE)
    assert records == {str(settings.resolve()): None}

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == gateway


def test_unwrap_claude_preserves_preexisting_conflicting_alias_records(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    url = "http://127.0.0.1:8787"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload(url)
    )
    alias_path = tmp_path / ".claude" / ".." / ".claude" / "settings.json"
    # Conflicting records from before alias consolidation.
    records_file = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    records_file.parent.mkdir(parents=True, exist_ok=True)
    records_file.write_text(
        json.dumps({str(settings): None, str(alias_path): url}), encoding="utf-8"
    )

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == url


@pytest.mark.parametrize("hookless_port,remove_url", [(9200, True), (8787, False)])
def test_unwrap_claude_hookless_fallback_uses_selected_port_only(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    hookless_port: int,
    remove_url: bool,
) -> None:
    url = f"http://127.0.0.1:{hookless_port}"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, {"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}}
    )
    # No routing records and no manifest: hookless compatibility fallback.
    result = runner.invoke(
        main, ["unwrap", "claude", "--port", "9200", "--keep-mcp", "--no-stop-proxy"]
    )

    assert result.exit_code == 0, result.output
    saved_env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert saved_env.get("ANTHROPIC_BASE_URL") == (None if remove_url else url)


def _run_real_claude_init(
    monkeypatch: pytest.MonkeyPatch, live_init_cli: Any, config_dir: Path, *, routing: bool = True
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(live_init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(live_init_cli, "_claude_remote_control_warning", lambda *_a: None)
    monkeypatch.setattr(live_init_cli, "resolve_headroom_command", lambda: ["headroom"])
    profile = live_init_cli._runtime_profile(True)
    ownership = (
        live_init_cli._claude_owned_routing(
            profile,
            live_init_cli._load_manifest_quietly(profile),
            live_init_cli._claude_scope_path(True),
        )
        if not routing
        else None
    )
    live_init_cli._init_claude(
        global_scope=True,
        profile=profile,
        port=8787,
        routing=routing,
        ownership=ownership,
    )


def test_claude_init_direct_alias_then_direct_no_routing_removes_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    direct_dir = tmp_path / "profile"
    alias_dir = tmp_path / "profile" / ".." / "profile"
    direct_dir.mkdir()

    _run_real_claude_init(monkeypatch, live_init_cli, direct_dir)
    _run_real_claude_init(monkeypatch, live_init_cli, alias_dir)
    _run_real_claude_init(monkeypatch, live_init_cli, direct_dir, routing=False)

    saved = json.loads((direct_dir / "settings.json").read_text(encoding="utf-8"))
    assert "ANTHROPIC_BASE_URL" not in saved.get("env", {})


def test_unwrap_claude_after_repointing_alias_removes_route_from_original_profile(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    work_dir = tmp_path / "profiles" / "work"
    other_dir = tmp_path / "profiles" / "other"
    link_dir = tmp_path / "profiles" / "current"
    work_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)

    # Direct path first, then symlink alias pointing at it.
    _run_real_claude_init(monkeypatch, live_init_cli, work_dir)
    link_dir.symlink_to(work_dir, target_is_directory=True)
    _run_real_claude_init(monkeypatch, live_init_cli, link_dir)

    # Repoint alias elsewhere, then unwrap the original direct profile.
    link_dir.unlink()
    link_dir.symlink_to(other_dir, target_is_directory=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(work_dir))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: None)

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    saved = json.loads((work_dir / "settings.json").read_text(encoding="utf-8"))
    assert "ANTHROPIC_BASE_URL" not in saved.get("env", {})


def test_unwrap_claude_inferred_port_gateway_is_kept_pending_confirmation(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    url = "http://127.0.0.1:11434"
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload(url)
    )
    # No routing records file and no manifest: port 11434 comes from the URL itself.
    from headroom.cli.init import _GLOBAL_PROFILE, _claude_routing_records_path

    rpath = _claude_routing_records_path(_GLOBAL_PROFILE)
    if rpath.exists():
        rpath.unlink()

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == url
    records = live_init_cli._claude_routing_records(_GLOBAL_PROFILE)
    assert records is not None
    found, recorded = None, None
    for k, v in records.items():
        if Path(k).resolve() == settings.resolve():
            found, recorded = True, v
    assert found
    assert recorded == f"{live_init_cli._LEGACY_ROUTING_PENDING}{url}"


def test_no_routing_init_does_not_claim_legacy_symlink_record_after_repoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    url = "http://127.0.0.1:8787"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    work_dir = tmp_path / "profiles" / "work"
    personal_dir = tmp_path / "profiles" / "personal"
    link_dir = tmp_path / "profiles" / "current"
    work_dir.mkdir(parents=True)
    personal_dir.mkdir(parents=True)
    (personal_dir / "settings.json").write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}}), encoding="utf-8"
    )

    # Legacy record stored under a symlink spelling that used to point to work.
    link_dir.symlink_to(work_dir, target_is_directory=True)
    rpath = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps({str(link_dir / "settings.json"): url}), encoding="utf-8")

    # Repoint symlink to personal, then run no-routing init on personal directly.
    link_dir.unlink()
    link_dir.symlink_to(personal_dir, target_is_directory=True)
    monkeypatch.setattr(live_init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(live_init_cli, "_claude_remote_control_warning", lambda *_a: None)
    monkeypatch.setattr(live_init_cli, "resolve_headroom_command", lambda: ["headroom"])
    profile = live_init_cli._runtime_profile(True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(personal_dir))
    ownership = live_init_cli._claude_owned_routing(
        profile,
        live_init_cli._load_manifest_quietly(profile),
        live_init_cli._claude_scope_path(True),
    )
    live_init_cli._init_claude(
        global_scope=True,
        profile=profile,
        port=8787,
        routing=False,
        ownership=ownership,
    )

    saved = json.loads((personal_dir / "settings.json").read_text(encoding="utf-8"))
    assert saved["env"]["ANTHROPIC_BASE_URL"] == url


def _write_legacy_alias_record(live_init_cli: Any, key_path: Path, value: str | None) -> None:
    rpath = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps({str(key_path): value}), encoding="utf-8")


def test_unwrap_claude_lone_legacy_alias_route_defers_and_keeps_proxy_running(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
) -> None:
    url = "http://127.0.0.1:8787"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    settings = work_dir / "settings.json"
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}}), encoding="utf-8"
    )
    current_link = tmp_path / "current"
    current_link.symlink_to(work_dir, target_is_directory=True)
    # Lone legacy record keyed by symlink spelling (no resolved canonical key).
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(work_dir))
    _write_legacy_alias_record(live_init_cli, current_link / "settings.json", url)
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: None)
    stopped: list[int] = []
    monkeypatch.setattr(
        wrap_cli, "_stop_local_proxy_for_unwrap", lambda p: stopped.append(p) or "stopped"
    )
    offers: list[str] = []
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda u, path: (offers.append(u), True)[1],
    )

    first = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert first.exit_code == 0, first.output
    assert stopped == []
    assert offers == []
    saved_env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert saved_env["ANTHROPIC_BASE_URL"] == url

    _make_stdin_interactive(monkeypatch)
    retry = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert retry.exit_code == 0, retry.output
    assert offers == [url]
    assert (
        json.loads(settings.read_text(encoding="utf-8")).get("env", {}).get("ANTHROPIC_BASE_URL")
        is None
    )
    assert stopped == [8787]


def test_init_no_routing_with_lone_legacy_alias_defers_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    url = "http://127.0.0.1:8787"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    settings = work_dir / "settings.json"
    settings.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": url}}), encoding="utf-8")
    current_link = tmp_path / "current"
    current_link.symlink_to(work_dir, target_is_directory=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(work_dir))
    _write_legacy_alias_record(live_init_cli, current_link / "settings.json", url)
    profile = live_init_cli._runtime_profile(True)
    ownership = live_init_cli._claude_owned_routing(profile, None, settings)
    assert ownership.base_url is None
    assert ownership.pending_url == url


@pytest.mark.parametrize("interactive", [False, True])
def test_init_no_routing_with_lone_alias_changed_url_does_not_offer_stale_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    interactive: bool,
) -> None:
    recorded_url = "http://127.0.0.1:8787"
    actual_url = "http://127.0.0.1:9300"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    settings = work_dir / "settings.json"
    settings.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": actual_url}}), encoding="utf-8")
    current_link = tmp_path / "current"
    current_link.symlink_to(work_dir, target_is_directory=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(work_dir))
    _write_legacy_alias_record(live_init_cli, current_link / "settings.json", recorded_url)
    if interactive:
        _make_stdin_interactive(monkeypatch)
    asked: list[str] = []
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda u, path: (asked.append(u), True)[1],
    )
    profile = live_init_cli._runtime_profile(True)
    ownership = live_init_cli._claude_owned_routing(profile, None, settings)
    assert asked == []
    assert ownership.base_url is None
    assert ownership.pending_url is None


@pytest.mark.parametrize("via_symlink", [False, True])
def test_conflicting_direct_url_and_alias_null_records_preserve_gateway(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live_init_cli: Any,
    via_symlink: bool,
) -> None:
    url = "http://127.0.0.1:8787"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    settings = work_dir / "settings.json"
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}}), encoding="utf-8"
    )
    current_link = tmp_path / "current"
    current_link.symlink_to(work_dir, target_is_directory=True)

    # Pre-consolidation conflict: direct URL claim vs alias no-routing.
    rpath = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(
        json.dumps({str(settings): url, str(current_link / "settings.json"): None}),
        encoding="utf-8",
    )

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(current_link if via_symlink else work_dir))
    assert not wrap_cli._headroom_owns_claude_user_route(settings, url, 8787)
    profile = live_init_cli._runtime_profile(True)
    ownership = live_init_cli._claude_owned_routing(profile, None, settings)
    assert ownership.base_url is None

    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: None)
    stopped: list[int] = []
    monkeypatch.setattr(
        wrap_cli, "_stop_local_proxy_for_unwrap", lambda p: stopped.append(p) or "stopped"
    )
    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])
    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == url
    assert stopped == []


def test_init_no_routing_conflict_with_null_alias_preserves_evidence_for_confirmation(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    from contextlib import chdir

    url = "http://127.0.0.1:8787"
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    settings = work_dir / "settings.json"
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}}), encoding="utf-8"
    )
    current_link = tmp_path / "current"
    current_link.symlink_to(other_dir, target_is_directory=True)

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(work_dir))
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])
    monkeypatch.setattr(live_init_cli, "_load_manifest_quietly", lambda profile: None)
    monkeypatch.setattr(live_init_cli, "_install_claude_marketplace", lambda *a, **k: None)
    monkeypatch.setattr(live_init_cli, "detect_claude_code_version", lambda: "1.0.0")

    live_init_cli._record_claude_routing(live_init_cli._GLOBAL_PROFILE, settings, url)
    rpath = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    saved = json.loads(rpath.read_text(encoding="utf-8"))
    saved[str(current_link / "settings.json")] = None
    rpath.write_text(json.dumps(saved), encoding="utf-8")
    current_link.unlink()
    current_link.symlink_to(work_dir, target_is_directory=True)

    with chdir(tmp_path):
        first = runner.invoke(main, ["init", "--global", "claude", "--no-routing"])

    assert first.exit_code == 0, first.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == url
    records = live_init_cli._claude_routing_records(live_init_cli._GLOBAL_PROFILE)
    assert records == {str(settings.resolve()): f"{live_init_cli._LEGACY_ROUTING_PENDING}{url}"}

    asked: list[str] = []
    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda u, path: (asked.append(u), False)[1],
    )
    with chdir(tmp_path):
        second = runner.invoke(main, ["init", "--global", "claude", "--no-routing"])
    assert second.exit_code == 0, second.output
    assert asked == [url]
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == url

    asked.clear()
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda u, path: (asked.append(u), True)[1],
    )
    with chdir(tmp_path):
        third = runner.invoke(main, ["init", "--global", "claude", "--no-routing"])
    assert third.exit_code == 0, third.output
    assert asked == [url]
    assert "ANTHROPIC_BASE_URL" not in json.loads(settings.read_text(encoding="utf-8")).get(
        "env", {}
    )


def test_init_no_routing_conflict_with_unmatched_canonical_keeps_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    settings = tmp_path / "work" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}}), encoding="utf-8"
    )
    alias = tmp_path / "current" / "settings.json"
    alias.parent.mkdir()
    alias.symlink_to(settings.parent, target_is_directory=True)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(settings.parent))
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])
    monkeypatch.setattr(live_init_cli, "_load_manifest_quietly", lambda profile: None)
    rpath = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(
        json.dumps(
            {
                str(settings): "http://127.0.0.1:9300",
                str(alias / "settings.json"): "http://127.0.0.1:9200",
            }
        ),
        encoding="utf-8",
    )
    asked: list[str] = []
    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(
        live_init_cli,
        "_legacy_routing_removal_confirmed",
        lambda u, path: (asked.append(u), True)[1],
    )
    ownership = live_init_cli._claude_owned_routing(live_init_cli._GLOBAL_PROFILE, None, settings)
    assert asked == []
    assert ownership.base_url is None
    assert ownership.pending_url is None


def test_unwrap_claude_explicit_port_overrides_pending_route_port(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    settings = _seed_legacy_claude_profile(
        tmp_path, monkeypatch, live_init_cli, _init_route_settings_payload("http://127.0.0.1:9200")
    )
    live_init_cli._record_claude_routing(
        live_init_cli._GLOBAL_PROFILE,
        settings,
        f"{live_init_cli._LEGACY_ROUTING_PENDING}http://127.0.0.1:9200",
    )
    stopped: list[int] = []
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: None)
    monkeypatch.setattr(
        wrap_cli, "_stop_local_proxy_for_unwrap", lambda p: stopped.append(p) or "stopped"
    )

    result = runner.invoke(main, ["unwrap", "claude", "--port", "9300", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert stopped == [9300]
    assert json.loads(settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"] == (
        "http://127.0.0.1:9200"
    )


def test_unwrap_claude_pending_route_confirmation_keeps_other_profiles_proxy(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    from types import SimpleNamespace

    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200"}},
    )
    live_init_cli._record_claude_routing(
        live_init_cli._GLOBAL_PROFILE,
        settings,
        f"{live_init_cli._LEGACY_ROUTING_PENDING}http://127.0.0.1:9200",
    )
    other_manifest = SimpleNamespace(
        profile="init-other-123",
        port=9200,
        targets=["claude"],
        supervisor_kind="none",
        mutations=[],
    )
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: other_manifest)
    stopped_calls: list[int] = []
    monkeypatch.setattr(
        wrap_cli,
        "_unwrap_claude_route_cleanup",
        lambda port: (
            stopped_calls.append(port) or {"kind": "local", "status": "stopped", "env_keys": []}
        ),
    )
    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(live_init_cli, "_legacy_routing_removal_confirmed", lambda u, path: True)

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert "ANTHROPIC_BASE_URL" not in json.loads(settings.read_text(encoding="utf-8")).get(
        "env", {}
    )
    assert stopped_calls == []


def test_unwrap_claude_first_interactive_removal_keeps_other_profile_proxy(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    from types import SimpleNamespace

    # First interactive removal: an init hook plus a bare legacy 9200 route,
    # with no routing record (the port is inferred from the hook/URL, so
    # deferred_port stays unset).
    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        _init_route_settings_payload("http://127.0.0.1:9200"),
    )
    records_path = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    if records_path.exists():
        records_path.unlink()

    other_manifest = SimpleNamespace(
        profile="init-otherproject-deadbeef",
        port=9200,
        targets=["claude"],
        supervisor_kind="none",
        mutations=[],
    )
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: other_manifest)
    cleanup_calls: list[int] = []
    monkeypatch.setattr(
        wrap_cli,
        "_unwrap_claude_route_cleanup",
        lambda port: (
            cleanup_calls.append(port) or {"kind": "local", "status": "stopped", "env_keys": []}
        ),
    )
    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(live_init_cli, "_legacy_routing_removal_confirmed", lambda u, path: True)

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "ANTHROPIC_BASE_URL" not in payload.get("env", {})
    assert "hooks" not in payload
    # The foreign project's deployment owns 9200; the inferred hook port must
    # not authorise stopping it.
    assert cleanup_calls == []
    assert "another profile" in result.output


def test_unwrap_claude_hook_inferred_port_stops_owned_global_deployment(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    from types import SimpleNamespace

    # Same hook + bare route seed as the foreign-profile case, but the
    # deployment on 9200 is the user-scope global one: ownership must allow
    # the inferred shutdown instead of treating every inferred port as foreign.
    settings = _seed_legacy_claude_profile(
        tmp_path,
        monkeypatch,
        live_init_cli,
        _init_route_settings_payload("http://127.0.0.1:9200"),
    )
    records_path = live_init_cli._claude_routing_records_path(live_init_cli._GLOBAL_PROFILE)
    if records_path.exists():
        records_path.unlink()

    global_manifest = SimpleNamespace(
        profile=live_init_cli._GLOBAL_PROFILE,
        port=9200,
        targets=["claude"],
        supervisor_kind="none",
        mutations=[],
    )
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: global_manifest)
    cleanup_calls: list[int] = []
    monkeypatch.setattr(
        wrap_cli,
        "_unwrap_claude_route_cleanup",
        lambda port: (
            cleanup_calls.append(port)
            or {
                "kind": "persistent_stopped",
                "manifest": global_manifest,
                "env_keys": [],
            }
        ),
    )
    _make_stdin_interactive(monkeypatch)
    monkeypatch.setattr(live_init_cli, "_legacy_routing_removal_confirmed", lambda u, path: True)

    result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert "ANTHROPIC_BASE_URL" not in json.loads(settings.read_text(encoding="utf-8")).get(
        "env", {}
    )
    assert cleanup_calls == [9200]


def test_unwrap_claude_pending_user_route_does_not_change_project_cleanup_port(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live_init_cli: Any
) -> None:
    home = str(tmp_path / "home")
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    user_dir = tmp_path / "user_claude"
    user_dir.mkdir()
    user_settings = user_dir / "settings.json"
    user_url = "http://127.0.0.1:9200"
    user_settings.write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": user_url}}), encoding="utf-8"
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(user_dir))
    live_init_cli._record_claude_routing(
        live_init_cli._GLOBAL_PROFILE,
        user_settings,
        f"{live_init_cli._LEGACY_ROUTING_PENDING}{user_url}",
    )
    monkeypatch.setattr(live_init_cli, "_legacy_routing_removal_confirmed", lambda u, path: False)

    project = tmp_path / "project"
    project_claude = project / ".claude"
    project_claude.mkdir(parents=True)
    local_settings = project_claude / "settings.local.json"
    local_url = "http://127.0.0.1:8787"
    local_settings.write_text(json.dumps(_init_route_settings_payload(local_url)), encoding="utf-8")
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda port: None)
    monkeypatch.setattr(live_init_cli, "_load_manifest_quietly", lambda profile: None)
    monkeypatch.setattr("headroom.install.state.list_manifests", lambda: [])
    project_ports: list[int] = []
    orig_managed_route = wrap_cli._claude_project_managed_route
    monkeypatch.setattr(
        wrap_cli,
        "_claude_project_managed_route",
        lambda path, port: (project_ports.append(port), orig_managed_route(path, port))[1],
    )

    from contextlib import chdir

    with chdir(project):
        result = runner.invoke(main, ["unwrap", "claude", "--keep-mcp"])

    assert result.exit_code == 0, result.output
    assert (
        json.loads(user_settings.read_text(encoding="utf-8"))["env"]["ANTHROPIC_BASE_URL"]
        == user_url
    )
    assert project_ports and set(project_ports) == {8787}
