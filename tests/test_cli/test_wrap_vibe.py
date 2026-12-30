"""Tests for `headroom wrap vibe` command."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main

_VIBE_BIN = str(Path(sys.executable).parent / "vibe")


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _isolate_vibe_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep Vibe's persisted auth state and shell credentials out of wrap tests."""
    monkeypatch.setenv("VIBE_HOME", str(tmp_path / ".vibe"))
    monkeypatch.delenv("VIBE_AUTH_MECHANISM", raising=False)
    for name in (
        "MISTRAL_API_KEY",
        "VIBE_CLI_OIDC_ENABLED",
        "CI",
        "GITHUB_ACTIONS",
        "BUILDKITE",
        "GITLAB_CI",
        "JENKINS_URL",
        "CIRCLECI",
        "TF_BUILD",
    ):
        monkeypatch.delenv(name, raising=False)


def test_wrap_vibe_launch(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Vibe launches with correct configuration."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(
                    main, ["wrap", "vibe", "--port", "9000", "--", "--prompt", "test"]
                )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert captured["tool_label"] == "VIBE"
    assert captured["agent_type"] == "vibe"
    assert captured["args"] == ("--prompt", "test")


def test_wrap_vibe_with_project_name(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Project name is encoded in the URL when running from a project directory."""
    project_dir = tmp_path / "my-project"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "vibe", "--port", "7000"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)

    providers: list[dict[str, Any]] = json.loads(env["VIBE_PROVIDERS"])
    assert providers[0]["api_base"] == "http://127.0.0.1:7000/p/my-project/v1"


def test_wrap_vibe_not_found(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Error message when vibe binary is not found."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    with patch.object(wrap_mod.shutil, "which", return_value=None):
        result = runner.invoke(main, ["wrap", "vibe"])

    assert result.exit_code == 1
    assert "Error: 'vibe' not found in PATH" in result.output
    assert "Install Mistral Vibe: https://github.com/mistralai/mistral-vibe" in result.output


def test_wrap_vibe_custom_port(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom --port is passed to _launch_tool and appears in VIBE_PROVIDERS."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--port", "9999"])

    assert result.exit_code == 0, result.output
    assert captured["port"] == 9999
    env = captured["env"]
    providers: list[dict[str, Any]] = json.loads(env["VIBE_PROVIDERS"])
    assert providers[0]["api_base"] == "http://127.0.0.1:9999/v1"


def test_wrap_vibe_no_proxy(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-proxy flag prevents proxy startup."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--no-proxy"])

    assert result.exit_code == 0, result.output
    assert captured["no_proxy"] is True


def test_wrap_vibe_code_graph(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--code-graph flag is passed to _launch_tool."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--code-graph"])

    assert result.exit_code == 0, result.output
    assert captured["code_graph"] is True


def test_wrap_vibe_learn_memory(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--learn and --memory flags are passed to _launch_tool."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--learn", "--memory"])

    assert result.exit_code == 0, result.output
    assert captured["learn"] is True
    assert captured["memory"] is True


def test_wrap_vibe_verbose(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--verbose flag is accepted by vibe command."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--verbose"])

    assert result.exit_code == 0, result.output


def test_wrap_vibe_providers_json_structure(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VIBE_PROVIDERS env var has correct JSON structure."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert "VIBE_PROVIDERS" in env

    providers: list[dict[str, Any]] = json.loads(env["VIBE_PROVIDERS"])
    assert isinstance(providers, list)
    assert len(providers) == 1
    assert providers[0]["name"] == "mistral"
    assert providers[0]["api_key_env_var"] == "MISTRAL_API_KEY"
    assert providers[0]["backend"] == "mistral"
    assert "api_base" in providers[0]
    assert providers[0]["browser_auth_base_url"] == "https://console.mistral.ai"
    assert providers[0]["browser_auth_api_base_url"] == "https://console.mistral.ai/api"


def _write_auth_mechanism(tmp_path: Path, payload: dict[str, Any]) -> None:
    vibe_home = tmp_path / ".vibe"
    vibe_home.mkdir(parents=True, exist_ok=True)
    (vibe_home / "auth_mechanism.json").write_text(json.dumps(payload), encoding="utf-8")


def test_wrap_vibe_refuses_oidc_auth(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OIDC sign-in cannot reach the loopback proxy; fail before launching."""
    _write_auth_mechanism(
        tmp_path,
        {"mechanism": "oidc", "source": "explicit", "ignore_shell_api_key": True},
    )
    launched: list[dict[str, Any]] = []

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        launched.append(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "vibe"])

    assert result.exit_code == 1
    assert "OIDC sign-in" in result.output
    assert "loopback proxy URL" in result.output
    assert "Mistral Large 4" in result.output
    assert "API key" in result.output
    assert "VIBE_AUTH_MECHANISM=api_key" in result.output
    assert launched == []


def test_wrap_vibe_allows_api_key_auth_mechanism(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A persisted API-key selection still launches through the proxy."""
    _write_auth_mechanism(tmp_path, {"mechanism": "api_key", "source": "explicit"})
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--port", "9000"])

    assert result.exit_code == 0, result.output
    assert captured["tool_label"] == "VIBE"


def test_wrap_vibe_shell_api_key_overrides_ignored_oidc_for_one_run(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VIBE_AUTH_MECHANISM=api_key lets a shell key launch despite OIDC state."""
    _write_auth_mechanism(
        tmp_path,
        {"mechanism": "oidc", "source": "explicit", "ignore_shell_api_key": True},
    )
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test-key")
    monkeypatch.setenv("VIBE_AUTH_MECHANISM", "api_key")
    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--port", "9000"])

    assert result.exit_code == 0, result.output
    assert captured["tool_label"] == "VIBE"


def test_vibe_uses_oidc_auth_precedence(tmp_path: Path) -> None:
    """The detector mirrors Vibe's shell-key and persisted-mechanism precedence."""
    from headroom.providers.mistral_vibe import vibe_uses_oidc_auth

    vibe_home = tmp_path / "vibe-home"
    vibe_home.mkdir()
    record = vibe_home / "auth_mechanism.json"

    # No persisted choice: do not guess OIDC from the rollout flag alone.
    assert vibe_uses_oidc_auth({}, vibe_home=vibe_home) is False

    record.write_text(
        json.dumps({"mechanism": "oidc", "source": "explicit", "ignore_shell_api_key": True}),
        encoding="utf-8",
    )
    assert vibe_uses_oidc_auth({}, vibe_home=vibe_home) is True
    # Explicit shell key overrides persisted OIDC unless ignore_shell_api_key
    # keeps the interactive OIDC session.
    assert vibe_uses_oidc_auth({"MISTRAL_API_KEY": "key"}, vibe_home=vibe_home) is True
    # Vibe's headless (programmatic) entrypoint does not honor that exception.
    assert (
        vibe_uses_oidc_auth(
            {"MISTRAL_API_KEY": "key"},
            vibe_home=vibe_home,
            programmatic=True,
        )
        is False
    )
    # In CI the shell key wins even with ignore_shell_api_key set.
    assert (
        vibe_uses_oidc_auth(
            {"MISTRAL_API_KEY": "key", "CI": "1"},
            vibe_home=vibe_home,
        )
        is False
    )
    # VIBE_AUTH_MECHANISM=api_key always wins.
    assert (
        vibe_uses_oidc_auth(
            {"MISTRAL_API_KEY": "key", "VIBE_AUTH_MECHANISM": "api_key"},
            vibe_home=vibe_home,
        )
        is False
    )
    # Disabling CLI OIDC lets a shell key take effect again.
    assert (
        vibe_uses_oidc_auth(
            {"MISTRAL_API_KEY": "key", "VIBE_CLI_OIDC_ENABLED": "0"},
            vibe_home=vibe_home,
        )
        is False
    )
    # A malformed or unknown file is ignored.
    record.write_text("{not json", encoding="utf-8")
    assert vibe_uses_oidc_auth({}, vibe_home=vibe_home) is False


@pytest.mark.parametrize("payload", ['{"mechanism": []}', '{"mechanism": {}}'])
def test_vibe_uses_oidc_auth_ignores_non_string_mechanism(
    tmp_path: Path,
    payload: str,
) -> None:
    """Malformed mechanism values are ignored rather than raising TypeError."""
    from headroom.providers.mistral_vibe import vibe_uses_oidc_auth

    vibe_home = tmp_path / "vibe-home"
    vibe_home.mkdir()
    (vibe_home / "auth_mechanism.json").write_text(payload, encoding="utf-8")
    assert vibe_uses_oidc_auth({}, vibe_home=vibe_home) is False


@pytest.mark.parametrize(
    "vibe_args",
    [
        ("-p", "hi"),
        ("--prompt", "hi"),
        ("--prompt=hi",),
        ("--prompt-file", "prompt.txt"),
        ("--prompt-file=prompt.txt",),
    ],
)
def test_wrap_vibe_headless_uses_shell_api_key_despite_ignored_oidc(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vibe_args: tuple[str, ...],
) -> None:
    """Headless runs honor an exported key even when OIDC ignores it interactively."""
    _write_auth_mechanism(
        tmp_path,
        {"mechanism": "oidc", "source": "explicit", "ignore_shell_api_key": True},
    )
    monkeypatch.setenv("MISTRAL_API_KEY", "sk-test-key")
    captured: dict[str, Any] = {}

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_project_name_from_cwd", return_value=None):
                result = runner.invoke(main, ["wrap", "vibe", "--", *vibe_args])

    assert result.exit_code == 0, result.output
    assert captured["args"] == vibe_args


@pytest.mark.parametrize(
    "vibe_args",
    [("--help",), ("-h",), ("--version",), ("-v",)],
)
def test_wrap_vibe_help_and_version_bypass_oidc_guard(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    vibe_args: tuple[str, ...],
) -> None:
    """Vibe's help/version run directly without proxy startup or the auth guard."""
    _write_auth_mechanism(tmp_path, {"mechanism": "oidc", "source": "explicit"})
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> Any:
        del env, kwargs
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    def fail_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        raise AssertionError(f"_launch_tool should not be called: {kwargs}")

    monkeypatch.setattr(wrap_mod.subprocess, "run", fake_run)
    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fail_launch_tool):
            result = runner.invoke(main, ["wrap", "vibe", "--", *vibe_args])

    assert result.exit_code == 0, result.output
    assert calls == [[_VIBE_BIN, *vibe_args]]


def test_wrap_vibe_help_propagates_child_exit_code(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The direct help/version launch forwards Vibe's exit code."""
    _write_auth_mechanism(tmp_path, {"mechanism": "oidc", "source": "explicit"})

    def fake_run(cmd: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> Any:
        del env, kwargs
        return subprocess.CompletedProcess(cmd, 3)

    monkeypatch.setattr(wrap_mod.subprocess, "run", fake_run)
    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=AssertionError("proxy launched")):
            result = runner.invoke(main, ["wrap", "vibe", "--", "--help"])

    assert result.exit_code == 3


def test_wrap_vibe_headless_oidc_without_key_still_refuses(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A headless OIDC run without an API key is still refused."""
    _write_auth_mechanism(tmp_path, {"mechanism": "oidc", "source": "explicit"})
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    launched: list[dict[str, Any]] = []

    def fake_launch_tool(**kwargs: Any) -> None:  # noqa: ANN003
        launched.append(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_VIBE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "vibe", "--", "--prompt", "hi"])

    assert result.exit_code == 1
    assert "OIDC sign-in" in result.output
    assert launched == []


def test_vibe_arg_helpers_stop_at_separator() -> None:
    """Flags after Vibe's own ``--`` are positional, not options."""
    from headroom.providers.mistral_vibe import (
        vibe_args_are_programmatic,
        vibe_args_request_help_or_version,
    )

    assert vibe_args_are_programmatic(("--", "--prompt", "hi")) is False
    assert vibe_args_request_help_or_version(("--", "--help")) is False
    assert vibe_args_request_help_or_version(("--model", "x", "--version")) is True
