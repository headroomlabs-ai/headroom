"""Tests for `headroom wrap opencode` and `headroom unwrap opencode`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner, Result

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main
from headroom.copilot_auth import CopilotSubscriptionTokenResolution

_OPENCODE_BIN = str(Path(sys.executable).parent / "opencode")


@pytest.fixture(autouse=True)
def _no_retired_context_tool_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's exported HEADROOM_CONTEXT_TOOL would abort every wrap below."""
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)


@pytest.fixture(autouse=True)
def _mock_ensure_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrap-opencode tests should not spawn a real proxy subprocess in CI."""

    def fake_ensure_proxy(port: int, no_proxy: bool, **kwargs):  # noqa: ANN002, ANN003
        return None, port

    monkeypatch.setattr(wrap_mod, "_ensure_proxy", fake_ensure_proxy)


@pytest.fixture(autouse=True)
def _unknown_opencode_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests use a fake `opencode` binary; never run whatever is on PATH."""
    monkeypatch.setattr(wrap_mod, "opencode_major_version", lambda binary: None)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _set_test_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    home = str(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.delenv("OPENCODE_HOME", raising=False)
    monkeypatch.delenv("OPENCODE_CONFIG", raising=False)


def _clear_copilot_route_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_COPILOT_API_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_ENTERPRISE_URL", raising=False)
    monkeypatch.delenv("GITHUB_COPILOT_ENTERPRISE_DOMAIN", raising=False)


def _subscription_resolution() -> CopilotSubscriptionTokenResolution:
    return CopilotSubscriptionTokenResolution(
        token="copilot-api-secret",
        source="test",
        confidence="test",
        api_url="https://api.githubcopilot.com",
        token_fingerprint="sha256:test",
        refresh_oauth_token="copilot-refresh-secret",
        api_token_expires_at=123.5,
    )


# ---------------------------------------------------------------------------
# Wrap opencode
# ---------------------------------------------------------------------------


def test_wrap_opencode_copilot_subscription_honours_advertised_enterprise_host_and_handoffs_seed_after_actual_port(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    _clear_copilot_route_config(monkeypatch)
    monkeypatch.setenv("GITHUB_COPILOT_API_TOKEN", "inherited-api-secret")
    monkeypatch.setenv("GITHUB_COPILOT_REFRESH_OAUTH_TOKEN", "inherited-refresh-secret")
    monkeypatch.setenv("GITHUB_COPILOT_API_TOKEN_EXPIRES_AT", "999.0")
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN", "inherited-seat-token")
    monkeypatch.setenv("GITHUB_COPILOT_GITHUB_TOKEN", "inherited-github-token")
    monkeypatch.setenv("COPILOT_GITHUB_TOKEN", "inherited-alt-github-token")
    monkeypatch.setenv("COPILOT_PROVIDER_BEARER_TOKEN", "inherited-provider-bearer")
    monkeypatch.setenv("GH_TOKEN", "inherited-gh-token")
    monkeypatch.setenv("GITHUB_TOKEN", "inherited-github-pat")
    captured: dict[str, object] = {}

    def fake_ensure_proxy(*args, **kwargs):  # noqa: ANN002, ANN003
        captured["ensure"] = kwargs
        return None, 9010

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured["launch"] = kwargs

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch(
            "headroom.copilot_auth.iter_oauth_token_candidates",
            return_value=[
                type(
                    "_Candidate",
                    (),
                    {
                        "token": "gho-oauth",
                        "source": "headroom-copilot-auth:/tmp/copilot_auth.json",
                        "confidence": "copilot-oauth",
                        "validate_for_subscription": True,
                    },
                )()
            ],
        ),
        patch(
            "headroom.copilot_auth.CopilotTokenProvider._exchange_token_sync",
            staticmethod(
                lambda _headers: {
                    "token": "copilot-api-secret",
                    "expires_at": 123.5,
                    "refresh_token": "copilot-refresh-secret",
                    "endpoints": {"api": "https://api.enterprise.githubcopilot.com"},
                }
            ),
        ),
        patch("headroom.copilot_auth._fetch_copilot_user_info", return_value=None),
        patch.object(wrap_mod, "_ensure_proxy", side_effect=fake_ensure_proxy),
        patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "opencode",
                "--copilot-subscription",
                "--no-mcp",
                "--no-serena",
            ],
        )

    assert result.exit_code == 0, result.output
    ensure = captured["ensure"]
    assert ensure["openai_api_url"] == "https://api.enterprise.githubcopilot.com"
    assert ensure["copilot_api_token"] == "copilot-api-secret"
    assert ensure["copilot_refresh_oauth_token"] == "gho-oauth"
    assert ensure["copilot_api_token_expires_at"] == 123.5
    launch = captured["launch"]
    assert launch["port"] == 9010
    assert "copilot-api-secret" not in result.output
    assert "copilot-api-secret" not in str(launch["env"])
    assert "copilot-refresh-secret" not in str(launch["env"])
    assert "copilot-api-secret" not in launch["env"]["OPENCODE_CONFIG_CONTENT"]
    assert "GITHUB_COPILOT_API_TOKEN" not in launch["env"]
    assert "GITHUB_COPILOT_REFRESH_OAUTH_TOKEN" not in launch["env"]
    assert "GITHUB_COPILOT_API_TOKEN_EXPIRES_AT" not in launch["env"]
    assert "GITHUB_COPILOT_TOKEN" not in launch["env"]
    assert "GITHUB_COPILOT_GITHUB_TOKEN" not in launch["env"]
    assert "COPILOT_GITHUB_TOKEN" not in launch["env"]
    assert "COPILOT_PROVIDER_BEARER_TOKEN" not in launch["env"]
    assert "GH_TOKEN" not in launch["env"]
    assert "GITHUB_TOKEN" not in launch["env"]


@pytest.mark.parametrize(
    "extra_args, message",
    [
        (["--no-proxy"], "--no-proxy"),
        (["--prepare-only"], "--prepare-only"),
        (["--backend", "anyllm"], "translated backends"),
    ],
)
def test_wrap_opencode_copilot_subscription_rejects_incompatible_modes(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    _clear_copilot_route_config(monkeypatch)
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True)
    config_file.write_text("{}", encoding="utf-8")
    with patch.object(wrap_mod, "_ensure_proxy", side_effect=AssertionError("proxy launched")):
        result = runner.invoke(
            main,
            ["wrap", "opencode", "--copilot-subscription", "--no-mcp", *extra_args],
        )
    assert result.exit_code == 1
    assert message in result.output
    assert not config_file.with_name("opencode.json.headroom-backup").exists()


def test_wrap_opencode_copilot_subscription_rejects_headroom_backend_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    _clear_copilot_route_config(monkeypatch)
    monkeypatch.setenv("HEADROOM_BACKEND", "anyllm")
    with patch.object(wrap_mod, "_ensure_proxy", side_effect=AssertionError("proxy launched")):
        result = runner.invoke(
            main,
            ["wrap", "opencode", "--copilot-subscription", "--no-mcp"],
        )
    assert result.exit_code == 1
    assert "translated backends" in result.output


def test_wrap_opencode_copilot_subscription_requires_login_before_launch(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    _clear_copilot_route_config(monkeypatch)
    with (
        patch.object(
            wrap_mod,
            "resolve_subscription_bearer_token_details",
            return_value=None,
        ),
        patch.object(wrap_mod, "_ensure_proxy", side_effect=AssertionError("proxy launched")),
    ):
        result = runner.invoke(
            main,
            ["wrap", "opencode", "--copilot-subscription", "--no-mcp"],
        )
    assert result.exit_code == 1
    assert "headroom copilot-auth login" in result.output


def test_wrap_opencode_copilot_subscription_cleans_up_proxy_on_config_failure(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    _clear_copilot_route_config(monkeypatch)

    class _FakeProxy:
        def __init__(self) -> None:
            self.terminated = False
            self.wait_timeout: float | None = None

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            self.wait_timeout = timeout
            return 0

    proxy = _FakeProxy()

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(
            wrap_mod,
            "_require_copilot_subscription_resolution",
            return_value=_subscription_resolution(),
        ),
        patch.object(wrap_mod, "_ensure_proxy", return_value=(proxy, 9010)),
        patch.object(wrap_mod, "_register_proxy_client"),
        patch.object(wrap_mod, "_unregister_proxy_client"),
        patch.object(wrap_mod, "_live_proxy_clients", return_value=[]),
        patch.object(
            wrap_mod,
            "inject_opencode_provider_config",
            side_effect=RuntimeError("config write failed"),
        ),
        patch.object(wrap_mod, "_launch_tool", side_effect=AssertionError("launch should not run")),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "opencode",
                "--copilot-subscription",
                "--no-mcp",
                "--no-serena",
            ],
        )

    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == "config write failed"
    assert proxy.terminated is True
    assert proxy.wait_timeout == 5


@pytest.mark.parametrize("failure", ["spawn", "interrupt"])
def test_wrap_opencode_cleans_up_proxy_when_tool_launch_fails(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    class _FakeProxy:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

    proxy = _FakeProxy()

    def fail_before_spawn(**kwargs: object) -> None:
        if failure == "interrupt":
            raise KeyboardInterrupt
        try:
            raise OSError("spawn failed")
        except OSError as error:
            raise SystemExit(1) from error

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(wrap_mod, "_ensure_proxy", return_value=(proxy, 9010)),
        patch.object(wrap_mod, "_register_proxy_client"),
        patch.object(wrap_mod, "_unregister_proxy_client"),
        patch.object(wrap_mod, "_live_proxy_clients", return_value=[]),
        patch.object(wrap_mod, "inject_opencode_provider_config"),
        patch.object(wrap_mod, "_launch_tool", side_effect=fail_before_spawn),
    ):
        result = runner.invoke(
            main,
            ["wrap", "opencode", "--no-mcp", "--no-serena"],
        )

    assert result.exit_code == 1
    assert proxy.terminated is True


def test_wrap_opencode_leaves_started_proxy_to_watchdog_after_normal_exit(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    class _FakeProxy:
        def __init__(self) -> None:
            self.terminated = False

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.terminated = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

    proxy = _FakeProxy()

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(wrap_mod, "_ensure_proxy", return_value=(proxy, 9010)),
        patch.object(wrap_mod, "_register_proxy_client"),
        patch.object(wrap_mod, "_unregister_proxy_client"),
        patch.object(wrap_mod, "_live_proxy_clients", return_value=[]),
        patch.object(wrap_mod, "inject_opencode_provider_config"),
        patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)),
    ):
        result = runner.invoke(
            main,
            ["wrap", "opencode", "--no-mcp", "--no-serena"],
        )

    assert result.exit_code == 0, result.output
    assert proxy.terminated is False


def test_wrap_opencode_sets_config_content_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENCODE_CONFIG_CONTENT env var is set with the headroom provider."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://deepseek.example/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic.example")

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(
                main,
                ["wrap", "opencode", "--port", "9000", "--no-mcp", "--", "--model", "gpt-4o"],
            )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert "OPENCODE_CONFIG_CONTENT" in env
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert config["provider"]["headroom"]["npm"] == "@ai-sdk/openai-compatible"
    assert config["provider"]["headroom"]["options"]["baseURL"] == "http://127.0.0.1:9000/v1"
    assert "model" not in config  # headroom provider is a transparent pass-through
    assert captured["tool_label"] == "OPENCODE"
    assert captured["agent_type"] == "opencode"
    assert captured["args"] == ("--model", "gpt-4o")


@pytest.mark.parametrize(
    ("major", "args", "expected"),
    [
        (2, (), ("--standalone",)),
        (2, ("--model", "gpt-4o"), ("--standalone", "--model", "gpt-4o")),
        (2, ("run", "fix it"), ("run", "--standalone", "fix it")),
        (2, ("--server", "http://127.0.0.1:4096"), ("--server", "http://127.0.0.1:4096")),
        (1, ("--model", "gpt-4o"), ("--model", "gpt-4o")),
        (None, (), ()),
    ],
)
def test_wrap_opencode_adds_standalone_on_v2(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    major: int | None,
    args: tuple[str, ...],
    expected: tuple[str, ...],
) -> None:
    """OpenCode 2.x must not attach to a background service that lacks Headroom's config."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setattr(wrap_mod, "opencode_major_version", lambda binary: major)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--no-mcp", "--", *args])

    assert result.exit_code == 0, result.output
    assert captured["args"] == expected


def test_wrap_opencode_does_not_add_base_url_env_vars(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENAI_BASE_URL and ANTHROPIC_BASE_URL are left to OpenCode providers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://deepseek.example/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic.example")

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["OPENAI_BASE_URL"] == "https://deepseek.example/v1"
    assert env["ANTHROPIC_BASE_URL"] == "https://anthropic.example"


def test_wrap_opencode_missing_binary_errors_clearly(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the opencode binary is missing the command must fail with a clear error."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)

    with patch.object(wrap_mod.shutil, "which", return_value=None):
        result = runner.invoke(main, ["wrap", "opencode"])

    assert result.exit_code == 1
    assert "'opencode' not found in PATH" in result.output


def test_wrap_opencode_custom_binary_option(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--opencode-bin launches an OpenCode fork by a different command name,
    still treated as opencode for savings attribution (#1927)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_BIN", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value="/usr/local/bin/rolandcode"):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(
                main,
                ["wrap", "opencode", "--no-mcp", "--opencode-bin", "rolandcode"],
            )

    assert result.exit_code == 0, result.output
    assert captured["binary"] == "/usr/local/bin/rolandcode"
    assert captured["agent_type"] == "opencode"


def test_wrap_opencode_custom_binary_env_var(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HEADROOM_OPENCODE_BIN selects the fork binary when no flag is given."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.setenv("HEADROOM_OPENCODE_BIN", "rolandcode")
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value="/opt/rolandcode"):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert captured["binary"] == "/opt/rolandcode"


def test_wrap_opencode_custom_binary_relative_path(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An existing relative binary path launches by path, not by PATH lookup."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_BIN", raising=False)
    _set_test_home(monkeypatch, tmp_path)
    local_bin = tmp_path / "rolandcode"
    local_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=None):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(
                main,
                ["wrap", "opencode", "--no-mcp", "--opencode-bin", "./rolandcode"],
            )

    assert result.exit_code == 0, result.output
    assert captured["binary"] == str(local_bin.resolve())


def test_wrap_opencode_missing_custom_binary_names_it(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing fork binary names the requested command in the error."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_BIN", raising=False)

    with patch.object(wrap_mod.shutil, "which", return_value=None):
        result = runner.invoke(main, ["wrap", "opencode", "--opencode-bin", "rolandcode"])

    assert result.exit_code == 1
    assert "'rolandcode' not found in PATH" in result.output


def test_wrap_opencode_missing_binary_does_not_mutate_config(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing opencode binary must not leave memory side-effects behind (#1614 class).

    The MCP/Serena registrations are already gated on ``registrar.detect()``, but
    the ``--memory`` injections (AGENTS.md, the .headroom dir, the memory MCP
    config) are not -- they ran unconditionally before the binary check. Verify
    the binary first, like claude/codex/goose/omp, so an absent tool cannot write
    those and then error with nothing launched.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    agents_md = tmp_path / "AGENTS.md"
    headroom_dir = tmp_path / ".headroom"

    with patch.object(wrap_mod.shutil, "which", return_value=None):
        result = runner.invoke(main, ["wrap", "opencode", "--memory"])

    assert result.exit_code == 1
    assert "'opencode' not found in PATH" in result.output
    assert not agents_md.exists(), "AGENTS.md was created before the missing-binary check"
    assert not headroom_dir.exists(), ".headroom dir was created before the missing-binary check"


def test_wrap_opencode_prepare_only_injects_config(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`wrap opencode --prepare-only` writes the provider config to opencode.json."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--prepare-only"])

    assert result.exit_code == 0, result.output
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    assert config_file.exists()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert config["provider"]["headroom"]["options"]["baseURL"] == "http://127.0.0.1:9000/v1"


def test_wrap_opencode_extra_model_flag_injects_config(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--extra-model` specs are merged into the injected provider models."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        result = runner.invoke(
            main,
            [
                "wrap",
                "opencode",
                "--prepare-only",
                "--extra-model",
                "deepseek-chat=DeepSeek Chat=65536",
                "--extra-model",
                "qwen2.5-coder:7b",
            ],
        )

    assert result.exit_code == 0, result.output
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    models = config["provider"]["headroom"]["models"]
    assert models["deepseek-chat"]["name"] == "DeepSeek Chat"
    assert models["deepseek-chat"]["limit"]["context"] == 65536
    assert models["qwen2.5-coder:7b"]["name"] == "qwen2.5-coder:7b"
    assert "gpt-4o" in models


def test_wrap_opencode_extra_models_env_var(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HEADROOM_OPENCODE_EXTRA_MODELS persists extra models across wraps."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.setenv("HEADROOM_OPENCODE_EXTRA_MODELS", "deepseek-chat=DeepSeek Chat=65536")
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        result = runner.invoke(main, ["wrap", "opencode", "--prepare-only"])

    assert result.exit_code == 0, result.output
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert config["provider"]["headroom"]["models"]["deepseek-chat"]["limit"]["context"] == 65536


def test_wrap_opencode_extra_model_flag_in_launch_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extra models reach OPENCODE_CONFIG_CONTENT on the normal launch path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "opencode",
                    "--port",
                    "9000",
                    "--no-mcp",
                    "--extra-model",
                    "deepseek-chat=DeepSeek Chat=65536",
                ],
            )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    models = config["provider"]["headroom"]["models"]
    assert models["deepseek-chat"]["name"] == "DeepSeek Chat"
    assert models["deepseek-chat"]["limit"]["context"] == 65536
    assert "gpt-4o" in models


def test_wrap_opencode_extra_models_env_var_in_launch_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Env-sourced extra models reach OPENCODE_CONFIG_CONTENT on launch."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.setenv("HEADROOM_OPENCODE_EXTRA_MODELS", "kimi-k2=Kimi K2")
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert config["provider"]["headroom"]["models"]["kimi-k2"]["name"] == "Kimi K2"


def test_wrap_opencode_extra_model_overrides_kept_user_entry(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With --openai-api-url the user's headroom models are kept, but an
    --extra-model for the same id replaces the kept entry."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        json.dumps(
            {
                "provider": {
                    "headroom": {
                        "models": {
                            "deepseek-chat": {"name": "Stale"},
                            "deepseek-reasoner": {"name": "DeepSeek Reasoner"},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        result = runner.invoke(
            main,
            [
                "wrap",
                "opencode",
                "--prepare-only",
                "--openai-api-url",
                "https://api.deepseek.com/v1",
                "--extra-model",
                "deepseek-chat=DeepSeek Chat=65536",
            ],
        )

    assert result.exit_code == 0, result.output
    models = json.loads(config_file.read_text(encoding="utf-8"))["provider"]["headroom"]["models"]
    assert models["deepseek-chat"]["name"] == "DeepSeek Chat"
    assert models["deepseek-chat"]["limit"]["context"] == 65536
    assert models["deepseek-reasoner"] == {"name": "DeepSeek Reasoner"}


def test_wrap_opencode_extra_model_invalid_spec_errors(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed --extra-model spec fails with a usage error, not a traceback."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        result = runner.invoke(
            main,
            ["wrap", "opencode", "--prepare-only", "--extra-model", "bad=name=abc"],
        )

    assert result.exit_code != 0
    assert "non-integer context window" in result.output


def test_wrap_opencode_prepare_only_registers_serena_with_agent_context(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)
    # The eager --code-memory callback writes os.environ; delenv restores it after.
    monkeypatch.delenv("HEADROOM_CODE_MEMORY", raising=False)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        result = runner.invoke(
            main, ["wrap", "opencode", "--prepare-only", "--code-memory", "serena"]
        )

    assert result.exit_code == 0, result.output
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config = json.loads(config_file.read_text())
    serena_command = config["mcp"]["serena"]["command"]
    assert serena_command[serena_command.index("--context") + 1] == "agent"


def test_wrap_opencode_no_mcp_skips_mcp_injection(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--no-mcp` skips MCP server injection."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert "mcp" not in config
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    persisted_config = json.loads(config_file.read_text())
    assert "headroom" not in persisted_config.get("mcp", {})


def test_wrap_opencode_injects_mcp_by_default(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP is included in OPENCODE_CONFIG_CONTENT by default."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch(
            "headroom.install.runtime.resolve_headroom_command",
            lambda: ["/opt/headroom/bin/headroom"],
        ),
        patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(main, ["wrap", "opencode", "--port", "9000"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
    assert "mcp" in config
    assert config["mcp"]["headroom"] == {
        "type": "local",
        "command": ["/opt/headroom/bin/headroom", "mcp", "serve"],
        "enabled": True,
        "environment": {"HEADROOM_PROXY_URL": "http://127.0.0.1:9000"},
    }


# ---------------------------------------------------------------------------
# Unwrap opencode
# ---------------------------------------------------------------------------


def test_unwrap_opencode_restores_from_backup(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap restores the pre-wrap backup and removes it."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    backup_file = config_file.with_name("opencode.json.headroom-backup")
    config_file.parent.mkdir(parents=True, exist_ok=True)
    original = '{"model": "openai/gpt-4o"}'
    config_file.write_text(original)
    backup_file.write_text(original)

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "Restored prior" in result.output
    assert not backup_file.exists()
    assert config_file.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "backup_name", ["opencode.jsonc.headroom-backup", "opencode.json.headroom-backup"]
)
def test_unwrap_opencode_restores_from_backup_jsonc(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backup_name: str,
) -> None:
    """Unwrap restores the pre-wrap backup and removes it for jsonc files."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.jsonc"
    backup_file = config_file.with_name(backup_name)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    original = '{\n  // User comment\n  "model": "openai/gpt-4o"\n}'
    config_file.write_text('{"model":"headroom/claude-sonnet-4-6","theme":"edited"}')
    backup_file.write_text(original)

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert not backup_file.exists()
    assert config_file.read_text(encoding="utf-8") == original


def test_unwrap_opencode_strips_blocks_when_no_backup(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap strips Headroom blocks when no backup exists."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    user_content = '{"model": "openai/gpt-4o"}'
    wrapped_content = (
        wrap_mod._PROVIDER_MARKER_START
        + '\n"provider": {},\n'
        + wrap_mod._PROVIDER_MARKER_END
        + "\n"
        + user_content
    )
    config_file.write_text(wrapped_content)

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "Removed Headroom block" in result.output
    assert user_content in config_file.read_text(encoding="utf-8")
    assert wrap_mod._PROVIDER_MARKER_START not in config_file.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Edge cases — wrap
# ---------------------------------------------------------------------------


def test_wrap_opencode_preserves_existing_user_providers(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap merges headroom provider without disturbing user's existing providers."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text('{"provider": {"openai": {"models": {"gpt-4o": {"name": "GPT-4o"}}}}}')

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert "headroom" in config["provider"], "headroom provider not injected"
    assert "openai" in config["provider"], "user's openai provider was removed"


def test_wrap_opencode_port_change_updates_existing_config(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrapping with a different port updates the baseURL in opencode.json."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])
            runner.invoke(main, ["wrap", "opencode", "--port", "9001", "--no-mcp"])

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert config["provider"]["headroom"]["options"]["baseURL"] == "http://127.0.0.1:9001/v1"


def test_wrap_opencode_handles_malformed_config_file(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap handles a malformed opencode.json by backing it up before overwriting."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    malformed = '{"model": "gpt-4o",}'  # trailing comma
    config_file.write_text(malformed)
    backup_file = config_file.with_suffix(".json.headroom-backup")

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert backup_file.exists(), "backup must be created before overwriting"
    assert backup_file.read_text(encoding="utf-8") == malformed, (
        "backup must preserve original byte-for-byte"
    )
    # The config file is now valid JSON with headroom provider.
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert "headroom" in config.get("provider", {})


def test_wrap_opencode_handles_empty_config_file(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap handles an empty opencode.json file gracefully."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text("")

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert config["provider"]["headroom"]["options"]["baseURL"] == "http://127.0.0.1:9000/v1"


def test_wrap_opencode_handles_config_dir_missing(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap creates the config directory when it doesn't exist."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_dir = tmp_path / ".config" / "opencode"
    assert not config_dir.exists()

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert config_dir.exists()
    assert (config_dir / "opencode.json").exists()


def test_wrap_opencode_leaves_agents_md_untouched(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`wrap opencode` never rewrites an existing AGENTS.md."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    existing_content = "# My custom rules\nUse spaces, not tabs."
    (tmp_path / "AGENTS.md").write_text(existing_content)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    content = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert content == existing_content, "wrap opencode modified AGENTS.md"


def test_wrap_opencode_respects_opencode_config_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENCODE_CONFIG env var overrides the default config path."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    custom_config = tmp_path / "custom" / "config.json"
    monkeypatch.setenv("OPENCODE_CONFIG", str(custom_config))

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert custom_config.exists()
    default_config = tmp_path / ".config" / "opencode" / "opencode.json"
    assert not default_config.exists(), (
        "default config should not be created when OPENCODE_CONFIG is set"
    )


def test_wrap_opencode_headroom_project_from_cwd(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HEADROOM_PROJECT is set based on the current working directory name."""
    project_dir = tmp_path / "my-project"
    project_dir.mkdir()
    monkeypatch.chdir(project_dir)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_PROJECT", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert env.get("HEADROOM_PROJECT") == "my-project"


def test_wrap_opencode_respects_existing_headroom_project(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User-set HEADROOM_PROJECT env var is preserved, not overridden."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("HEADROOM_PROJECT", "user-set-value")

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert env["HEADROOM_PROJECT"] == "user-set-value"


def test_wrap_opencode_config_merges_existing_model(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap preserves the user's existing model selection."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text('{"model": "openai/gpt-4o"}')

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    config = json.loads(config_file.read_text(encoding="utf-8"))
    assert config["model"] == "openai/gpt-4o"
    assert config["provider"]["headroom"]["npm"] == "@ai-sdk/openai-compatible"


# ---------------------------------------------------------------------------
# Edge cases — unwrap
# ---------------------------------------------------------------------------


def test_unwrap_opencode_removes_config_when_only_headroom_content(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap removes the config file entirely when it contained only Headroom content."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    wrapped_content = (
        wrap_mod._PROVIDER_MARKER_START + '\n"provider": {},\n' + wrap_mod._PROVIDER_MARKER_END
    )
    config_file.write_text(wrapped_content)

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "Removed" in result.output
    assert not config_file.exists()


def test_unwrap_opencode_noop_when_config_missing(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap is a safe no-op when the config file doesn't exist."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "does not exist" in result.output


def test_unwrap_opencode_noop_when_no_headroom_markers(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap is a safe no-op when the config has no Headroom markers."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text('{"model": "openai/gpt-4o"}')

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "no Headroom wrap markers" in result.output
    assert config_file.read_text(encoding="utf-8").strip() == '{"model": "openai/gpt-4o"}'


def test_wrap_unwrap_rewrap_is_idempotent(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full wrap-unwrap-rewrap cycle produces consistent results."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    user_config = '{"model": "openai/gpt-4o", "provider": {"openai": {}}}'
    config_file.write_text(user_config)

    # First wrap
    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    # Unwrap
    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        runner.invoke(main, ["unwrap", "opencode"])

    # After unwrap, file should match original
    after_unwrap = json.loads(config_file.read_text(encoding="utf-8"))
    assert after_unwrap["model"] == "openai/gpt-4o"
    assert "headroom" not in after_unwrap.get("provider", {})

    # Re-wrap
    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            runner.invoke(main, ["wrap", "opencode", "--port", "9001", "--no-mcp"])

    # After re-wrap, headroom should be back, model unchanged
    after_rewrap = json.loads(config_file.read_text(encoding="utf-8"))
    assert after_rewrap["model"] == "openai/gpt-4o"
    assert "headroom" in after_rewrap.get("provider", {})


def test_unwrap_opencode_restores_backup_and_removes_it(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap removes the backup file after successful restore."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    backup_file = config_file.with_suffix(".json.headroom-backup")
    config_file.parent.mkdir(parents=True, exist_ok=True)
    original = '{"model": "openai/gpt-4o"}'
    config_file.write_text(original)
    backup_file.write_text(original)

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "Restored prior" in result.output
    assert not backup_file.exists(), "backup file was not cleaned up after restore"


def test_wrap_opencode_no_arguments_is_valid(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`headroom wrap opencode` with no additional arguments is a valid command."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            result = runner.invoke(main, ["wrap", "opencode", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert captured["tool_label"] == "OPENCODE"
    assert captured["args"] == ()


def test_wrap_opencode_with_memory_flag(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--memory flag is accepted and does not crash."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(
                main, ["wrap", "opencode", "--port", "9000", "--memory", "--no-mcp"]
            )

    assert result.exit_code == 0, result.output


def test_wrap_opencode_with_backend_and_anyllm_provider(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--backend and --anyllm-provider flags are accepted."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "opencode",
                    "--port",
                    "9000",
                    "--backend",
                    "anyllm",
                    "--anyllm-provider",
                    "groq",
                    "--no-mcp",
                ],
            )

    assert result.exit_code == 0, result.output


def test_wrap_opencode_with_no_proxy(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-proxy flag skips proxy startup but still configures the tool."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(
                main, ["wrap", "opencode", "--port", "9000", "--no-proxy", "--no-mcp"]
            )

    assert result.exit_code == 0, result.output


def test_wrap_opencode_with_verbose_flag(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--verbose flag does not crash."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(
                main, ["wrap", "opencode", "--port", "9000", "--verbose", "--no-mcp"]
            )

    assert result.exit_code == 0, result.output


def test_wrap_opencode_respects_opencode_home_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENCODE_HOME env var controls where opencode.json is written."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    custom_home = str(tmp_path / "custom-opencode-home")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("OPENCODE_HOME", custom_home)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=SystemExit(0)):
            result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert (Path(custom_home) / "opencode.json").exists()


# ---------------------------------------------------------------------------
# Regression: unwrap must preserve non-ASCII UTF-8 user content (#1126)
# ---------------------------------------------------------------------------


def test_unwrap_opencode_preserves_utf8_user_content(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unwrap strips Headroom blocks but preserves non-ASCII UTF-8 user content (#1126)."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)

    # User content with smart quotes and em dashes (non-ASCII UTF-8)
    user_config = {
        "model": "openai/gpt-4o",
        "description": "“smart quotes” and an em dash — here",
    }
    user_json = json.dumps(user_config, ensure_ascii=False)

    wrapped_content = (
        wrap_mod._PROVIDER_MARKER_START
        + '\n"provider": {},\n'
        + wrap_mod._PROVIDER_MARKER_END
        + "\n"
        + user_json
    )
    config_file.write_text(wrapped_content, encoding="utf-8")

    # Mock out OpencodeRegistrar to avoid its own bare-open encoding issue
    # (pre-existing; outside this PR's scope).
    fake_registrar = type("FakeRegistrar", (), {"detect": lambda self: False})()
    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        with patch("headroom.mcp_registry.OpencodeRegistrar", return_value=fake_registrar):
            result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert "Removed Headroom block" in result.output
    content = config_file.read_text(encoding="utf-8")
    assert "“smart quotes”" in content
    assert "—" in content
    assert wrap_mod._PROVIDER_MARKER_START not in content


def _capture_ensure_proxy_kwargs(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: list[str],
) -> dict[str, object]:
    """Run `wrap opencode` with a stubbed proxy/launch and return _ensure_proxy kwargs."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    captured: dict[str, object] = {}

    def fake_ensure_proxy(port: int, no_proxy: bool, **kwargs):  # noqa: ANN003
        captured.update(kwargs, no_proxy=no_proxy)
        return None, port

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(wrap_mod, "_ensure_proxy", side_effect=fake_ensure_proxy),
        patch.object(wrap_mod, "_launch_tool"),
    ):
        result = runner.invoke(main, argv)

    assert result.exit_code == 0, result.output
    return captured


def test_wrap_opencode_forwards_openai_api_url_to_proxy(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--openai-api-url points the proxy at a third-party OpenAI-compatible upstream (#3107)."""
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)
    captured = _capture_ensure_proxy_kwargs(
        runner,
        monkeypatch,
        tmp_path,
        [
            "wrap",
            "opencode",
            "--port",
            "9000",
            "--no-mcp",
            "--no-serena",
            "--openai-api-url",
            "https://api.deepseek.com/v1",
        ],
    )

    assert captured["openai_api_url"] == "https://api.deepseek.com/v1"


def test_wrap_opencode_honors_openai_target_api_url_env(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OPENAI_TARGET_API_URL is honored without the flag, matching `headroom proxy`."""
    monkeypatch.setenv("OPENAI_TARGET_API_URL", "https://api.deepseek.com/v1")
    captured = _capture_ensure_proxy_kwargs(
        runner,
        monkeypatch,
        tmp_path,
        ["wrap", "opencode", "--port", "9000", "--no-mcp", "--no-serena"],
    )

    assert captured["openai_api_url"] == "https://api.deepseek.com/v1"


def test_wrap_opencode_without_openai_api_url_leaves_upstream_unset(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No override means the proxy keeps its own default upstream resolution."""
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)
    captured = _capture_ensure_proxy_kwargs(
        runner,
        monkeypatch,
        tmp_path,
        ["wrap", "opencode", "--port", "9000", "--no-mcp", "--no-serena"],
    )

    assert captured["openai_api_url"] is None


def test_wrap_opencode_rejects_openai_api_url_with_copilot_subscription(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Copilot subscription resolves its own upstream; a manual override would fight it."""
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    _clear_copilot_route_config(monkeypatch)
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)

    with patch.object(wrap_mod, "_ensure_proxy", side_effect=AssertionError("proxy launched")):
        result = runner.invoke(
            main,
            [
                "wrap",
                "opencode",
                "--copilot-subscription",
                "--openai-api-url",
                "https://api.deepseek.com/v1",
            ],
        )

    assert result.exit_code != 0
    assert "cannot be combined with --copilot-subscription" in result.output


def _no_proxy_health(openai_api_url: str | None) -> dict[str, object]:
    """A /health payload from a Headroom listener advertising ``openai_api_url``."""
    return {
        "version": wrap_mod._HEADROOM_VERSION,
        "config": {
            "pid": "12345",
            "memory": False,
            "learn": False,
            "code_graph": False,
            "openai_api_url": openai_api_url,
        },
    }


def test_no_proxy_with_openai_api_url_rejects_absent_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-proxy cannot honor an upstream override when nothing is listening."""
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: False)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: None)
    monkeypatch.setattr(wrap_mod, "_query_proxy_config", lambda _port: None)

    with pytest.raises(click.ClickException) as excinfo:
        wrap_mod._ensure_proxy_unlocked(
            8787,
            True,
            openai_api_url="https://api.deepseek.com/v1",
            require_openai_api_url=True,
        )

    message = str(excinfo.value)
    assert "No Headroom proxy" in message
    assert "headroom proxy --port 8787 --openai-api-url https://api.deepseek.com/v1" in message


def test_no_proxy_with_openai_api_url_rejects_non_headroom_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A port that accepts connections but exposes no Headroom config is not trusted."""
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: None)
    monkeypatch.setattr(wrap_mod, "_query_proxy_config", lambda _port: None)

    with pytest.raises(click.ClickException) as excinfo:
        wrap_mod._ensure_proxy_unlocked(
            8787,
            True,
            openai_api_url="https://api.deepseek.com/v1",
            require_openai_api_url=True,
        )

    message = str(excinfo.value)
    assert "did not report a Headroom config" in message
    assert "headroom proxy --port 8787 --openai-api-url https://api.deepseek.com/v1" in message


def test_no_proxy_with_openai_api_url_reuses_matching_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running proxy already pointed at the requested upstream is reused as-is."""
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    # Trailing slash on the advertised URL: the comparison must be normalized.
    monkeypatch.setattr(
        wrap_mod,
        "_query_proxy_health",
        lambda _port: _no_proxy_health("https://api.deepseek.com/v1/"),
    )
    monkeypatch.setattr(
        wrap_mod,
        "_query_proxy_config",
        lambda _port: pytest.fail("config must come from the /health payload"),
    )

    assert wrap_mod._ensure_proxy_unlocked(
        8787,
        True,
        openai_api_url="https://api.deepseek.com/v1",
        require_openai_api_url=True,
    ) == (None, 8787)


def test_no_proxy_with_openai_api_url_still_warns_about_a_mode_mismatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reusing a matching upstream keeps the mode warning every other reuse path gives."""
    health = _no_proxy_health("https://api.deepseek.com/v1")
    health["config"]["mode"] = "cache"  # type: ignore[index]
    monkeypatch.setenv("HEADROOM_MODE", "token")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: health)

    wrap_mod._ensure_proxy_unlocked(
        8787,
        True,
        openai_api_url="https://api.deepseek.com/v1",
        require_openai_api_url=True,
    )

    out = capsys.readouterr().out
    assert "requested 'token' mode but the running proxy is in 'cache' mode" in out


def test_no_proxy_with_openai_api_url_rejects_mismatched_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy on the default OpenAI upstream must not receive a DeepSeek-bound key (#3107)."""
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: _no_proxy_health(None))
    monkeypatch.setattr(wrap_mod, "_query_proxy_config", lambda _port: None)

    with pytest.raises(click.ClickException) as excinfo:
        wrap_mod._ensure_proxy_unlocked(
            8787,
            True,
            openai_api_url="https://api.deepseek.com/v1",
            require_openai_api_url=True,
        )

    message = str(excinfo.value)
    assert "https://api.openai.com/v1" in message
    assert "https://api.deepseek.com/v1" in message
    assert "headroom proxy --port 8787 --openai-api-url https://api.deepseek.com/v1" in message


@pytest.mark.parametrize(
    ("running", "requested"),
    [
        ("https://gateway.example/api/v3", "https://gateway.example/api/v3/v1"),
        ("https://gateway.example/api/v3/v1", "https://gateway.example/api/v3"),
    ],
)
def test_no_proxy_rejects_a_listener_that_routes_a_versioned_base_differently(
    monkeypatch: pytest.MonkeyPatch, running: str, requested: str
) -> None:
    """``/api/v3`` and ``/api/v3/v1`` are distinct upstreams, so neither reuses the other."""
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: _no_proxy_health(running))

    with pytest.raises(click.ClickException) as excinfo:
        wrap_mod._ensure_proxy_unlocked(
            8787, True, openai_api_url=requested, require_openai_api_url=True
        )
    assert f"{running}, not {requested}" in str(excinfo.value)

    # An exact match is still reused.
    assert wrap_mod._ensure_proxy_unlocked(
        8787, True, openai_api_url=f"{running}/", require_openai_api_url=True
    ) == (None, 8787)


def test_no_proxy_without_required_openai_api_url_keeps_lenient_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrappers with a built-in upstream (grok, kimi, ...) keep the historical warn-and-reuse."""
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: False)
    monkeypatch.setattr(
        wrap_mod,
        "_query_proxy_health",
        lambda _port: pytest.fail("no upstream check without require_openai_api_url"),
    )

    assert wrap_mod._ensure_proxy_unlocked(8787, True, openai_api_url="https://api.x.ai/v1") == (
        None,
        8787,
    )


def test_wrap_opencode_no_proxy_requires_openai_api_url_match(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--no-proxy with an upstream override asks _ensure_proxy to fail closed on a mismatch."""
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)
    # A listener that already matches, so the up-front check lets the wrap through.
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(
        wrap_mod,
        "_query_proxy_health",
        lambda _port: _no_proxy_health("https://api.deepseek.com/v1"),
    )
    captured = _capture_ensure_proxy_kwargs(
        runner,
        monkeypatch,
        tmp_path,
        [
            "wrap",
            "opencode",
            "--port",
            "9000",
            "--no-mcp",
            "--no-serena",
            "--no-proxy",
            "--openai-api-url",
            "https://api.deepseek.com/v1",
        ],
    )

    assert captured["no_proxy"] is True
    assert captured["openai_api_url"] == "https://api.deepseek.com/v1"
    assert captured["require_openai_api_url"] is True


def test_wrap_opencode_no_proxy_rejects_a_mismatched_upstream_before_editing_config(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused --no-proxy upstream leaves OpenCode's config and the client markers alone."""
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: _no_proxy_health(None))
    registered: list[int] = []
    monkeypatch.setattr(wrap_mod, "_register_proxy_client", registered.append)

    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(wrap_mod, "_ensure_proxy", side_effect=AssertionError("must not be reached")),
        patch.object(wrap_mod, "_launch_tool"),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "opencode",
                "--port",
                "9000",
                "--no-proxy",
                "--openai-api-url",
                "https://api.deepseek.com/v1",
            ],
        )

    assert result.exit_code != 0
    assert "not https://api.deepseek.com/v1" in result.output
    assert not (tmp_path / ".config" / "opencode").exists()
    assert registered == []


def _write_user_headroom_provider(tmp_path: Path) -> Path:
    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text(
        json.dumps(
            {
                "provider": {
                    "headroom": {
                        "options": {"apiKey": "{env:DEEPSEEK_API_KEY}"},
                        "models": {"deepseek-chat": {"name": "DeepSeek Chat"}},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return config_file


@pytest.mark.parametrize(
    ("extra_args", "kept"),
    [(["--openai-api-url", "https://api.deepseek.com/v1"], True), ([], False)],
)
def test_wrap_opencode_keeps_the_users_headroom_key_only_for_an_explicit_upstream(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    kept: bool,
) -> None:
    """Without --openai-api-url the proxy forwards to OpenAI, so a third-party key must not be kept."""
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)
    config_file = _write_user_headroom_provider(tmp_path)

    _capture_ensure_proxy_kwargs(
        runner,
        monkeypatch,
        tmp_path,
        ["wrap", "opencode", "--port", "9000", "--no-mcp", "--no-serena", *extra_args],
    )

    headroom = json.loads(config_file.read_text(encoding="utf-8"))["provider"]["headroom"]
    assert ("apiKey" in headroom["options"]) is kept
    assert ("deepseek-chat" in headroom["models"]) is kept
    assert headroom["options"]["baseURL"] == "http://127.0.0.1:9000/v1"


def test_wrap_opencode_prepare_only_does_not_need_the_no_proxy_listener(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--prepare-only never uses a proxy, so it must not insist one is already running."""
    monkeypatch.delenv("OPENAI_TARGET_API_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    config_file = _write_user_headroom_provider(tmp_path)
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: False)

    result = runner.invoke(
        main,
        [
            "wrap",
            "opencode",
            "--port",
            "9000",
            "--no-mcp",
            "--no-serena",
            "--prepare-only",
            "--no-proxy",
            "--openai-api-url",
            "https://api.deepseek.com/v1",
        ],
    )

    assert result.exit_code == 0, result.output
    headroom = json.loads(config_file.read_text(encoding="utf-8"))["provider"]["headroom"]
    assert headroom["options"]["apiKey"] == "{env:DEEPSEEK_API_KEY}"


def _has_control_chars(text: str) -> list[str]:
    return sorted({hex(ord(ch)) for ch in text if ord(ch) < 0x20 and ch not in "\n\t"})


def test_opencode_help_keeps_its_unwrapped_examples(runner: CliRunner) -> None:
    # Wide enough that a paragraph Click reflows would join these commands; at
    # the default 80 columns the reflow can happen to break at the same places.
    result = runner.invoke(
        main, ["wrap", "opencode", "--help"], terminal_width=200, max_content_width=200
    )

    assert result.exit_code == 0, result.output
    assert _has_control_chars(result.output) == []
    lines = [line.strip() for line in result.output.splitlines()]
    # Click's no-rewrap marker must keep each example on its own line; without it
    # the paragraph is reflowed and these commands are joined into prose.
    assert "headroom wrap opencode --openai-api-url https://api.deepseek.com/v1" in lines
    assert "OPENAI_TARGET_API_URL=https://api.deepseek.com/v1 headroom wrap opencode" in lines
    assert "headroom wrap opencode --backend anyllm --anyllm-provider groq" in lines
    assert 'provided". Point the proxy at the real upstream instead:' in lines


def test_wrap_source_has_no_raw_control_bytes() -> None:
    # In a normal docstring "\b" already becomes 0x08 at runtime, so --help cannot
    # tell the escape from a raw 0x08 byte typed into the file. Check the bytes.
    source = Path(wrap_mod.__file__).read_bytes().decode("utf-8")
    assert _has_control_chars(source.replace("\r", "")) == []


def test_wrap_opencode_session_token_matches_registration(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same token must reach both proxy registration and the child env --
    two independent presence checks could each pass with mismatched values."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    captured: dict[str, object] = {}
    register_calls: list[dict[str, object]] = []

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    def spying_register(port, **kwargs):  # noqa: ANN001, ANN003
        register_calls.append(kwargs)

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        with patch.object(wrap_mod, "_launch_tool", side_effect=fake_launch_tool):
            with patch.object(wrap_mod, "_register_proxy_client", side_effect=spying_register):
                result = runner.invoke(main, ["wrap", "opencode", "--port", "9000", "--no-mcp"])

    assert result.exit_code == 0, result.output
    assert register_calls, "expected _register_proxy_client to be called"
    registered_token = register_calls[0].get("session_token")
    assert registered_token, "expected a non-empty session_token to be registered"

    env = captured["env"]
    assert isinstance(env, dict)
    # Assumes the plugin resolves (packaged bundle ships in this checkout);
    # see test_build_launch_env_omits_session_token_when_plugin_absent.
    assert env.get("HEADROOM_OPENCODE_SESSION_TOKEN") == registered_token


# ---------------------------------------------------------------------------
# Fresh wrap -> unwrap lifecycle (no pre-wrap config, no backup)
# ---------------------------------------------------------------------------


def _managed_state_path(config_file: Path) -> Path:
    return config_file.with_name(config_file.name + ".headroom-managed.json")


def _prepare_only_wrap(runner: CliRunner, extra_args: list[str] | None = None) -> Result:
    return runner.invoke(
        main,
        ["wrap", "opencode", "--prepare-only", "--no-mcp", "--no-serena", *(extra_args or [])],
    )


def test_unwrap_opencode_removes_a_freshly_wrapped_config(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config Headroom created is removed again, backup or not."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        wrapped = _prepare_only_wrap(runner, ["--extra-model", "my-model=My Model"])
    assert wrapped.exit_code == 0, wrapped.output
    assert config_file.exists()
    assert not (tmp_path / ".config" / "opencode" / "opencode.json.headroom-backup").exists()

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert not config_file.exists(), "the config Headroom created must be removed again"
    assert not _managed_state_path(config_file).exists()


def test_unwrap_opencode_removes_a_freshly_wrapped_config_with_mcp(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MCP entry Headroom registered goes away with the config it created."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        wrapped = runner.invoke(main, ["wrap", "opencode", "--prepare-only", "--no-serena"])
    assert wrapped.exit_code == 0, wrapped.output
    assert "headroom" in json.loads(config_file.read_text(encoding="utf-8"))["mcp"]

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert not config_file.exists()
    assert not _managed_state_path(config_file).exists()


def test_unwrap_opencode_removes_a_directly_injected_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Injecting the provider directly and then unwrapping leaves no config."""
    from headroom.providers.opencode.config import inject_opencode_provider_config

    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    inject_opencode_provider_config(
        port=8787, extra_models={"my-model": {"name": "My Model", "limit": {}}}
    )
    assert "my-model" in config_file.read_text(encoding="utf-8")

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        wrap_mod.unwrap_opencode.callback(port=8787, no_stop_proxy=True)

    assert not config_file.exists()
    assert not _managed_state_path(config_file).exists()


def test_unwrap_opencode_keeps_a_falsy_user_setting(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user setting that is false is content, not an empty section."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        wrapped = _prepare_only_wrap(runner)
    assert wrapped.exit_code == 0, wrapped.output

    data = json.loads(config_file.read_text(encoding="utf-8"))
    data["autoupdate"] = False
    config_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    assert config_file.exists(), "the user setting must not cost the user the file"
    assert json.loads(config_file.read_text(encoding="utf-8"))["autoupdate"] is False


def test_unwrap_opencode_keeps_user_content_added_after_a_fresh_wrap(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undoing Headroom's config keeps what the user added to it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        wrapped = _prepare_only_wrap(runner, ["--extra-model", "my-model=My Model"])
    assert wrapped.exit_code == 0, wrapped.output

    data = json.loads(config_file.read_text(encoding="utf-8"))
    data["theme"] = "dark"
    data["provider"]["headroom"]["models"]["user-model"] = {"name": "User Model"}
    data["provider"]["headroom"]["options"]["apiKey"] = "{env:MY_KEY}"
    config_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    with patch.object(wrap_mod, "_stop_local_proxy_for_unwrap", return_value="stopped"):
        result = runner.invoke(main, ["unwrap", "opencode"])

    assert result.exit_code == 0, result.output
    remaining = json.loads(config_file.read_text(encoding="utf-8"))
    assert remaining["theme"] == "dark"
    headroom = remaining["provider"]["headroom"]
    assert headroom["models"] == {"user-model": {"name": "User Model"}}
    assert headroom["options"] == {"apiKey": "{env:MY_KEY}"}
    assert "baseURL" not in headroom["options"]


def test_rewrap_without_the_extra_model_drops_the_stale_extra(
    runner: CliRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model Headroom injected but no longer requested does not linger."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)
    monkeypatch.delenv("HEADROOM_OPENCODE_EXTRA_MODELS", raising=False)
    _set_test_home(monkeypatch, tmp_path)

    config_file = tmp_path / ".config" / "opencode" / "opencode.json"
    upstream = ["--openai-api-url", "https://api.deepseek.com/v1"]

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        wrapped = _prepare_only_wrap(runner, [*upstream, "--extra-model", "my-model=My Model"])
    assert wrapped.exit_code == 0, wrapped.output
    models = json.loads(config_file.read_text(encoding="utf-8"))["provider"]["headroom"]["models"]
    assert "my-model" in models

    with patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN):
        rewrapped = _prepare_only_wrap(runner, upstream)
    assert rewrapped.exit_code == 0, rewrapped.output
    models = json.loads(config_file.read_text(encoding="utf-8"))["provider"]["headroom"]["models"]
    assert "my-model" not in models
    assert set(models) == {"gpt-4o", "gpt-4.1"}


@pytest.mark.parametrize("mode", ["file", "auto"])
def test_file_mode_temporary_port_is_launch_only(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", mode)
    config = tmp_path / ".config" / "opencode" / "opencode.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps({"provider": {"headroom": {"options": {"headers": {}, "timeout": 1000}}}})
    )
    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(wrap_mod, "_ensure_proxy", return_value=(None, 9010)),
        patch.object(wrap_mod, "_register_proxy_client"),
        patch.object(wrap_mod, "_unregister_proxy_client"),
        patch.object(wrap_mod, "inject_opencode_provider_config") as persist,
        patch.object(wrap_mod, "_launch_tool") as launch,
    ):
        result = runner.invoke(main, ["wrap", "opencode", "--no-serena"])
    assert result.exit_code == 0, result.output
    assert "9010" in launch.call_args.kwargs["env"]["OPENCODE_CONFIG_CONTENT"]
    persist.assert_not_called()


def test_file_mode_does_not_merge_saved_upstream_credentials(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    _set_test_home(monkeypatch, tmp_path)
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "file")
    config = tmp_path / ".config" / "opencode" / "opencode.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    saved = json.dumps({"provider": {"headroom": {"options": {"apiKey": "test-placeholder"}}}})
    config.write_text(saved)
    with (
        patch.object(wrap_mod.shutil, "which", return_value=_OPENCODE_BIN),
        patch.object(wrap_mod, "_ensure_proxy", return_value=(None, 9010)),
        patch.object(wrap_mod, "_register_proxy_client"),
        patch.object(wrap_mod, "_unregister_proxy_client"),
        patch.object(wrap_mod, "_launch_tool") as launch,
    ):
        result = runner.invoke(main, ["wrap", "opencode", "--no-serena", "--memory"])
    assert result.exit_code != 0 and "--openai-api-url" in result.output
    assert "test-placeholder" not in result.output
    assert config.read_text() == saved
    assert not (tmp_path / "AGENTS.md").exists()
    launch.assert_not_called()
