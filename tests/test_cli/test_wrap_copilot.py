"""Tests for `headroom wrap copilot` command."""

from __future__ import annotations

import importlib
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import click
import pytest
from click.testing import CliRunner

from headroom.copilot_auth import DEFAULT_API_URL, CopilotSubscriptionTokenResolution


def _expected_project_prefix() -> str:
    """The /p/<name> prefix the wrap now embeds (launch-directory basename)."""
    return f"/p/{quote(Path.cwd().name, safe='')}"


@pytest.fixture(autouse=True)
def _no_retired_context_tool_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer's exported HEADROOM_CONTEXT_TOOL would abort every wrap below."""
    monkeypatch.delenv("HEADROOM_CONTEXT_TOOL", raising=False)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _subscription_resolution(
    token: str = "gho-existing",
    *,
    api_url: str = DEFAULT_API_URL,
    source: str = "headroom-copilot-auth:/tmp/copilot_auth.json:token-exchange",
    confidence: str = "copilot-token-exchange",
    refresh_oauth_token: str | None = None,
    api_token_expires_at: float | None = None,
) -> CopilotSubscriptionTokenResolution:
    return CopilotSubscriptionTokenResolution(
        token=token,
        source=source,
        confidence=confidence,
        api_url=api_url,
        token_fingerprint="sha256:0123456789ab",
        refresh_oauth_token=refresh_oauth_token,
        api_token_expires_at=api_token_expires_at,
    )


@pytest.fixture
def wrap_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[types.ModuleType, click.Group]:
    headroom_pkg = sys.modules.get("headroom")
    saved_headroom_cli_attr = (
        headroom_pkg.cli if headroom_pkg is not None and hasattr(headroom_pkg, "cli") else None
    )
    saved_modules = {
        name: sys.modules.get(name)
        for name in ("headroom.cli", "headroom.cli.main", "headroom.cli.wrap")
    }

    fake_main_module = types.ModuleType("headroom.cli.main")
    fake_main_module.main = click.Group()
    sys.modules["headroom.cli.main"] = fake_main_module
    sys.modules.pop("headroom.cli", None)
    sys.modules.pop("headroom.cli.wrap", None)

    wrap_cli = importlib.import_module("headroom.cli.wrap")
    monkeypatch.setattr(wrap_cli, "_check_proxy", lambda _port: False)
    # The subscription lane lists Copilot's models to pick a wire; keep tests offline.
    monkeypatch.setattr(wrap_cli, "fetch_copilot_models", lambda _url, _token: None)

    try:
        yield wrap_cli, fake_main_module.main
    finally:
        for name in ("headroom.cli.wrap", "headroom.cli.main", "headroom.cli"):
            sys.modules.pop(name, None)
        for name, module in saved_modules.items():
            if module is not None:
                sys.modules[name] = module
        if saved_modules["headroom.cli"] is not None:
            cli_pkg = saved_modules["headroom.cli"]
            if saved_modules["headroom.cli.main"] is not None:
                cli_pkg.main = saved_modules["headroom.cli.main"]
            if saved_modules["headroom.cli.wrap"] is not None:
                cli_pkg.wrap = saved_modules["headroom.cli.wrap"]
        if headroom_pkg is not None:
            if saved_headroom_cli_attr is None:
                if hasattr(headroom_pkg, "cli"):
                    delattr(headroom_pkg, "cli")
            else:
                headroom_pkg.cli = saved_headroom_cli_attr


def test_wrap_copilot_auto_anthropic_sets_provider_env(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-dummy")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--", "--model", "claude-sonnet-4-20250514"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "anthropic"
    assert env["COPILOT_PROVIDER_BASE_URL"] == f"http://127.0.0.1:8787{_expected_project_prefix()}"
    assert "COPILOT_PROVIDER_WIRE_API" not in env
    assert captured["agent_type"] == "copilot"
    assert captured["tool_label"] == "COPILOT"
    assert captured["args"] == ("--model", "claude-sonnet-4-20250514")


def test_wrap_copilot_openai_backend_sets_completions_env(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "copilot",
                "--backend",
                "anyllm",
                "--anyllm-provider",
                "groq",
                "--region",
                "us-central1",
                "--",
                "--model",
                "gpt-4o",
            ],
        )

    assert result.exit_code == 0, result.output

    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_BASE_URL"] == (
        f"http://127.0.0.1:8787{_expected_project_prefix()}/v1"
    )
    assert env["COPILOT_PROVIDER_WIRE_API"] == "completions"


def test_wrap_copilot_byok_rejects_auto_model_before_launch(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")

    def fail_launch_tool(**_kwargs: object) -> None:
        raise AssertionError("_launch_tool must not run with --model auto in BYOK mode")

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fail_launch_tool),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "copilot",
                "--provider-type",
                "openai",
                "--",
                "--model",
                "auto",
            ],
        )

    assert result.exit_code == 1
    assert "'--model auto' is not supported in Copilot BYOK mode" in result.output
    assert "Use a concrete model" in result.output


def test_wrap_copilot_auto_detects_running_proxy_backend(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._check_proxy", return_value=True),
        patch("headroom.cli.wrap._detect_running_proxy_backend", return_value="anyllm"),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--", "--model", "gpt-4o"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_BASE_URL"] == (
        f"http://127.0.0.1:8787{_expected_project_prefix()}/v1"
    )
    assert env["COPILOT_PROVIDER_WIRE_API"] == "completions"


def test_wrap_copilot_prefers_existing_oauth_session(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-dummy")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"):
        with patch("headroom.cli.wrap.resolve_client_bearer_token", return_value="gho-existing"):
            with patch("headroom.cli.wrap.has_oauth_auth", return_value=True):
                with patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool):
                    result = runner.invoke(
                        main,
                        ["wrap", "copilot", "--", "--model", "claude-sonnet-4.6"],
                    )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_API_URL"] == f"http://127.0.0.1:8787{_expected_project_prefix()}"
    assert "COPILOT_PROVIDER_TYPE" not in env
    assert "COPILOT_PROVIDER_BASE_URL" not in env
    assert "COPILOT_PROVIDER_WIRE_API" not in env
    assert "COPILOT_PROVIDER_BEARER_TOKEN" not in env
    assert env["GITHUB_COPILOT_API_URL"] == DEFAULT_API_URL
    assert env["OPENAI_TARGET_API_URL"] == DEFAULT_API_URL
    assert "COPILOT_PROVIDER_API_KEY" not in env
    assert captured["openai_api_url"] == DEFAULT_API_URL
    assert "COPILOT_AUTH_MODE=github-native" in captured["env_vars_display"]


@pytest.mark.parametrize(
    ("model", "expected_wire_api"),
    [
        ("gpt-5.4", "responses"),
        ("gpt-4.1", "completions"),
    ],
)
def test_wrap_copilot_oauth_defaults_wire_api_for_selected_model(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    expected_wire_api: str,
) -> None:
    """Implicit OAuth leaves wire selection to Copilot's native router."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.resolve_client_bearer_token", return_value="gho-existing"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--no-rtk", "--", "--model", model],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert "COPILOT_PROVIDER_WIRE_API" not in env
    assert env["COPILOT_API_URL"].startswith("http://127.0.0.1:8787")


@pytest.mark.parametrize("wire_api", ["completions", "responses"])
def test_wrap_copilot_oauth_honors_existing_wire_api(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
    wire_api: str,
) -> None:
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    monkeypatch.setenv("COPILOT_PROVIDER_WIRE_API", wire_api)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.resolve_client_bearer_token", return_value="gho-existing"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--no-rtk", "--", "--model", "gpt-5.4"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert "COPILOT_PROVIDER_WIRE_API" not in env
    assert env["COPILOT_API_URL"].startswith("http://127.0.0.1:8787")


def test_wrap_copilot_subscription_uses_github_auth_without_provider_key(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    for var in ("COPILOT_PROVIDER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GITHUB_COPILOT_API_TOKEN", "stale-parent-token")
    monkeypatch.setenv("GITHUB_COPILOT_REFRESH_OAUTH_TOKEN", "stale-parent-refresh")
    monkeypatch.setenv("GITHUB_COPILOT_API_TOKEN_EXPIRES_AT", "1")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution(),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription"],
        )

    assert result.exit_code == 0, result.output
    assert "Copilot BYOK requires a model" not in result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_BASE_URL"] == (
        f"http://127.0.0.1:8787{_expected_project_prefix()}/v1"
    )
    assert env["COPILOT_PROVIDER_WIRE_API"] == "completions"
    assert env["COPILOT_PROVIDER_BEARER_TOKEN"] == "gho-existing"
    assert "COPILOT_PROVIDER_API_KEY" not in env
    assert captured["openai_api_url"] == DEFAULT_API_URL


def test_wrap_copilot_subscription_defaults_to_responses_for_reasoning_model(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("gho-existing"),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--", "--model", "gpt-5.4"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_WIRE_API"] == "responses"
    assert "COPILOT_PROVIDER_WIRE_API=responses" in captured["env_vars_display"]


def test_wrap_copilot_subscription_keeps_gpt4_on_completions(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subscription routing must not blanket-promote every model to the responses
    API: a non-reasoning model such as gpt-4.1 still defaults to ``completions``.
    The provider-helper unit tests cover the wire-API decision in isolation; this
    exercises the full CLI path (args -> subscription resolution -> launch env) so
    the default can't silently regress to ``responses`` for GPT-4 traffic.
    """
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("gho-existing"),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--", "--model", "gpt-4.1"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_WIRE_API"] == "completions"


def _run_subscription_wire(
    runner: CliRunner,
    wrap_cli: types.ModuleType,
    main: click.Group,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model: str,
    models: list[dict[str, object]] | None,
    extra_args: tuple[str, ...] = (),
    env_wire: str | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Launch ``wrap copilot --subscription --model <model>``; return (wire, /models calls)."""
    _clear_copilot_env(monkeypatch)
    if env_wire is None:
        monkeypatch.delenv("COPILOT_PROVIDER_WIRE_API", raising=False)
    else:
        monkeypatch.setenv("COPILOT_PROVIDER_WIRE_API", env_wire)
    calls: list[tuple[str, str]] = []

    def fake_fetch(api_url: str, token: str) -> list[dict[str, object]] | None:
        calls.append((api_url, token))
        return models

    monkeypatch.setattr(wrap_cli, "fetch_copilot_models", fake_fetch)
    captured: dict[str, object] = {}
    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("gho-existing"),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=captured.update),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", *extra_args, "--", "--model", model],
        )
    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    return env["COPILOT_PROVIDER_WIRE_API"], calls


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna"])
def test_wrap_copilot_subscription_gpt6_without_models_list_uses_responses(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    """Copilot serves GPT-6.x only on /responses; chat/completions answers 400."""
    wrap_cli, main = wrap_modules
    wire, _calls = _run_subscription_wire(
        runner, wrap_cli, main, monkeypatch, model=model, models=None
    )
    assert wire == "responses"


def test_wrap_copilot_subscription_wire_follows_models_supported_endpoints(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The /models entry decides, even for a model no family rule knows."""
    wrap_cli, main = wrap_modules
    models: list[dict[str, object]] = [
        {"id": "grok-4.7", "supported_endpoints": ["/responses"]},
        {"id": "claude-sonnet-5.5", "supported_endpoints": ["/v1/messages", "/chat/completions"]},
    ]
    wire, calls = _run_subscription_wire(
        runner, wrap_cli, main, monkeypatch, model="grok-4.7", models=models
    )
    assert wire == "responses"
    assert calls == [(DEFAULT_API_URL, "gho-existing")]
    wire, _calls = _run_subscription_wire(
        runner, wrap_cli, main, monkeypatch, model="claude-sonnet-5.5", models=models
    )
    assert wire == "completions"


def test_wrap_copilot_subscription_explicit_wire_beats_models_list(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrap_cli, main = wrap_modules
    models: list[dict[str, object]] = [{"id": "gpt-6.1-sol", "supported_endpoints": ["/responses"]}]
    wire, calls = _run_subscription_wire(
        runner,
        wrap_cli,
        main,
        monkeypatch,
        model="gpt-6.1-sol",
        models=models,
        extra_args=("--wire-api", "completions"),
    )
    assert wire == "completions"
    assert calls == []

    wire, calls = _run_subscription_wire(
        runner,
        wrap_cli,
        main,
        monkeypatch,
        model="gpt-6.1-sol",
        models=models,
        env_wire="completions",
    )
    assert wire == "completions"
    assert calls == []


def test_wrap_copilot_subscription_allows_explicit_responses_wire_api(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("gho-existing"),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            [
                "wrap",
                "copilot",
                "--subscription",
                "--wire-api",
                "responses",
                "--",
                "--model",
                "gpt-5.4",
            ],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_WIRE_API"] == "responses"


def test_wrap_copilot_subscription_pins_validated_token_for_proxy(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--subscription` must hand the *validated* token to the proxy.

    The proxy honours ``GITHUB_COPILOT_API_TOKEN``; the wrapper passes the
    resolved token as the ``copilot_api_token`` launch argument so the proxy
    pins exactly it (rather than re-discovering a possibly different,
    unvalidated token). The token rides the launch arg, never the child env or
    the parent's global ``os.environ``. This guards the deterministic handoff.
    """
    _wrap_cli, main = wrap_modules
    for var in ("COPILOT_PROVIDER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    business_api = "https://api.business.githubcopilot.com"
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs: object) -> None:
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution(
                "gho-validated",
                api_url=business_api,
                refresh_oauth_token="gho-refresh",
                api_token_expires_at=1234567890.0,
            ),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription"],
            env={
                "GITHUB_COPILOT_API_TOKEN": "stale-parent-token",
                "GITHUB_COPILOT_REFRESH_OAUTH_TOKEN": "stale-parent-refresh",
                "GITHUB_COPILOT_API_TOKEN_EXPIRES_AT": "1",
            },
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    # The validated token is handed to the proxy as an explicit launch
    # argument — not via the child env, not via the parent's os.environ.
    assert captured["copilot_api_token"] == "gho-validated"
    assert captured["copilot_refresh_oauth_token"] == "gho-refresh"
    assert captured["copilot_api_token_expires_at"] == 1234567890.0
    assert "GITHUB_COPILOT_API_TOKEN" not in env
    assert "GITHUB_COPILOT_REFRESH_OAUTH_TOKEN" not in env
    assert "GITHUB_COPILOT_API_TOKEN_EXPIRES_AT" not in env
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"
    assert env["COPILOT_PROVIDER_BEARER_TOKEN"] == "gho-validated"
    assert env["GITHUB_COPILOT_USE_TOKEN_EXCHANGE"] == "false"
    assert env["OPENAI_TARGET_API_URL"] == business_api
    assert captured["openai_api_url"] == business_api
    assert "COPILOT_PROVIDER_API_KEY" not in env
    # The secret must never be echoed to the terminal.
    assert "gho-validated" not in result.output


def test_wrap_copilot_subscription_requires_reusable_auth(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
) -> None:
    _wrap_cli, main = wrap_modules
    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.resolve_subscription_bearer_token_details", return_value=None),
    ):
        result = runner.invoke(main, ["wrap", "copilot", "--subscription"])

    assert result.exit_code != 0
    assert "subscription mode requires a reusable GitHub/Copilot bearer token" in result.output
    assert "headroom copilot-auth login" in result.output


def test_wrap_copilot_subscription_rejects_translated_backend(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
) -> None:
    _wrap_cli, main = wrap_modules
    with patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--backend", "anyllm"],
        )

    assert result.exit_code != 0
    assert "cannot be combined with translated backends" in result.output


def test_wrap_copilot_subscription_rejects_anthropic_provider_type(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
) -> None:
    _wrap_cli, main = wrap_modules
    with patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--provider-type", "anthropic"],
        )

    assert result.exit_code != 0
    assert "do not combine it with --provider-type anthropic" in result.output


def test_wrap_copilot_translated_backend_still_requires_byok(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    # The point of the test is that BYOK is required even with `--backend
    # anyllm`, but the BYOK check only fires when no provider key is in
    # the environment. The test runs against the real `os.environ`, so
    # explicitly clear every key the CLI checks first.
    for var in (
        "COPILOT_PROVIDER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "MISTRAL_API_KEY",
        "TOGETHER_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    with patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"):
        with patch("headroom.cli.wrap.has_oauth_auth", return_value=True):
            result = runner.invoke(
                main,
                [
                    "wrap",
                    "copilot",
                    "--backend",
                    "anyllm",
                    "--",
                    "--model",
                    "gpt-4o",
                ],
            )

    assert result.exit_code == 1
    assert "Copilot BYOK mode requires a provider API key" in result.output


def test_wrap_copilot_rejects_wire_api_for_anthropic_provider(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
) -> None:
    _wrap_cli, main = wrap_modules
    with patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"):
        result = runner.invoke(
            main,
            [
                "wrap",
                "copilot",
                "--wire-api",
                "responses",
                "--",
                "--model",
                "claude-sonnet-4-20250514",
            ],
        )

    assert result.exit_code != 0
    assert "--wire-api is only valid" in result.output


def test_wrap_copilot_rejects_responses_for_translated_backends(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
) -> None:
    _wrap_cli, main = wrap_modules
    with patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"):
        result = runner.invoke(
            main,
            [
                "wrap",
                "copilot",
                "--backend",
                "anyllm",
                "--wire-api",
                "responses",
                "--",
                "--model",
                "gpt-4o",
            ],
        )

    assert result.exit_code != 0
    assert "not supported with translated backends" in result.output


def test_wrap_copilot_clears_stale_wire_api_in_anthropic_mode(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wrap_cli, main = wrap_modules
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-dummy")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--", "--model", "claude-sonnet-4-20250514"],
            env={
                "COPILOT_PROVIDER_WIRE_API": "responses",
                "ANTHROPIC_API_KEY": "sk-test-dummy",
            },
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_TYPE"] == "anthropic"
    assert "COPILOT_PROVIDER_WIRE_API" not in env


def test_wrap_copilot_fails_when_binary_missing(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
) -> None:
    _wrap_cli, main = wrap_modules
    with patch("headroom.cli.wrap.shutil.which", return_value=None):
        result = runner.invoke(main, ["wrap", "copilot", "--", "--model", "gpt-4o"])

    assert result.exit_code == 1
    assert "'copilot' not found in PATH" in result.output
    assert "Install GitHub Copilot CLI" in result.output


def test_unwrap_copilot_stops_proxy(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`unwrap copilot` stops the local proxy on the requested port.

    Copilot is env-var wrapped, so there is no config to restore — stopping the
    proxy (and reporting it) is the whole contract.
    """
    _wrap_cli, main = wrap_modules
    monkeypatch.chdir(tmp_path)

    with patch(
        "headroom.cli.wrap._stop_local_proxy_for_unwrap",
        return_value="stopped",
    ) as stop_proxy:
        result = runner.invoke(main, ["unwrap", "copilot", "--port", "9999"])

    assert result.exit_code == 0, result.output
    stop_proxy.assert_called_once_with(9999)
    assert "Stopped local Headroom proxy on port 9999" in result.output


def test_unwrap_copilot_leaves_user_instruction_file_untouched(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user-authored copilot-instructions.md is never rewritten or deleted."""
    _wrap_cli, main = wrap_modules
    monkeypatch.chdir(tmp_path)
    instructions = tmp_path / ".github" / "copilot-instructions.md"
    instructions.parent.mkdir()
    instructions.write_text("Keep user guidance.\n", encoding="utf-8")

    result = runner.invoke(main, ["unwrap", "copilot", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert instructions.read_text(encoding="utf-8") == "Keep user guidance.\n"


# ---------------------------------------------------------------------------
# Regression suite for #610 — GitHub Copilot endpoint routing per auth mode.
#
# 0.23.0 (commit f4dff9b) re-pointed the *shared* OAuth branch away from the
# generic https://api.githubcopilot.com to the account-specific endpoints.api
# host returned by /copilot_internal/user, and made resolve_copilot_api_url()
# ignore the GITHUB_COPILOT_API_URL override whenever a token resolves. For
# individual-plan users that broke newer models (gpt-5.4) on the responses API
# that had worked on 0.22.4. The pre-existing oauth test passed only because it
# left _fetch_copilot_user_info unmocked — the network call fails in CI, so
# resolve_copilot_api_url() fell back to the generic host and the real-world
# success path was never exercised. These tests mock a *successful* user-info
# response (the real world) so the routing for every auth mode is locked.
# ---------------------------------------------------------------------------

_ACCOUNT_USER_INFO = {"endpoints": {"api": "https://api.individual.githubcopilot.com"}}


def _clear_copilot_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "COPILOT_PROVIDER_API_KEY",
        "COPILOT_PROVIDER_BEARER_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_COPILOT_API_TOKEN",
        "GITHUB_COPILOT_API_URL",
        "GITHUB_COPILOT_API_TOKEN_EXPIRES_AT",
        "GITHUB_COPILOT_ENTERPRISE_URL",
        "GITHUB_COPILOT_ENTERPRISE_DOMAIN",
        "GITHUB_COPILOT_REFRESH_OAUTH_TOKEN",
        "GITHUB_COPILOT_TOKEN",
        "GITHUB_COPILOT_GITHUB_TOKEN",
        "COPILOT_MODEL",
        "COPILOT_PROVIDER_MODEL_ID",
        "COPILOT_PROVIDER_WIRE_API",
    ):
        monkeypatch.delenv(var, raising=False)


def test_wrap_copilot_oauth_keeps_generic_endpoint_when_account_advertised(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#610: non-subscription OAuth must route to the generic Copilot endpoint
    even when /copilot_internal/user advertises an account-specific host. The
    account host (api.individual.githubcopilot.com) does not serve newer models
    such as gpt-5.4 on the responses API — exactly what regressed after 0.22.4.
    """
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.resolve_client_bearer_token", return_value="gho-oauth"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.copilot_auth._fetch_copilot_user_info", return_value=_ACCOUNT_USER_INFO),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(main, ["wrap", "copilot", "--", "--model", "gpt-5.4"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert "COPILOT_PROVIDER_BEARER_TOKEN" not in env
    assert env["COPILOT_API_URL"].startswith("http://127.0.0.1:8787")
    assert captured["openai_api_url"] == DEFAULT_API_URL
    assert env["OPENAI_TARGET_API_URL"] == DEFAULT_API_URL
    assert env["GITHUB_COPILOT_API_URL"] == DEFAULT_API_URL


def test_wrap_copilot_implicit_oauth_stays_generic_and_does_no_account_lookup(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The implicit OAuth lane performs no user-info or token-exchange lookup at
    launch, so it cannot see a plan host and always routes to the generic host.
    Pinned so the guide's split between the lanes stays true: an Enterprise seat
    that needs its plan host must use --subscription or wrap vscode."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    enterprise = {"endpoints": {"api": "https://api.enterprise.githubcopilot.com"}}
    user_info = MagicMock(return_value=enterprise)
    exchange = MagicMock(return_value={"token": "copilot-api", **enterprise})

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.resolve_client_bearer_token", return_value="gho-oauth"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.copilot_auth._fetch_copilot_user_info", user_info),
        patch(
            "headroom.copilot_auth.CopilotTokenProvider._exchange_token_sync",
            staticmethod(exchange),
        ),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(main, ["wrap", "copilot", "--", "--model", "gpt-5.4"])

    assert result.exit_code == 0, result.output
    assert captured["openai_api_url"] == DEFAULT_API_URL
    # The lane never asks GitHub which host the seat is on: neither the
    # user-info lookup nor the token exchange that would advertise the
    # Enterprise host is consulted.
    assert user_info.call_count == 0
    assert exchange.call_count == 0


def test_wrap_copilot_oauth_honors_api_url_override(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GITHUB_COPILOT_API_URL escape hatch must be honored even when a token
    resolves and user-info advertises a different host (it was silently lost)."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    monkeypatch.setenv("GITHUB_COPILOT_API_URL", "https://proxy.internal.example.com")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.resolve_client_bearer_token", return_value="gho-oauth"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.copilot_auth._fetch_copilot_user_info", return_value=_ACCOUNT_USER_INFO),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(main, ["wrap", "copilot", "--", "--model", "gpt-5.4"])

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert captured["openai_api_url"] == "https://proxy.internal.example.com"
    assert env["OPENAI_TARGET_API_URL"] == "https://proxy.internal.example.com"


def test_wrap_copilot_byok_never_resolves_copilot_endpoint(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BYOK (provider key, no OAuth) routes to the model provider through the
    proxy and must never resolve the Copilot hosted endpoint. It was unaffected
    by #610 — this pins that independence so a future change can't entangle it.
    """
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    monkeypatch.setenv("COPILOT_PROVIDER_API_KEY", "sk-test-dummy")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    def tripwire(*_args, **_kwargs):  # noqa: ANN002,ANN003
        raise AssertionError("BYOK must not resolve the Copilot hosted endpoint")

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap.resolve_copilot_api_url", side_effect=tripwire),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--provider-type", "openai", "--", "--model", "gpt-4o"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert captured["openai_api_url"] is None
    assert env["COPILOT_PROVIDER_TYPE"] == "openai"


def test_wrap_copilot_subscription_uses_resolved_subscription_endpoint(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Subscription mode uses the endpoint returned with the resolved token."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    business_api = "https://api.business.githubcopilot.com"
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("copilot-api", api_url=business_api),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.copilot_auth._fetch_copilot_user_info", return_value=_ACCOUNT_USER_INFO),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--", "--model", "gpt-5.4"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    assert captured["openai_api_url"] == business_api
    assert env["OPENAI_TARGET_API_URL"] == business_api
    assert env["COPILOT_PROVIDER_BEARER_TOKEN"] == "copilot-api"


def test_wrap_copilot_subscription_honours_advertised_enterprise_host(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An Enterprise seat routes to the host its token exchange advertised; a
    firewall on GitHub's subscription-based routing allows only that host."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch(
            "headroom.copilot_auth.iter_oauth_token_candidates",
            return_value=[
                types.SimpleNamespace(
                    token="gho-oauth",
                    source="headroom-copilot-auth:/tmp/copilot_auth.json",
                    confidence="copilot-oauth",
                    validate_for_subscription=True,
                )
            ],
        ),
        patch(
            "headroom.copilot_auth.CopilotTokenProvider._exchange_token_sync",
            staticmethod(
                lambda _headers: {
                    "token": "copilot-api",
                    "expires_at": 9999999999,
                    "endpoints": {"api": "https://api.enterprise.githubcopilot.com"},
                }
            ),
        ),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--", "--model", "gpt-5.4"],
        )

    assert result.exit_code == 0, result.output
    env = captured["env"]
    assert isinstance(env, dict)
    enterprise_api = "https://api.enterprise.githubcopilot.com"
    assert captured["openai_api_url"] == enterprise_api
    assert env["OPENAI_TARGET_API_URL"] == enterprise_api
    assert env["GITHUB_COPILOT_API_URL"] == enterprise_api


def test_wrap_copilot_subscription_honors_api_url_override(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enterprise / data-residency accounts that require a dedicated host pin it
    via GITHUB_COPILOT_API_URL — the override must flow through --subscription."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    monkeypatch.setenv("GITHUB_COPILOT_API_URL", "https://api.enterprise.example.com")
    captured: dict[str, object] = {}

    def fake_launch_tool(**kwargs):  # noqa: ANN003
        captured.update(kwargs)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution(
                "gho-sub",
                api_url="https://api.enterprise.example.com",
                source="env:GITHUB_COPILOT_API_TOKEN",
                confidence="explicit-api-token",
            ),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=True),
        patch("headroom.cli.wrap._launch_tool", side_effect=fake_launch_tool),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--", "--model", "gpt-5.4"],
        )

    assert result.exit_code == 0, result.output
    assert captured["openai_api_url"] == "https://api.enterprise.example.com"


def test_resolve_copilot_api_url_ignores_user_info_and_never_calls_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unit lock for #610: routing is override -> generic and must NOT depend on a
    user-info lookup. Even with a token in hand and user-info advertising an
    account host, the generic host is returned and no network call is made."""
    from headroom import copilot_auth

    monkeypatch.delenv("GITHUB_COPILOT_API_URL", raising=False)
    with patch.object(copilot_auth, "_fetch_copilot_user_info") as fetch:
        assert copilot_auth.resolve_copilot_api_url("gho-real") == copilot_auth.DEFAULT_API_URL
    fetch.assert_not_called()

    monkeypatch.setenv("GITHUB_COPILOT_API_URL", "https://pin.example.com")
    with patch.object(copilot_auth, "_fetch_copilot_user_info") as fetch:
        assert copilot_auth.resolve_copilot_api_url("gho-real") == "https://pin.example.com"
    fetch.assert_not_called()


def _running_passthrough_health(openai_api_url: str) -> dict[str, object]:
    """A /health payload for a running passthrough proxy targeting ``openai_api_url``."""
    import headroom.cli.wrap as wrap_mod

    return {
        "version": wrap_mod._HEADROOM_VERSION,
        "runtime": {"websocket_sessions": {"active_sessions": 0, "active_relay_tasks": 0}},
        "config": {
            "pid": "12345",
            "memory": False,
            "learn": False,
            "code_graph": False,
            "backend": "passthrough",
            "openai_api_url": openai_api_url,
            "anthropic_api_url": None,
            "mode": "cache",
        },
    }


def test_wrap_copilot_reuses_detected_passthrough_gateway_and_preserves_destination(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A running passthrough gateway must be reused with its gateway, not default routing."""
    wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    for var in (
        "HEADROOM_BACKEND",
        "OPENAI_TARGET_API_URL",
        "ANTHROPIC_TARGET_API_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    gateway = "https://gateway.example/v1"
    health = _running_passthrough_health(gateway)
    config = health["config"]

    monkeypatch.setattr(wrap_cli, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_cli, "_detect_running_proxy_backend", lambda _port: "passthrough")
    monkeypatch.setattr(wrap_cli, "_query_proxy_health", lambda _port: health)
    monkeypatch.setattr(wrap_cli, "_query_proxy_config", lambda _port: config)
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_register_proxy_client", lambda *a, **kw: None)
    monkeypatch.setattr(wrap_cli, "_unregister_proxy_client", lambda *a, **kw: None)
    monkeypatch.setattr(
        wrap_cli,
        "_kill_proxy_by_pid",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("running gateway must not be killed")
        ),
    )
    monkeypatch.setattr(
        wrap_cli,
        "_start_proxy",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("a default-routed proxy must not start")
        ),
    )

    ensure_calls: list[dict[str, object]] = []
    real_ensure_proxy = wrap_cli._ensure_proxy

    def spy_ensure_proxy(port: int, no_proxy: bool, **kwargs: object):  # noqa: ANN202
        ensure_calls.append(kwargs)
        return real_ensure_proxy(port, no_proxy, **kwargs)

    monkeypatch.setattr(wrap_cli, "_ensure_proxy", spy_ensure_proxy)
    launched: dict[str, object] = {}

    def fake_run(cmd, env=None, **kwargs):  # noqa: ANN001, ANN003
        launched["cmd"] = cmd
        launched["env"] = env
        return subprocess.CompletedProcess(cmd, 0)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="copilot"),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch.object(wrap_cli.subprocess, "run", side_effect=fake_run),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--wire-api", "responses", "--", "--model", "example-model"],
        )

    assert result.exit_code == 0, result.output
    assert ensure_calls
    assert ensure_calls[0]["backend"] == "passthrough"
    assert ensure_calls[0]["openai_api_url"] == gateway
    assert "Proxy already running" in result.output
    assert launched["env"]["COPILOT_PROVIDER_TYPE"] == "openai"
    assert launched["env"]["COPILOT_PROVIDER_WIRE_API"] == "responses"


def test_wrap_copilot_subscription_no_proxy_refuses_mismatched_passthrough_gateway(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--subscription --no-proxy fails closed when the listener targets another host."""
    _wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    other_host = "https://other.example/v1"
    health = _running_passthrough_health(other_host)

    def fail_launch(**_kwargs: object) -> None:
        raise AssertionError("mismatched subscription listener must not launch")

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("gho-existing"),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._check_proxy", return_value=True),
        patch("headroom.cli.wrap._detect_running_proxy_backend", return_value="passthrough"),
        patch("headroom.cli.wrap._query_proxy_health", return_value=health),
        patch("headroom.cli.wrap._query_proxy_config", return_value=health["config"]),
        patch("headroom.cli.wrap._launch_tool", side_effect=fail_launch),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--no-proxy", "--", "--model", "gpt-4.1"],
        )

    assert result.exit_code != 0
    assert "forwards OpenAI-compatible traffic to" in result.output
    assert other_host in result.output
    assert DEFAULT_API_URL in result.output


def test_wrap_copilot_subscription_no_proxy_accepts_matching_github_endpoint(
    runner: CliRunner,
    wrap_modules: tuple[types.ModuleType, click.Group],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--subscription --no-proxy reuses a passthrough listener aimed at GitHub's host."""
    wrap_cli, main = wrap_modules
    _clear_copilot_env(monkeypatch)
    health = _running_passthrough_health(DEFAULT_API_URL)
    captured: dict[str, object] = {}

    monkeypatch.setattr(wrap_cli, "_check_proxy", lambda _port: True)

    with (
        patch("headroom.cli.wrap.shutil.which", return_value="copilot"),
        patch(
            "headroom.cli.wrap.resolve_subscription_bearer_token_details",
            return_value=_subscription_resolution("gho-existing"),
        ),
        patch("headroom.cli.wrap.has_oauth_auth", return_value=False),
        patch("headroom.cli.wrap._detect_running_proxy_backend", return_value="passthrough"),
        patch("headroom.cli.wrap._query_proxy_health", return_value=health),
        patch("headroom.cli.wrap._query_proxy_config", return_value=health["config"]),
        patch("headroom.cli.wrap._launch_tool", side_effect=captured.update),
    ):
        result = runner.invoke(
            main,
            ["wrap", "copilot", "--subscription", "--no-proxy", "--", "--model", "gpt-4.1"],
        )

    assert result.exit_code == 0, result.output
    assert captured["openai_api_url"] == DEFAULT_API_URL
    assert captured["backend"] == "passthrough"
    env = captured["env"]
    assert isinstance(env, dict)
    assert env["COPILOT_PROVIDER_BEARER_TOKEN"] == "gho-existing"
    assert env["COPILOT_PROVIDER_WIRE_API"] == "completions"
