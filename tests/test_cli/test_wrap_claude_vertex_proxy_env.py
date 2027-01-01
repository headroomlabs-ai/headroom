"""Claude wrap cloud-provider (Vertex, Foundry, Bedrock) handoff tests."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from headroom.cli import wrap as wrap_mod
from headroom.cli.main import main
from headroom.providers.claude.runtime import claude_effective_env
from headroom.providers.registry import DEFAULT_VERTEX_API_URL


class _Completed:
    returncode = 0


class _FakeProxyProcess:
    returncode = None

    def poll(self) -> None:
        return None

    def kill(self) -> None:
        return None


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _clear_claude_mode_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_VERTEX_BASE_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "ANTHROPIC_FOUNDRY_RESOURCE",
        "HEADROOM_CLAUDE_PROJECT_SETTINGS",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "VERTEX_TARGET_API_URL",
        # Issue #1779: these put Claude Code on a non-subscription auth path, so
        # the Remote Control gate warning must not fire. Clear them so the
        # plain-mode RC-warning assertion is deterministic regardless of the
        # ambient environment the test runs in.
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        # The RC sibling note reflects the resolved ENABLE_TOOL_SEARCH mode;
        # clear any ambient value so the default-session assertions hold.
        "ENABLE_TOOL_SEARCH",
    ):
        monkeypatch.delenv(key, raising=False)


def _invoke_wrap_claude(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    *,
    env: dict[str, str],
    extra_args: tuple[str, ...] = (),
    actual_port: int | None = None,
    setup: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], str]:
    captured: dict[str, Any] = {}

    _clear_claude_mode_env(monkeypatch)
    monkeypatch.setattr(wrap_mod.shutil, "which", lambda _name: "/usr/bin/claude")
    monkeypatch.setattr(wrap_mod, "_register_proxy_client", lambda _port, session_token=None: None)
    monkeypatch.setattr(
        wrap_mod, "_unregister_proxy_client", lambda _port, session_token=None: None
    )
    monkeypatch.setattr(wrap_mod, "_make_cleanup", lambda _holder, _port: lambda: None)
    monkeypatch.setattr(wrap_mod.signal, "signal", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(wrap_mod, "_push_runtime_env", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(wrap_mod, "_setup_coding_compressor", lambda *_args, **_kwargs: None)

    def fake_write_base_url(*args: object, **kwargs: object) -> None:
        captured["write_base_url_args"] = args
        captured["write_base_url_kwargs"] = kwargs

    monkeypatch.setattr(wrap_mod, "_write_claude_wrap_base_url", fake_write_base_url)
    monkeypatch.setattr(wrap_mod, "_restore_claude_wrap_base_url", lambda *_args, **_kwargs: None)

    def fake_write_tool_search(value: str, **kwargs: object) -> None:
        captured["write_tool_search_value"] = value
        captured["write_tool_search_kwargs"] = kwargs

    monkeypatch.setattr(wrap_mod, "_write_claude_wrap_tool_search", fake_write_tool_search)
    monkeypatch.setattr(wrap_mod, "_restore_claude_wrap_tool_search", lambda *_a, **_k: None)
    monkeypatch.setattr(wrap_mod, "_print_telemetry_notice", lambda: None)

    def fake_ensure_proxy(*args: object, **kwargs: object) -> tuple[None, int]:
        captured["ensure_args"] = args
        captured["ensure_kwargs"] = kwargs
        captured["proxy_environ"] = dict(os.environ)
        if actual_port is not None:
            return None, actual_port
        return None, args[0] if args else 8787

    def fake_run(cmd: list[str], *, env: dict[str, str]) -> _Completed:
        captured["child_cmd"] = cmd
        captured["child_env"] = env
        return _Completed()

    monkeypatch.setattr(wrap_mod, "_ensure_proxy", fake_ensure_proxy)
    # Issue #1779: pin the detected Claude Code version to the gated release so
    # the plain-mode RC warning is deterministic without shelling out to a real
    # `claude --version` (which would otherwise hit the child-launch fake_run).
    monkeypatch.setattr(wrap_mod, "detect_claude_code_version", lambda *_a, **_k: (2, 1, 196))
    monkeypatch.setattr(wrap_mod.subprocess, "run", fake_run)

    # Isolate cwd: the wrap flow writes .claude/settings.local.json (selfheal
    # hook, stale-marker check) relative to cwd, and with shutil.which patched
    # above a run from the repo root would poison the real repo settings with a
    # "/usr/bin/claude wrap selfheal" hook.
    with runner.isolated_filesystem():
        if setup is not None:
            setup()
        result = runner.invoke(
            main,
            [
                "wrap",
                "claude",
                "--no-mcp",
                "--no-tokensave",
                "--no-serena",
                *extra_args,
            ],
            env=env,
        )

    assert result.exit_code == 0, result.output
    return captured, result.output


def test_wrap_claude_plain_mode_warns_about_remote_control_gate(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # -v restores the full #1779 explanation (#3426 made it opt-in).
    captured, output = _invoke_wrap_claude(runner, monkeypatch, env={}, extra_args=("-v",))

    assert captured["child_cmd"] == ["/usr/bin/claude"]
    assert "Remote Control" in output
    assert "wrapped Claude session's ANTHROPIC_BASE_URL" in output
    # Issue #1779: the warning is accurate (deterministic, names /rc) and
    # co-reports the sibling base-URL gates (#746 / #1158).
    assert "2.1.196" in output
    assert "/rc" in output
    assert "may hide" not in output
    assert "#746" in output and "#1158" in output


def test_wrap_claude_exports_actual_proxy_port(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env={}, actual_port=8788)

    assert captured["child_env"]["HEADROOM_PORT"] == "8788"
    assert captured["child_env"]["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:8788")


def test_wrap_claude_plain_mode_api_key_auth_skips_remote_control_warning(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #1779: an API-key (PAYG) session never had Remote Control, so the
    # gate warning must not fire even in plain proxy mode.
    _captured, output = _invoke_wrap_claude(
        runner, monkeypatch, env={"ANTHROPIC_API_KEY": "sk-ant-api-xxx"}
    )
    assert "Remote Control" not in output


def test_wrap_claude_rejects_conflicting_auth_before_proxy_mutation(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_claude_mode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    user_settings = tmp_path / "user-settings.json"
    user_settings.write_text('{"env":{"ANTHROPIC_AUTH_TOKEN":"token-value"}}', encoding="utf-8")
    monkeypatch.setattr(wrap_mod, "claude_user_settings_path", lambda: user_settings)
    monkeypatch.setattr(wrap_mod.shutil, "which", lambda _name: "/usr/bin/claude")
    proxy_calls: list[int] = []
    monkeypatch.setattr(
        wrap_mod,
        "_register_proxy_client",
        lambda port, session_token=None: proxy_calls.append(port),
    )

    result = runner.invoke(
        main,
        ["wrap", "claude", "--no-mcp", "--no-tokensave", "--no-serena"],
        env={"ANTHROPIC_API_KEY": "api-value"},
    )

    assert result.exit_code != 0
    assert "both ANTHROPIC_API_KEY" in result.output
    assert "shell environment" in result.output
    assert str(user_settings) in result.output
    assert "api-value" not in result.output
    assert "token-value" not in result.output
    assert proxy_calls == []


def test_wrap_claude_includes_shared_project_settings_in_auth_precedence(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_claude_mode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    user_settings = tmp_path / "user-settings.json"
    user_settings.write_text("{}", encoding="utf-8")
    project_dir = tmp_path / ".claude"
    project_dir.mkdir()
    shared_settings = project_dir / "settings.json"
    shared_settings.write_text('{"env":{"ANTHROPIC_AUTH_TOKEN":"token-value"}}', encoding="utf-8")
    monkeypatch.setattr(wrap_mod, "claude_user_settings_path", lambda: user_settings)
    monkeypatch.setattr(wrap_mod.shutil, "which", lambda _name: "/usr/bin/claude")

    result = runner.invoke(
        main,
        ["wrap", "claude", "--no-mcp", "--no-tokensave", "--no-serena"],
        env={"ANTHROPIC_API_KEY": "api-value"},
    )

    assert result.exit_code != 0
    assert str(shared_settings) in result.output
    assert "api-value" not in result.output
    assert "token-value" not in result.output


def test_wrap_claude_sibling_note_accurate_under_1m_and_tool_search_optouts(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #1779 accuracy under opt-ins: with --1m the note must not advise
    # adding --1m again, and with --tool-search false it must not claim
    # deferral is kept on — nor may the #746 banner line say "kept on".
    _captured, output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={},
        extra_args=("-v", "--1m", "--tool-search", "false"),
    )
    assert "already restored via --1m" in output
    assert "restore with `headroom wrap claude --1m`" not in output
    assert "OFF for this session" in output
    assert "DISABLED per your setting" in output
    assert "kept on" not in output


def test_wrap_claude_1m_adds_suffix_to_passthrough_model_flag(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # #2915: Claude Code's --model CLI flag outranks ANTHROPIC_MODEL, so with
    # both --1m and an explicit --model the env-var [1m] suffix is shadowed and
    # the window silently caps at 200k. The wrapper must add the suffix to the
    # pass-through flag so the 1M window actually activates.
    captured, output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={},
        extra_args=("--1m", "--model", "opusplan"),
    )
    assert captured["child_cmd"] == ["/usr/bin/claude", "--model", "opusplan[1m]"]
    # The banner reports what actually takes effect, not the shadowed env value.
    assert "--model opusplan[1m]" in output


def test_wrap_claude_1m_adds_suffix_to_equals_model_flag(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={},
        extra_args=("--1m", "--model=opusplan"),
    )
    assert captured["child_cmd"] == ["/usr/bin/claude", "--model=opusplan[1m]"]


def test_wrap_claude_1m_without_model_flag_still_uses_env(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No pass-through --model: ANTHROPIC_MODEL carries the suffix as before, and
    # the launched command is untouched.
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env={}, extra_args=("--1m",))
    assert captured["child_cmd"] == ["/usr/bin/claude"]
    assert captured["child_env"]["ANTHROPIC_MODEL"].endswith("[1m]")


def test_wrap_claude_tool_search_banner_line_still_accurate_when_active(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default session: deferral is on, and both the #746 banner line and the
    # RC sibling note say so (full wording under -v, #3426).
    _captured, output = _invoke_wrap_claude(runner, monkeypatch, env={}, extra_args=("-v",))
    assert "on-demand tool loading kept on" in output
    assert "keeps it on for this session" in output
    assert "DISABLED per your setting" not in output
    assert "write_tool_search_value" not in _captured


def test_wrap_claude_foundry_keeps_disabled_tool_search_process_local_by_default(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured, output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_FOUNDRY_BASE_URL": "https://tenant.services.ai.azure.com/anthropic",
        },
    )

    assert captured["child_env"]["ENABLE_TOOL_SEARCH"] == "false"
    assert "write_tool_search_value" not in captured
    # Foundry's default turns deferral off without a --tool-search flag, so the
    # compact line must not blame the user's setting (#3426).
    assert "On-demand tool loading: off (this session)" in output
    assert "kept on" not in output


def test_wrap_claude_default_banner_is_compact(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #3426: without -v the RC notice and the #746 line are one line each,
    # and the long explanation / sibling note / env-var trailer are omitted.
    _captured, output = _invoke_wrap_claude(runner, monkeypatch, env={})
    assert (
        "Remote Control (/rc) is disabled while routed through Headroom — run `claude` "
        "directly (no wrap) for sessions that need it."
    ) in output
    assert "On-demand tool loading: kept on (this session)" in output
    assert "Same base-URL gate" not in output
    assert "ENABLE_TOOL_SEARCH=" not in output
    assert "issue #746" not in output


def test_wrap_claude_compact_tool_search_off_line(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    _captured, output = _invoke_wrap_claude(
        runner, monkeypatch, env={}, extra_args=("--tool-search", "false")
    )
    assert "On-demand tool loading: off (this session)" in output
    assert "kept on" not in output


def test_proxy_status_line_keeps_own_signature_and_names_port_once() -> None:
    # The status helper must not inherit _ensure_proxy_unlocked's metadata via
    # a stray @wraps; _ensure_proxy is the function that should carry it.
    import inspect

    assert wrap_mod._proxy_status_line.__name__ == "_proxy_status_line"
    assert list(inspect.signature(wrap_mod._proxy_status_line).parameters) == [
        "status",
        "port",
    ]
    assert wrap_mod._ensure_proxy.__wrapped__ is wrap_mod._ensure_proxy_unlocked
    assert "learn" in inspect.signature(wrap_mod._ensure_proxy).parameters

    line = wrap_mod._proxy_status_line("Proxy ready", 8787)
    assert line == "  Proxy ready — dashboard: http://127.0.0.1:8787/dashboard"
    assert line.count("127.0.0.1:8787") == 1


def test_wrap_claude_foundry_project_settings_opt_in_persists_disabled_tool_search(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_FOUNDRY_BASE_URL": "https://tenant.services.ai.azure.com/anthropic",
        },
        extra_args=("--project-settings",),
    )

    assert captured["write_tool_search_value"] == "false"


def test_wrap_claude_vertex_passes_custom_base_url_to_proxy_before_child_redirect(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_vertex_url = "https://vertex-gateway.internal/custom/v1"

    captured, output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_BASE_URL": custom_vertex_url,
        },
    )

    # Issue #1779: Vertex sessions authenticate with cloud IAM and never had
    # Remote Control — the RC gate warning must not fire in this mode.
    assert "Remote Control" not in output

    ensure_kwargs = captured["ensure_kwargs"]
    child_env = captured["child_env"]
    assert ensure_kwargs["vertex_api_url"] == custom_vertex_url
    assert ensure_kwargs["clear_vertex_api_url"] is False
    assert ensure_kwargs["anthropic_api_url"] is None
    assert child_env["ANTHROPIC_VERTEX_BASE_URL"] == "http://127.0.0.1:8787"
    assert "write_base_url_kwargs" not in captured


def test_wrap_claude_vertex_target_env_beats_anthropic_vertex_base_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_BASE_URL": "https://client-gateway.example.com/vertex/v1",
            "VERTEX_TARGET_API_URL": "https://proxy-gateway.example.com/vertex/v1",
        },
    )

    ensure_kwargs = captured["ensure_kwargs"]
    child_env = captured["child_env"]
    assert ensure_kwargs["vertex_api_url"] == "https://proxy-gateway.example.com/vertex/v1"
    assert ensure_kwargs["clear_vertex_api_url"] is False
    assert child_env["ANTHROPIC_VERTEX_BASE_URL"] == "http://127.0.0.1:8787"


@pytest.mark.parametrize(
    "env",
    [
        {"CLAUDE_CODE_USE_VERTEX": "1"},
        {
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_BASE_URL": DEFAULT_VERTEX_API_URL,
        },
        {
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_BASE_URL": "http://127.0.0.1:8787",
        },
        {
            "CLAUDE_CODE_USE_VERTEX": "1",
            "VERTEX_TARGET_API_URL": "http://127.0.0.1:8787",
        },
    ],
)
def test_wrap_claude_vertex_default_or_absent_base_url_does_not_force_vertex_target(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env=env)

    ensure_kwargs = captured["ensure_kwargs"]
    child_env = captured["child_env"]
    assert ensure_kwargs["vertex_api_url"] is None
    assert ensure_kwargs["clear_vertex_api_url"] is True
    assert child_env["ANTHROPIC_VERTEX_BASE_URL"] == "http://127.0.0.1:8787"


def test_wrap_claude_foundry_proxy_env_uses_process_environment_only_by_default(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    foundry_url = "https://my-resource.services.ai.azure.com/anthropic"

    captured, output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_FOUNDRY_BASE_URL": foundry_url,
        },
    )

    # Issue #1779: Foundry sessions authenticate with Azure credentials and
    # never had Remote Control — the RC gate warning must not fire.
    assert "Remote Control" not in output

    ensure_kwargs = captured["ensure_kwargs"]
    child_env = captured["child_env"]
    assert ensure_kwargs["anthropic_api_url"] == foundry_url
    assert ensure_kwargs["vertex_api_url"] is None
    assert child_env["ANTHROPIC_FOUNDRY_BASE_URL"] == "http://127.0.0.1:8787/anthropic"
    assert "write_base_url_kwargs" not in captured


def test_write_vertex_mode_sets_vertex_key(tmp_path: Path) -> None:
    path = tmp_path / ".claude" / "settings.local.json"

    previous = wrap_mod._write_claude_wrap_base_url(
        "http://127.0.0.1:8787",
        vertex_mode=True,
        settings_path=path,
    )

    assert previous is None
    payload = path.read_text(encoding="utf-8")
    assert '"ANTHROPIC_VERTEX_BASE_URL": "http://127.0.0.1:8787"' in payload
    assert "ANTHROPIC_BASE_URL" not in payload


def test_restore_vertex_mode_restores_previous_vertex_key(tmp_path: Path) -> None:
    path = tmp_path / ".claude" / "settings.local.json"
    wrap_mod._write_claude_wrap_base_url(
        "http://127.0.0.1:8787",
        vertex_mode=True,
        settings_path=path,
    )

    wrap_mod._restore_claude_wrap_base_url(
        "https://existing-gateway.example.com/vertex/v1",
        vertex_mode=True,
        settings_path=path,
    )

    payload = path.read_text(encoding="utf-8")
    assert (
        '"ANTHROPIC_VERTEX_BASE_URL": "https://existing-gateway.example.com/vertex/v1"' in payload
    )


def test_start_proxy_sets_vertex_target_env_for_proxy_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_proc = _FakeProxyProcess()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod.time, "sleep", lambda _seconds: None)

    def fake_popen(cmd: list[str], **kwargs: object) -> _FakeProxyProcess:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return fake_proc

    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    proc = wrap_mod._start_proxy(
        8787,
        agent_type="claude",
        vertex_api_url="https://vertex-gateway.internal/custom",
    )

    assert proc is fake_proc
    assert captured["cmd"][-2:] == [
        "--vertex-api-url",
        "https://vertex-gateway.internal/custom",
    ]
    proxy_env = captured["kwargs"]["env"]
    assert proxy_env["VERTEX_TARGET_API_URL"] == "https://vertex-gateway.internal/custom"


def test_start_proxy_marks_subprocess_as_wrap_owned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wrap-spawned proxies carry HEADROOM_WRAP_OWNED=1 for the orphan watchdog."""
    fake_proc = _FakeProxyProcess()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod.time, "sleep", lambda _seconds: None)

    def fake_popen(cmd: list[str], **kwargs: object) -> _FakeProxyProcess:
        captured["kwargs"] = kwargs
        return fake_proc

    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    proc = wrap_mod._start_proxy(8787, agent_type="codex")

    assert proc is fake_proc
    assert captured["kwargs"]["env"]["HEADROOM_WRAP_OWNED"] == "1"


def test_start_proxy_clears_inherited_vertex_target_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_proc = _FakeProxyProcess()
    captured: dict[str, Any] = {}

    monkeypatch.setenv("VERTEX_TARGET_API_URL", "http://127.0.0.1:8787")
    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod.time, "sleep", lambda _seconds: None)

    def fake_popen(cmd: list[str], **kwargs: object) -> _FakeProxyProcess:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return fake_proc

    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    proc = wrap_mod._start_proxy(8787, agent_type="claude", clear_vertex_api_url=True)

    assert proc is fake_proc
    assert "--vertex-api-url" not in captured["cmd"]
    proxy_env = captured["kwargs"]["env"]
    assert "VERTEX_TARGET_API_URL" not in proxy_env


def test_start_proxy_sets_pythonsafepath_to_avoid_cwd_shadow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`python -m headroom.cli` prepends the launch cwd to sys.path, so running
    wrap from a directory that contains a `headroom/` folder (a clone of this
    repo) shadows the installed wheel with the raw source tree, which has no
    compiled `headroom._core`, and the proxy dies importing it (#2793). The
    subprocess env must set PYTHONSAFEPATH=1 to disable that cwd prepend."""
    fake_proc = _FakeProxyProcess()
    captured: dict[str, Any] = {}

    monkeypatch.setattr(wrap_mod, "_get_log_path", lambda port=None: tmp_path / "proxy.log")
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: True)
    monkeypatch.setattr(wrap_mod.time, "sleep", lambda _seconds: None)

    def fake_popen(cmd: list[str], **kwargs: object) -> _FakeProxyProcess:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return fake_proc

    monkeypatch.setattr(wrap_mod.subprocess, "Popen", fake_popen)

    proc = wrap_mod._start_proxy(8787, agent_type="claude")

    assert proc is fake_proc
    assert captured["kwargs"]["env"]["PYTHONSAFEPATH"] == "1"
    # Still launched as a module of the installed package.
    assert captured["cmd"][:5] == [
        wrap_mod.sys.executable,
        "-P",
        "-m",
        "headroom.cli",
        "proxy",
    ]


def test_ensure_proxy_restarts_idle_proxy_for_vertex_api_url_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    health = {
        "version": wrap_mod._HEADROOM_VERSION,
        "runtime": {"websocket_sessions": {"active_sessions": 0, "active_relay_tasks": 0}},
        "config": {
            "pid": "12345",
            "memory": False,
            "learn": False,
            "code_graph": False,
            "vertex_api_url": "https://old-gateway.example.com/vertex/v1",
        },
    }

    monkeypatch.setattr(wrap_mod, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: len(calls) == 0)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: health)
    monkeypatch.setattr(wrap_mod, "_port_bind_error", lambda _port: None)
    monkeypatch.setattr(wrap_mod, "_live_proxy_clients", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        wrap_mod,
        "_kill_proxy_by_pid",
        lambda pid, port: calls.append(("kill", pid, port)) or True,
    )
    monkeypatch.setattr(
        wrap_mod,
        "_start_proxy",
        lambda *args, **kwargs: calls.append(("start", args, kwargs)),
    )

    proc, actual_port = wrap_mod._ensure_proxy(
        8787,
        False,
        vertex_api_url="https://new-gateway.example.com/vertex/v1",
    )

    assert proc is None
    assert actual_port == 8787
    assert calls[0] == ("kill", 12345, 8787)
    assert calls[1][0] == "start"
    assert calls[1][2]["vertex_api_url"] == "https://new-gateway.example.com/vertex/v1"


def test_ensure_proxy_restarts_idle_proxy_to_clear_vertex_api_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    health = {
        "version": wrap_mod._HEADROOM_VERSION,
        "runtime": {"websocket_sessions": {"active_sessions": 0, "active_relay_tasks": 0}},
        "config": {
            "pid": "12345",
            "memory": False,
            "learn": False,
            "code_graph": False,
            "vertex_api_url": "https://old-gateway.example.com/vertex/v1",
        },
    }

    monkeypatch.setattr(wrap_mod, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_mod, "_check_proxy", lambda _port: len(calls) == 0)
    monkeypatch.setattr(wrap_mod, "_query_proxy_health", lambda _port: health)
    monkeypatch.setattr(wrap_mod, "_port_bind_error", lambda _port: None)
    monkeypatch.setattr(wrap_mod, "_live_proxy_clients", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        wrap_mod,
        "_kill_proxy_by_pid",
        lambda pid, port: calls.append(("kill", pid, port)) or True,
    )
    monkeypatch.setattr(
        wrap_mod,
        "_start_proxy",
        lambda *args, **kwargs: calls.append(("start", args, kwargs)),
    )

    proc, actual_port = wrap_mod._ensure_proxy(8787, False, clear_vertex_api_url=True)

    assert proc is None
    assert actual_port == 8787
    assert calls[0] == ("kill", 12345, 8787)
    assert calls[1][0] == "start"
    assert calls[1][2]["vertex_api_url"] is None
    assert calls[1][2]["clear_vertex_api_url"] is True


def _bedrock_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    user_env: dict[str, str] | None = None,
    managed: str | None = None,
) -> None:
    """Point the user and managed settings at temp files, and undo AWS env lifts."""
    user = tmp_path / "user-settings.json"
    user.write_text(json.dumps({"env": user_env or {}}), encoding="utf-8")
    managed_path = tmp_path / "managed-settings.json"
    if managed is not None:
        managed_path.write_text(managed, encoding="utf-8")
    monkeypatch.setattr(wrap_mod, "claude_user_settings_path", lambda: user)
    monkeypatch.setattr(wrap_mod, "_claude_managed_settings_path", lambda: managed_path)
    for key in (*wrap_mod._CLAUDE_BEDROCK_AWS_KEYS, "HEADROOM_REGION", "HEADROOM_BACKEND"):
        monkeypatch.setenv(key, "unset")  # record the original so the lift is undone
        monkeypatch.delenv(key)


def _session_override(child_cmd: list[str]) -> dict[str, str]:
    """The env block of the --settings override wrap put first, or {}."""
    if child_cmd[1:2] != ["--settings"]:
        return {}
    try:
        return json.loads(child_cmd[2])["env"]
    except (json.JSONDecodeError, KeyError):
        return {}


def _assert_routed_override(captured: dict, *, placeholder: bool) -> None:
    override = _session_override(captured["child_cmd"])
    expected = {
        "CLAUDE_CODE_USE_BEDROCK": "0",
        "CLAUDE_CODE_USE_VERTEX": "0",
        "CLAUDE_CODE_USE_FOUNDRY": "0",
        "ANTHROPIC_BASE_URL": captured["child_env"]["ANTHROPIC_BASE_URL"],
    }
    if placeholder:
        expected["ANTHROPIC_AUTH_TOKEN"] = "headroom-bedrock"
    assert override == expected
    assert override["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")


def _claude_sees(captured: dict, user_env: dict[str, str]) -> dict[str, str]:
    """The env Claude Code resolves: child env < user settings < --settings override."""
    effective = claude_effective_env(
        ("shell", captured["child_env"]),
        ("user", user_env),
        ("--settings", _session_override(captured["child_cmd"])),
    )
    return {key: value for key, (value, _source) in effective.items()}


def test_wrap_claude_bedrock_from_shell_routes_through_the_bedrock_backend(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path)
    captured, output = _invoke_wrap_claude(
        runner, monkeypatch, env={"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "us-west-2"}
    )

    assert captured["ensure_kwargs"]["backend"] == "bedrock"
    assert captured["ensure_kwargs"]["region"] == "us-west-2"
    child = captured["child_env"]
    assert child["CLAUDE_CODE_USE_BEDROCK"] == "0"
    assert child["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
    assert child["ANTHROPIC_AUTH_TOKEN"]
    _assert_routed_override(captured, placeholder=True)
    assert len(captured["child_cmd"]) == 3
    assert "Bedrock mode" in output


def test_wrap_claude_bedrock_set_in_user_settings_is_overridden_for_the_session(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The flag and AWS settings live only in ~/.claude/settings.json, which
    # Claude Code obeys over the shell.
    _bedrock_settings(
        monkeypatch,
        tmp_path,
        user_env={
            "CLAUDE_CODE_USE_BEDROCK": "true",
            "AWS_PROFILE": "bedrock-sso",
            "AWS_REGION": "us-west-2",
            "ANTHROPIC_API_KEY": "sk-ant-dummy",
        },
    )
    captured, output = _invoke_wrap_claude(runner, monkeypatch, env={})

    assert captured["ensure_kwargs"]["backend"] == "bedrock"
    assert captured["ensure_kwargs"]["region"] == "us-west-2"
    assert captured["proxy_environ"]["AWS_PROFILE"] == "bedrock-sso"
    _assert_routed_override(captured, placeholder=False)
    # A credential is already configured; adding another would conflict.
    assert "ANTHROPIC_AUTH_TOKEN" not in captured["child_env"]
    assert "CLAUDE_CODE_USE_BEDROCK=true from" in output


def test_wrap_claude_bedrock_aws_key_cleared_in_settings_is_cleared_for_the_proxy(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(
        monkeypatch, tmp_path, user_env={"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_PROFILE": ""}
    )
    captured, _output = _invoke_wrap_claude(
        runner, monkeypatch, env={"AWS_PROFILE": "shell-profile"}
    )

    assert "AWS_PROFILE" not in captured["proxy_environ"]


def test_wrap_claude_bedrock_region_flag_beats_aws_region(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path)
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={"CLAUDE_CODE_USE_BEDROCK": "1", "AWS_REGION": "us-west-2"},
        extra_args=("--region", "eu-west-1"),
    )

    assert captured["ensure_kwargs"]["region"] == "eu-west-1"


def test_wrap_claude_bedrock_wins_over_vertex_like_claude_code(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path, user_env={"CLAUDE_CODE_USE_BEDROCK": "1"})
    captured, output = _invoke_wrap_claude(runner, monkeypatch, env={"CLAUDE_CODE_USE_VERTEX": "1"})

    assert captured["ensure_kwargs"]["backend"] == "bedrock"
    assert "ANTHROPIC_VERTEX_BASE_URL" not in captured["child_env"]
    assert "Bedrock mode" in output


@pytest.mark.parametrize(
    ("env", "extra_args", "managed", "reason"),
    [
        ({}, (), '{"env":{"CLAUDE_CODE_USE_BEDROCK":"1"}}', "ask your admin"),
        ({"ANTHROPIC_BEDROCK_BASE_URL": "https://gw.example"}, (), None, "gateway"),
        ({"CLAUDE_CODE_SKIP_BEDROCK_AUTH": "1"}, (), None, "gateway"),
        ({}, ("--no-proxy",), None, "--no-proxy"),
        ({}, ("--backend", "anthropic"), None, "'anthropic'"),
        ({"HEADROOM_BACKEND": "anyllm"}, (), None, "'anyllm'"),
        ({}, ("--", "--settings", "mine.json"), None, "your own --settings"),
        ({}, (), '{"env":{"CLAUDE_CODE_USE_VERTEX":"1"}}', "CLAUDE_CODE_USE_VERTEX is set"),
        ({}, (), '{"env":{"ANTHROPIC_BASE_URL":"https://x.test"}}', "ANTHROPIC_BASE_URL is set"),
    ],
)
def test_wrap_claude_bedrock_it_cannot_route_is_left_alone_with_a_warning(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: dict[str, str],
    extra_args: tuple[str, ...],
    managed: str | None,
    reason: str,
) -> None:
    managed_sets_bedrock = managed is not None and "CLAUDE_CODE_USE_BEDROCK" in managed
    _bedrock_settings(
        monkeypatch,
        tmp_path,
        user_env={} if managed_sets_bedrock else {"CLAUDE_CODE_USE_BEDROCK": "1"},
        managed=managed,
    )
    captured, output = _invoke_wrap_claude(runner, monkeypatch, env=env, extra_args=extra_args)

    assert _session_override(captured["child_cmd"]) == {}
    assert "CLAUDE_CODE_USE_BEDROCK" not in captured["child_env"]
    assert "Headroom will see none of its traffic" in output
    assert reason in output


def test_wrap_claude_unreadable_managed_settings_warns_instead_of_failing(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path, managed="{not json")
    captured, output = _invoke_wrap_claude(runner, monkeypatch, env={})

    assert captured["child_cmd"] == ["/usr/bin/claude"]
    assert "could not read" in output


def test_wrap_claude_bedrock_skips_project_settings(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path, user_env={"CLAUDE_CODE_USE_BEDROCK": "1"})
    captured, output = _invoke_wrap_claude(
        runner, monkeypatch, env={}, extra_args=("--project-settings",)
    )

    assert "write_base_url_args" not in captured
    assert "Skipping project-local Claude settings in Bedrock mode" in output


def test_wrap_claude_bedrock_flag_cleared_by_settings_is_not_bedrock(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path, user_env={"CLAUDE_CODE_USE_BEDROCK": "0"})
    captured, output = _invoke_wrap_claude(
        runner, monkeypatch, env={"CLAUDE_CODE_USE_BEDROCK": "1"}
    )

    assert captured["ensure_kwargs"]["backend"] is None
    assert captured["child_cmd"] == ["/usr/bin/claude"]
    assert "Bedrock" not in output


@pytest.mark.parametrize(
    ("shell_env", "user_env"),
    [
        # Vertex or Foundry left on in any layer would win once Bedrock is off.
        ({"CLAUDE_CODE_USE_VERTEX": "1"}, {"CLAUDE_CODE_USE_BEDROCK": "1"}),
        ({}, {"CLAUDE_CODE_USE_BEDROCK": "1", "CLAUDE_CODE_USE_FOUNDRY": "1"}),
        # A settings base URL outranks the shell's proxy URL.
        ({}, {"CLAUDE_CODE_USE_BEDROCK": "1", "ANTHROPIC_BASE_URL": "https://x.invalid"}),
    ],
    ids=["shell_vertex", "settings_foundry", "settings_base_url"],
)
def test_wrap_claude_bedrock_session_override_beats_every_lower_layer(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shell_env: dict[str, str],
    user_env: dict[str, str],
) -> None:
    _bedrock_settings(monkeypatch, tmp_path, user_env=user_env)
    captured, output = _invoke_wrap_claude(runner, monkeypatch, env=shell_env)

    assert captured["ensure_kwargs"]["backend"] == "bedrock"
    _assert_routed_override(captured, placeholder=True)
    assert captured["child_env"]["CLAUDE_CODE_USE_VERTEX"] == "0"
    assert captured["child_env"]["CLAUDE_CODE_USE_FOUNDRY"] == "0"
    assert "Bedrock mode" in output


@pytest.mark.parametrize(
    ("shell_env", "cleared"),
    [
        ({"ANTHROPIC_API_KEY": "sk-ant-shell"}, {"ANTHROPIC_API_KEY": ""}),
        ({"ANTHROPIC_AUTH_TOKEN": "shell-token"}, {"ANTHROPIC_AUTH_TOKEN": ""}),
        (
            {"ANTHROPIC_API_KEY": "sk-ant-shell"},
            {"ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": ""},
        ),
    ],
    ids=["api_key_cleared", "auth_token_cleared", "both_keys_cleared"],
)
def test_wrap_claude_bedrock_credential_cleared_by_settings_still_gets_the_placeholder(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shell_env: dict[str, str],
    cleared: dict[str, str],
) -> None:
    user_env = {"CLAUDE_CODE_USE_BEDROCK": "1", **cleared}
    _bedrock_settings(monkeypatch, tmp_path, user_env=user_env)
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env=shell_env)

    sees = _claude_sees(captured, user_env)
    assert sees["ANTHROPIC_AUTH_TOKEN"] == "headroom-bedrock"
    assert "ANTHROPIC_API_KEY" not in sees
    assert "ANTHROPIC_API_KEY" not in captured["child_env"]
    _assert_routed_override(captured, placeholder=True)


@pytest.mark.parametrize(
    "mode_env",
    [
        {"CLAUDE_CODE_USE_VERTEX": "0"},
        {"CLAUDE_CODE_USE_VERTEX": "false"},
        {"CLAUDE_CODE_USE_FOUNDRY": "0", "ANTHROPIC_FOUNDRY_RESOURCE": "my-resource"},
    ],
)
def test_wrap_claude_cloud_flag_set_off_routes_through_anthropic_base_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode_env: dict[str, str]
) -> None:
    # Claude Code treats "0"/"false" as off and sends the session to
    # ANTHROPIC_BASE_URL, so that is where the proxy must be.
    _bedrock_settings(monkeypatch, tmp_path)
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env=mode_env)

    child_env = captured["child_env"]
    assert child_env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert "ANTHROPIC_VERTEX_BASE_URL" not in child_env
    assert "ANTHROPIC_FOUNDRY_BASE_URL" not in child_env
    assert captured["ensure_kwargs"]["anthropic_api_url"] is None


def test_foundry_flag_set_off_keeps_the_default_tool_search_mode() -> None:
    env = {"CLAUDE_CODE_USE_FOUNDRY": "0"}

    assert wrap_mod._configure_tool_search_env(env, None) == wrap_mod._TOOL_SEARCH_DEFAULT


def test_wrap_claude_vertex_on_in_settings_wins_over_shell_off(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Claude Code obeys ~/.claude/settings.json over the shell, so it stays in
    # Vertex mode and reads the Vertex base URL.
    _bedrock_settings(monkeypatch, tmp_path, user_env={"CLAUDE_CODE_USE_VERTEX": "1"})
    captured, _output = _invoke_wrap_claude(
        runner, monkeypatch, env={"CLAUDE_CODE_USE_VERTEX": "0"}
    )

    assert captured["child_env"]["ANTHROPIC_VERTEX_BASE_URL"] == "http://127.0.0.1:8787"


def test_wrap_claude_foundry_on_in_settings_wins_over_shell_off(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _bedrock_settings(monkeypatch, tmp_path, user_env={"CLAUDE_CODE_USE_FOUNDRY": "1"})
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={"CLAUDE_CODE_USE_FOUNDRY": "0", "ANTHROPIC_FOUNDRY_RESOURCE": "my-resource"},
    )

    child_env = captured["child_env"]
    assert child_env["ANTHROPIC_FOUNDRY_BASE_URL"].startswith("http://127.0.0.1:8787")
    assert child_env["ENABLE_TOOL_SEARCH"] == wrap_mod._TOOL_SEARCH_FOUNDRY_DEFAULT


@pytest.mark.parametrize("shell_flag", [None, "0"])
def test_wrap_claude_foundry_resource_in_settings_wins_over_shell(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    shell_flag: str | None,
) -> None:
    # Claude Code takes the flag and the resource from its settings over the
    # shell, so the proxy must forward to the settings resource.
    _bedrock_settings(
        monkeypatch,
        tmp_path,
        user_env={"CLAUDE_CODE_USE_FOUNDRY": "1", "ANTHROPIC_FOUNDRY_RESOURCE": "prod"},
    )
    env = {"ANTHROPIC_FOUNDRY_RESOURCE": "dev"}
    if shell_flag is not None:
        env["CLAUDE_CODE_USE_FOUNDRY"] = shell_flag
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env=env)

    assert captured["ensure_kwargs"]["anthropic_api_url"] == wrap_mod._foundry_upstream_url("prod")
    assert captured["child_env"]["ANTHROPIC_FOUNDRY_BASE_URL"] == "http://127.0.0.1:8787/anthropic"


def test_wrap_claude_foundry_skips_its_own_stale_loopback_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A wrap that crashed can leave its loopback URL behind; forwarding to it
    # would send the proxy's requests back to itself.
    _bedrock_settings(
        monkeypatch,
        tmp_path,
        user_env={
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_FOUNDRY_BASE_URL": "http://127.0.0.1:8787/anthropic",
            "ANTHROPIC_FOUNDRY_RESOURCE": "prod",
        },
    )
    captured, _output = _invoke_wrap_claude(runner, monkeypatch, env={})

    assert captured["ensure_kwargs"]["anthropic_api_url"] == wrap_mod._foundry_upstream_url("prod")


def _persist_crashed_project_wrap(original: str, *, replaced_with: str | None = None) -> None:
    """Leave what a crashed ``--project-settings`` wrap on port 8787 leaves behind."""
    settings = Path.cwd() / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(
        json.dumps({"env": {"ANTHROPIC_FOUNDRY_BASE_URL": original}}), encoding="utf-8"
    )
    _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
        wrap_mod._foundry_proxy_url("http://127.0.0.1:8787"),
        foundry_mode=True,
        settings_path=settings,
        port=8787,
    )
    assert wrap_mod._read_wrap_marker(settings)["previous"] == original
    if replaced_with is not None:
        settings.write_text(
            json.dumps({"env": {"ANTHROPIC_FOUNDRY_BASE_URL": replaced_with}}), encoding="utf-8"
        )


_REAL_WRITE_CLAUDE_WRAP_BASE_URL = wrap_mod._write_claude_wrap_base_url
_FOUNDRY_SHELL_GATEWAY_ENV = {
    "CLAUDE_CODE_USE_FOUNDRY": "1",
    "ANTHROPIC_FOUNDRY_BASE_URL": "https://gateway.example/anthropic",
    "ANTHROPIC_FOUNDRY_RESOURCE": "prod",
}


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("https://project.example/anthropic", "https://project.example/anthropic"),
        ("", None),  # an explicitly empty original clears the shell gateway
    ],
)
def test_wrap_claude_foundry_crashed_wrap_uses_the_recorded_original(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    original: str,
    expected: str | None,
) -> None:
    # The upstream must be the value the crashed wrap recorded before writing,
    # not whatever the shell has underneath.
    _bedrock_settings(monkeypatch, tmp_path)
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env=_FOUNDRY_SHELL_GATEWAY_ENV,
        extra_args=("--project-settings",),
        setup=lambda: _persist_crashed_project_wrap(original),
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == (
        expected or wrap_mod._foundry_upstream_url("prod")
    )


def test_wrap_claude_foundry_keeps_a_gateway_that_replaced_a_crashed_wraps_url(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The user pointed the project at a local gateway after the crash: that URL
    # is not the one wrap recorded writing, so it is the user's and wins.
    _bedrock_settings(monkeypatch, tmp_path)
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env=_FOUNDRY_SHELL_GATEWAY_ENV,
        extra_args=("--project-settings",),
        setup=lambda: _persist_crashed_project_wrap(
            "https://project.example/anthropic",
            replaced_with="http://127.0.0.1:4000/anthropic",
        ),
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == "http://127.0.0.1:4000/anthropic"


@pytest.mark.parametrize(
    ("marker_state", "expected"),
    [
        # A marker wrap signed: its recorded original stands in for the URL.
        ("signed", "https://project.example/anthropic"),
        # Without a valid signature the marker is not wrap's, so neither its
        # port nor its "previous" is used and the shell gateway is selected.
        ("unsigned", "https://gateway.example/anthropic"),
        ("tampered", "https://gateway.example/anthropic"),
    ],
)
def test_wrap_claude_foundry_uses_only_a_signed_marker_for_the_original(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    marker_state: str,
    expected: str,
) -> None:
    # With no owner record, the marker's "previous" is the only recorded
    # original. It may be trusted only when wrap's signature still matches.
    _bedrock_settings(monkeypatch, tmp_path)

    def crashed_wrap_with_marker_only() -> None:
        _persist_crashed_project_wrap("https://project.example/anthropic")
        settings = Path.cwd() / ".claude" / "settings.local.json"
        wrap_mod._wrap_owners_path(settings).unlink()
        marker_path = wrap_mod._wrap_marker_path(settings)
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        assert wrap_mod._wrap_marker_is_trusted(settings, marker)
        if marker_state == "unsigned":
            del marker["sig"]
        elif marker_state == "tampered":
            marker["previous"] = "https://attacker.example/anthropic"
        marker_path.write_text(json.dumps(marker), encoding="utf-8")

    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env=_FOUNDRY_SHELL_GATEWAY_ENV,
        extra_args=("--project-settings",),
        setup=crashed_wrap_with_marker_only,
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == expected


def test_wrap_claude_foundry_skips_the_url_of_a_sibling_wrap_that_exited(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Owner A writes the Foundry URL on 8787, owner B rewrites it on 8788, then B
    # exits while A still runs: the marker and the settings URL move to A. That
    # URL is still wrap's, so a third wrap must select the original project
    # gateway, not a wrap proxy.
    _bedrock_settings(monkeypatch, tmp_path)
    key = "ANTHROPIC_FOUNDRY_BASE_URL"
    real_pid = os.getpid()
    pid = [real_pid]
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))

    def sibling_exited() -> None:
        settings = Path.cwd() / ".claude" / "settings.local.json"
        settings.parent.mkdir()
        settings.write_text(
            json.dumps({"env": {key: "https://project.example/anthropic"}}), encoding="utf-8"
        )
        for owner, port in ((1111, 8787), (2222, 8788)):
            pid[0] = owner
            _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
                wrap_mod._foundry_proxy_url(f"http://127.0.0.1:{port}"),
                foundry_mode=True,
                settings_path=settings,
                port=port,
            )
        release = wrap_mod._release_wrap_key(settings, key)
        wrap_mod._rehome_wrap_marker(
            settings, key=key, survivor=release.survivor, original=release.original
        )
        assert wrap_mod._read_wrap_marker(settings)["port"] == 8787
        assert json.loads(settings.read_text(encoding="utf-8"))["env"][key].startswith(
            "http://127.0.0.1:8787"
        )
        pid[0] = real_pid

    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env=_FOUNDRY_SHELL_GATEWAY_ENV,
        extra_args=("--project-settings",),
        actual_port=8789,
        setup=sibling_exited,
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == "https://project.example/anthropic"


def test_wrap_claude_foundry_keeps_the_original_after_a_sibling_exits_and_the_owner_crashes(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Wraps on 8787 and 8788 share the key; 8788 exits, then 8787 crashes and
    # leaves 8788's URL in the file. A third wrap on 8789 cleans up the stale
    # marker and claims the key, then crashes too. The project gateway must
    # still be the recorded original, so a fourth wrap selects it rather than a
    # stopped proxy.
    _bedrock_settings(monkeypatch, tmp_path)
    key = "ANTHROPIC_FOUNDRY_BASE_URL"
    gateway = "https://project.example/anthropic"
    real_pid = os.getpid()
    pid = [real_pid]
    alive = {real_pid}
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda p: p in alive)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))

    def write_as(owner: int, port: int, settings: Path) -> None:
        pid[0] = owner
        alive.add(owner)
        _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
            wrap_mod._foundry_proxy_url(f"http://127.0.0.1:{port}"),
            foundry_mode=True,
            settings_path=settings,
            port=port,
        )

    def owner_crashed_after_sibling_exit() -> None:
        settings = Path.cwd() / ".claude" / "settings.local.json"
        settings.parent.mkdir()
        settings.write_text(json.dumps({"env": {key: gateway}}), encoding="utf-8")
        write_as(1111, 8787, settings)
        write_as(2222, 8788, settings)
        release = wrap_mod._release_wrap_key(settings, key)
        wrap_mod._rehome_wrap_marker(
            settings, key=key, survivor=release.survivor, original=release.original
        )
        alive.discard(2222)
        alive.discard(1111)  # 8787 crashes without cleaning up

        pid[0] = 3333
        alive.add(3333)
        wrap_mod._check_and_clear_stale_wrap_marker(settings, key=key)
        write_as(3333, 8789, settings)
        alive.discard(3333)  # the third wrap crashes too

        assert wrap_mod._read_wrap_owners(settings)[key]["original"] == gateway
        pid[0] = real_pid

    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env=_FOUNDRY_SHELL_GATEWAY_ENV,
        extra_args=("--project-settings",),
        actual_port=8790,
        setup=owner_crashed_after_sibling_exit,
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == gateway


@pytest.mark.parametrize(
    ("project_value", "expected"),
    [
        # Left by the sibling on 8788: wrap's, so the shell gateway is used.
        (None, "https://gateway.example/anthropic"),
        # Replaced by the user after the crash: their gateway is kept.
        ("https://user-edit.example/anthropic", "https://user-edit.example/anthropic"),
        # A local gateway of the user's that is running is kept too.
        ("http://127.0.0.1:4000/anthropic", "http://127.0.0.1:4000/anthropic"),
        # Stopped, it cannot be told from a departed sibling's proxy: neither
        # is forwarded to, and the shell gateway is used as before.
        ("http://127.0.0.1:4001/anthropic", "https://gateway.example/anthropic"),
    ],
)
def test_wrap_claude_foundry_recovers_a_legacy_owner_record_without_written(
    runner: CliRunner,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    project_value: str | None,
    expected: str,
) -> None:
    # An older Headroom ran wraps on 8787 and 8788, closed 8788, then 8787
    # crashed. Its owner record lists only 8787 and has no "written" field, and
    # the file holds 8788's URL. After upgrading, a wrap on 8789 must not
    # forward to the stopped 8788 proxy.
    _bedrock_settings(monkeypatch, tmp_path)
    key = "ANTHROPIC_FOUNDRY_BASE_URL"
    real_pid = os.getpid()
    pid = [real_pid]
    alive = {real_pid}
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda p: p in alive)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))
    # Only the user's gateway on 4000 is listening; the old proxies are gone.
    monkeypatch.setattr(
        wrap_mod,
        "_port_bind_error",
        lambda port: OSError("in use") if port == 4000 else None,
    )

    def legacy_state() -> None:
        settings = Path.cwd() / ".claude" / "settings.local.json"
        settings.parent.mkdir()
        settings.write_text(json.dumps({"env": {}}), encoding="utf-8")
        for owner, port in ((1111, 8787), (2222, 8788)):
            pid[0] = owner
            alive.add(owner)
            _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
                wrap_mod._foundry_proxy_url(f"http://127.0.0.1:{port}"),
                foundry_mode=True,
                settings_path=settings,
                port=port,
            )
        release = wrap_mod._release_wrap_key(settings, key)
        wrap_mod._rehome_wrap_marker(
            settings, key=key, survivor=release.survivor, original=release.original
        )
        alive.discard(2222)
        alive.discard(1111)
        owners = wrap_mod._read_wrap_owners(settings)
        del owners[key]["written"]  # the record an older version wrote
        wrap_mod._write_wrap_owners(settings, owners)
        assert [h["port"] for h in owners[key]["holders"]] == [8787]
        if project_value is not None:
            settings.write_text(json.dumps({"env": {key: project_value}}), encoding="utf-8")
        pid[0] = real_pid

    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env=_FOUNDRY_SHELL_GATEWAY_ENV,
        extra_args=("--project-settings",),
        actual_port=8789,
        setup=legacy_state,
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == expected


@pytest.mark.parametrize("legacy", [False, True])
def test_stale_wrap_cleanup_leaves_a_url_cleared_with_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, legacy: bool
) -> None:
    # After a crash the user clears the key with JSON false. Cleanup must keep
    # that override instead of failing on a non-string value.
    key = "ANTHROPIC_BASE_URL"
    settings = tmp_path / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"env": {}}), encoding="utf-8")
    pid = [1111]
    alive = {1111}
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda p: p in alive)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))
    _REAL_WRITE_CLAUDE_WRAP_BASE_URL("http://127.0.0.1:8787", settings_path=settings, port=8787)
    alive.discard(1111)
    if legacy:
        owners = wrap_mod._read_wrap_owners(settings)
        del owners[key]["written"]
        wrap_mod._write_wrap_owners(settings, owners)
    settings.write_text(json.dumps({"env": {key: False}}), encoding="utf-8")

    pid[0] = 2222
    alive.add(2222)
    assert wrap_mod._check_and_clear_stale_wrap_marker(settings, key=key) is None
    assert json.loads(settings.read_text(encoding="utf-8"))["env"][key] is False


def test_legacy_owner_record_never_rewrites_a_stopped_loopback_gateway(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An older Headroom left an owner record without "written"; the user then
    # pointed the key at their own local gateway, which is stopped right now.
    # Its URL has wrap's form, so it is ambiguous: cleanup and the next claim
    # must leave it as the user's value instead of restoring the old original.
    key = "ANTHROPIC_FOUNDRY_BASE_URL"
    gateway = "https://project.example/anthropic"
    offline = "http://127.0.0.1:4001/anthropic"
    settings = tmp_path / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"env": {key: gateway}}), encoding="utf-8")
    pid = [1111]
    alive: set[int] = set()
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda p: p in alive)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))
    monkeypatch.setattr(wrap_mod, "_port_bind_error", lambda _port: None)
    for owner, port in ((1111, 8787), (2222, 8788)):
        pid[0] = owner
        alive.add(owner)
        _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
            wrap_mod._foundry_proxy_url(f"http://127.0.0.1:{port}"),
            foundry_mode=True,
            settings_path=settings,
            port=port,
        )
    release = wrap_mod._release_wrap_key(settings, key)
    wrap_mod._rehome_wrap_marker(
        settings, key=key, survivor=release.survivor, original=release.original
    )
    alive.clear()
    owners = wrap_mod._read_wrap_owners(settings)
    del owners[key]["written"]
    wrap_mod._write_wrap_owners(settings, owners)
    settings.write_text(json.dumps({"env": {key: offline}}), encoding="utf-8")
    # The upstream choice forwards to neither it nor the old project gateway.
    assert wrap_mod._recorded_wrap_original(settings, key, offline) == (True, None)

    pid[0] = 3333
    alive.add(3333)
    assert wrap_mod._check_and_clear_stale_wrap_marker(settings, key=key) is None
    assert json.loads(settings.read_text(encoding="utf-8"))["env"][key] == offline
    _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
        wrap_mod._foundry_proxy_url("http://127.0.0.1:8789"),
        foundry_mode=True,
        settings_path=settings,
        port=8789,
    )
    assert wrap_mod._read_wrap_owners(settings)[key]["original"] == offline


def test_legacy_leftover_stays_out_of_the_upstream_after_a_clean_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The state an older Headroom left, built directly: its handoff kept the
    # departed 8788 sibling's URL in the file while the owner record, which has
    # no "written" field, lists only 8787, and both proxies are gone. A wrap that
    # starts and exits cleanly must not turn that URL into a trusted value: the
    # next launch still keeps it out of the upstream choice, and the URL, which
    # may be the user's stopped gateway, is left in place every time.
    key = "ANTHROPIC_FOUNDRY_BASE_URL"
    stale = wrap_mod._foundry_proxy_url("http://127.0.0.1:8788")
    settings = tmp_path / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"env": {}}), encoding="utf-8")
    pid = [1111]
    alive = {1111}
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda p: p in alive)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))
    monkeypatch.setattr(wrap_mod, "_port_bind_error", lambda _port: None)
    _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
        wrap_mod._foundry_proxy_url("http://127.0.0.1:8787"),
        foundry_mode=True,
        settings_path=settings,
        port=8787,
    )
    alive.discard(1111)  # 8787 crashed
    owners = wrap_mod._read_wrap_owners(settings)
    del owners[key]["written"]
    wrap_mod._write_wrap_owners(settings, owners)
    assert [h["port"] for h in owners[key]["holders"]] == [8787]
    settings.write_text(json.dumps({"env": {key: stale}}), encoding="utf-8")

    for owner in (3333, 4444):
        assert wrap_mod._recorded_wrap_original(settings, key, stale) == (True, None), owner
        pid[0] = owner
        alive.add(owner)
        wrap_mod._check_and_clear_stale_wrap_marker(settings, key=key)
        assert json.loads(settings.read_text(encoding="utf-8"))["env"][key] == stale
        _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
            wrap_mod._foundry_proxy_url("http://127.0.0.1:8789"),
            foundry_mode=True,
            settings_path=settings,
            port=8789,
        )
        wrap_mod._restore_claude_wrap_base_url(stale, foundry_mode=True, settings_path=settings)
        alive.discard(owner)
        assert json.loads(settings.read_text(encoding="utf-8"))["env"][key] == stale

    # The user then points the project at their gateway and runs unwrap: the
    # record left for the ambiguous URL must not put that URL back over the edit.
    edited = "https://user-gateway.example/anthropic"
    settings.write_text(json.dumps({"env": {key: edited}}), encoding="utf-8")
    pid[0] = 5555
    wrap_mod._restore_claude_wrap_base_url(
        stale, foundry_mode=True, settings_path=settings, force=True
    )
    assert json.loads(settings.read_text(encoding="utf-8"))["env"][key] == edited
    assert key not in wrap_mod._read_wrap_owners(settings)


def test_wrap_claim_keeps_a_user_edit_made_after_every_owner_exited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The record's original only stands while the file still holds the URL wrap
    # wrote. A value the user put there afterwards becomes the new original.
    key = "ANTHROPIC_FOUNDRY_BASE_URL"
    settings = tmp_path / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(
        json.dumps({"env": {key: "https://project.example/anthropic"}}), encoding="utf-8"
    )
    pid = [1111]
    alive = {1111}
    monkeypatch.setattr(wrap_mod.os, "getpid", lambda: pid[0])
    monkeypatch.setattr(wrap_mod, "_pid_alive", lambda p: p in alive)
    monkeypatch.setattr(wrap_mod, "_proc_identity", lambda p: ("test", float(p)))
    _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
        wrap_mod._foundry_proxy_url("http://127.0.0.1:8787"),
        foundry_mode=True,
        settings_path=settings,
        port=8787,
    )
    alive.discard(1111)
    settings.write_text(
        json.dumps({"env": {key: "https://user-edit.example/anthropic"}}), encoding="utf-8"
    )

    pid[0] = 2222
    alive.add(2222)
    wrap_mod._check_and_clear_stale_wrap_marker(settings, key=key)
    _REAL_WRITE_CLAUDE_WRAP_BASE_URL(
        wrap_mod._foundry_proxy_url("http://127.0.0.1:8788"),
        foundry_mode=True,
        settings_path=settings,
        port=8788,
    )

    assert (
        wrap_mod._read_wrap_owners(settings)[key]["original"]
        == "https://user-edit.example/anthropic"
    )


def test_foundry_upstream_skips_a_loopback_url_in_the_wrap_settings_file() -> None:
    layers = [
        ("shell environment", {"ANTHROPIC_FOUNDRY_RESOURCE": "prod"}),
        (
            "/w/.claude/settings.local.json",
            {"ANTHROPIC_FOUNDRY_BASE_URL": "http://127.0.0.1:9999/anthropic"},
        ),
    ]

    # Written by a crashed wrap on another port that recorded the key as absent.
    upstream = wrap_mod._foundry_upstream_from_claude_env(
        layers,
        port=8787,
        wrap_settings_source="/w/.claude/settings.local.json",
        wrap_original=(True, None),
    )

    assert upstream == wrap_mod._foundry_upstream_url("prod")


def test_wrap_claude_foundry_stale_local_url_falls_back_to_the_shell_gateway(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A crashed wrap's loopback URL in settings.local.json hides the shell's
    # explicit gateway in the overlay; skipping it must recover that gateway,
    # not fall through to the resource-derived endpoint.
    _bedrock_settings(monkeypatch, tmp_path)
    real_settings_env = wrap_mod._claude_settings_env

    def settings_env(path: Path) -> dict:
        if path.name == "settings.local.json":
            return {"ANTHROPIC_FOUNDRY_BASE_URL": "http://127.0.0.1:8787/anthropic"}
        return real_settings_env(path)

    monkeypatch.setattr(wrap_mod, "_claude_settings_env", settings_env)
    captured, _output = _invoke_wrap_claude(
        runner,
        monkeypatch,
        env={
            "CLAUDE_CODE_USE_FOUNDRY": "1",
            "ANTHROPIC_FOUNDRY_BASE_URL": "https://gateway.example/anthropic",
            "ANTHROPIC_FOUNDRY_RESOURCE": "prod",
        },
    )

    assert captured["ensure_kwargs"]["anthropic_api_url"] == "https://gateway.example/anthropic"
