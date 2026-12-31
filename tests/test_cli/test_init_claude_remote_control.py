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
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "user-home")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("HEADROOM_PORT", raising=False)
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    # No live proxy to discover: the port comes from the flag or the default.
    monkeypatch.setattr(init_cli, "reconcile_default_port", lambda port, **kwargs: port)
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "ANTHROPIC_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda scope: None)
    monkeypatch.setattr(init_cli, "_install_headroom_mcp_for_targets", lambda **kwargs: None)
    return init_cli, fake_main, project / ".claude" / "settings.local.json"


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
        "init hook ensure" in hook["command"]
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


def _manifest(init_cli):
    return init_cli.load_manifest(init_cli._runtime_profile(False))


def test_custom_port_rerun_without_port_removes_the_routing(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()

    routed = runner.invoke(fake_main, ["init", "--port", "18787", "claude"])
    assert routed.exit_code == 0, routed.output
    assert "headroom init --port 18787 claude --no-routing" in routed.output

    # No --port, no HEADROOM_PORT and no live proxy: the rerun must still find
    # the routing it wrote and keep the profile on the port it was using.
    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env
    assert _manifest(init_cli).port == 18787


def test_first_hook_only_init_keeps_a_same_port_manual_url(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    settings.parent.mkdir(parents=True)
    # A hand-written setup (for example the Bedrock guide) on init's own port.
    settings.write_text(
        json.dumps(
            {
                "env": {
                    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8787",
                    "ANTHROPIC_API_KEY": "headroom",
                }
            }
        ),
        encoding="utf-8",
    )

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    assert f"Kept ANTHROPIC_BASE_URL in {settings}" in result.output
    assert "127.0.0.1:8787" not in result.output
    assert "Remote Control stays available" not in result.output


def test_hook_only_then_manual_url_is_not_claimed_later(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "claude", "--no-routing"]).exit_code == 0
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload.setdefault("env", {})["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:8787"
    settings.write_text(json.dumps(payload), encoding="utf-8")

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"


def test_url_changed_after_routed_init_is_kept(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "claude"]).exit_code == 0
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:9999"
    settings.write_text(json.dumps(payload), encoding="utf-8")

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9999"
    assert f"Kept ANTHROPIC_BASE_URL in {settings}" in result.output
    assert "127.0.0.1:9999" not in result.output


def _make_legacy(init_cli) -> None:
    """Turn the scope into an install from before ownership records existed."""
    records = init_cli._claude_routing_records_path(init_cli._runtime_profile(False))
    records.unlink()


def test_legacy_routing_is_kept_and_reported_without_confirmation(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18788", "claude"]).exit_code == 0
    _make_legacy(init_cli)

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18788"
    assert f"Kept ANTHROPIC_BASE_URL in {settings}" in result.output
    assert "127.0.0.1:18788" not in result.output


def test_legacy_routing_is_removed_once_the_user_confirms(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18788", "claude"]).exit_code == 0
    _make_legacy(init_cli)
    asked: list[str] = []
    monkeypatch.setattr(
        init_cli,
        "_legacy_routing_removal_confirmed",
        lambda url, path: asked.append(url) or True,
    )

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env
    assert asked == ["http://127.0.0.1:18788"]


def test_legacy_routing_after_a_codex_port_change_is_offered_by_its_url(
    init_env, monkeypatch
) -> None:
    """The shared runtime port moved (Codex init); the URL Claude has is what counts."""
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18787", "claude"]).exit_code == 0
    _make_legacy(init_cli)
    manifest = _manifest(init_cli)
    manifest.port = 18790  # what a later Codex-only init in this scope leaves
    init_cli.save_manifest(manifest)
    monkeypatch.setattr(init_cli, "_legacy_routing_removal_confirmed", lambda url, path: True)

    result = runner.invoke(fake_main, ["init", "--port", "18787", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:18788/p/my-project",  # `headroom wrap vscode-claude` project route
        "http://127.0.0.1:18788/?project=my-project",
        "http://team:s3cr3t-pw@127.0.0.1:18788",
    ],
)
def test_legacy_noncanonical_loopback_url_is_kept_without_a_prompt(
    init_env, monkeypatch, url
) -> None:
    """Init only ever wrote ``http://127.0.0.1:<port>``; anything else is not its own (review on #5186)."""
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18788", "claude"]).exit_code == 0
    _make_legacy(init_cli)
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["ANTHROPIC_BASE_URL"] = url
    settings.write_text(json.dumps(payload), encoding="utf-8")
    asked: list[str] = []
    monkeypatch.setattr(
        init_cli,
        "_legacy_routing_removal_confirmed",
        lambda current, path: asked.append(current) or True,
    )

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert asked == [], "a URL init did not write must not be offered for removal"
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == url
    assert f"Kept ANTHROPIC_BASE_URL in {settings}" in result.output
    for part in ("my-project", "s3cr3t-pw", "team:"):
        assert part not in result.output


def test_hook_only_profile_stop_keeps_the_users_settings(init_env, monkeypatch) -> None:
    from headroom.install.providers import revert_mutations

    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    settings.parent.mkdir(parents=True)
    settings.write_text(
        json.dumps(
            {
                "env": {
                    "ANTHROPIC_BASE_URL": "https://gateway.example.com",
                    "ENABLE_TOOL_SEARCH": "true",
                }
            }
        ),
        encoding="utf-8",
    )
    assert CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"]).exit_code == 0

    # What `headroom install stop` / `remove` replay for the profile.
    revert_mutations(_manifest(init_cli), restore_backup=False)

    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env == {
        "ANTHROPIC_BASE_URL": "https://gateway.example.com",
        "ENABLE_TOOL_SEARCH": "true",
    }


def test_routed_profile_stop_does_not_touch_settings_either(init_env, monkeypatch) -> None:
    from headroom.install.providers import revert_mutations

    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    assert CliRunner().invoke(fake_main, ["init", "claude"]).exit_code == 0
    before = settings.read_text(encoding="utf-8")

    revert_mutations(_manifest(init_cli), restore_backup=False)

    assert settings.read_text(encoding="utf-8") == before
    assert _manifest(init_cli).mutations == []


def test_record_for_one_settings_dir_does_not_claim_another(
    init_env, monkeypatch, tmp_path
) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    dir_a, dir_b = tmp_path / "claude-a", tmp_path / "claude-b"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(dir_a))
    assert runner.invoke(fake_main, ["init", "-g", "--port", "18787", "claude"]).exit_code == 0

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(dir_b))
    dir_b.mkdir()
    (dir_b / "settings.json").write_text(
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:18787"}}), encoding="utf-8"
    )
    result = runner.invoke(fake_main, ["init", "-g", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env_b = json.loads((dir_b / "settings.json").read_text(encoding="utf-8"))["env"]
    assert env_b["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18787"
    env_a = json.loads((dir_a / "settings.json").read_text(encoding="utf-8"))["env"]
    assert env_a["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18787", "A was not touched"


def test_no_routing_rerun_skips_the_live_proxy_prompt(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18787", "claude"]).exit_code == 0
    offered: list[int] = []
    # A different live proxy on 18790 would be offered, and accepted.
    monkeypatch.setattr(
        init_cli, "reconcile_default_port", lambda port, **kwargs: offered.append(port) or 18790
    )

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert offered == [], "no prompt whose answer would then be ignored"
    assert _manifest(init_cli).port == 18787
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env


def test_routed_init_still_offers_a_live_proxy(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    monkeypatch.setattr(init_cli, "reconcile_default_port", lambda port, **kwargs: 18790)

    result = CliRunner().invoke(fake_main, ["init", "claude"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18790"


def test_explicit_port_on_no_routing_rerun_wins(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18787", "claude"]).exit_code == 0

    result = runner.invoke(fake_main, ["init", "--port", "18790", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env  # still the URL init recorded
    assert _manifest(init_cli).port == 18790


def test_printed_no_routing_command_keeps_the_runtime_options(init_env, monkeypatch) -> None:
    """Following the warning's command must not reset the shared runtime (review on #5186)."""
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    routed = runner.invoke(
        fake_main,
        [
            "init",
            "--port",
            "18787",
            "--backend",
            "bedrock",
            "--region",
            "us-west-2",
            "--memory",
            "claude",
        ],
    )
    assert routed.exit_code == 0, routed.output
    assert "headroom init --port 18787 claude --no-routing" in routed.output
    stopped: list[object] = []
    monkeypatch.setattr(init_cli, "stop_runtime", lambda manifest: stopped.append(manifest))

    result = runner.invoke(fake_main, ["init", "--port", "18787", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    manifest = _manifest(init_cli)
    assert (manifest.port, manifest.backend, manifest.region, manifest.memory_enabled) == (
        18787,
        "bedrock",
        "us-west-2",
        True,
    )
    assert stopped == [], "nothing changed, so the running proxy must not be stopped"
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env


def test_no_routing_keeps_memory_and_anyllm_provider(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert (
        runner.invoke(
            fake_main,
            ["init", "--backend", "anyllm", "--anyllm-provider", "openai", "--memory", "claude"],
        ).exit_code
        == 0
    )

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    manifest = _manifest(init_cli)
    assert (manifest.backend, manifest.anyllm_provider, manifest.memory_enabled) == (
        "anyllm",
        "openai",
        True,
    )


def test_explicit_runtime_options_on_no_routing_still_win(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert (
        runner.invoke(
            fake_main, ["init", "--backend", "bedrock", "--region", "us-west-2", "claude"]
        ).exit_code
        == 0
    )

    result = runner.invoke(
        fake_main,
        [
            "init",
            "--backend",
            "vertex",
            "--region",
            "europe-west4",
            "--memory",
            "claude",
            "--no-routing",
        ],
    )

    assert result.exit_code == 0, result.output
    manifest = _manifest(init_cli)
    assert (manifest.backend, manifest.region, manifest.memory_enabled) == (
        "vertex",
        "europe-west4",
        True,
    )


def _init(runner, fake_main, *args: str):
    result = runner.invoke(fake_main, ["init", *args])
    assert result.exit_code == 0, result.output
    return result


def _runtime(init_cli) -> tuple:
    manifest = _manifest(init_cli)
    return (manifest.backend, manifest.region, manifest.anyllm_provider, manifest.memory_enabled)


def test_switching_to_a_regionless_backend_drops_the_saved_region(init_env, monkeypatch) -> None:
    """An AWS region is not kept on a backend that has no region (review on #5186)."""
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "bedrock", "--region", "us-west-2", "--memory", "claude")

    _init(runner, fake_main, "--backend", "anthropic", "claude", "--no-routing")

    assert _runtime(init_cli) == ("anthropic", None, None, True)
    assert "--region" not in _manifest(init_cli).proxy_args


def test_same_cloud_backend_keeps_the_saved_region(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "bedrock", "--region", "eu-central-1", "claude")

    _init(runner, fake_main, "--backend", "litellm-bedrock", "claude", "--no-routing")

    assert _runtime(init_cli) == ("litellm-bedrock", "eu-central-1", None, False)


@pytest.mark.parametrize(
    ("first", "switch", "region"),
    [
        (["--backend", "vertex", "--region", "us-east5"], "bedrock", "us-west-2"),
        (["--backend", "bedrock", "--region", "us-west-2"], "litellm-vertex", "us-east5"),
    ],
)
def test_switching_clouds_requires_a_region(init_env, monkeypatch, first, switch, region) -> None:
    """A Vertex location is not an AWS region, and the reverse (review on #5186)."""
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, *first, "--memory", "claude")
    before_manifest = _runtime(init_cli)
    before_settings = settings.read_text(encoding="utf-8")

    refused = runner.invoke(fake_main, ["init", "--backend", switch, "claude", "--no-routing"])

    assert refused.exit_code != 0
    assert f"--backend {switch}" in refused.output and "--region" in refused.output
    assert _runtime(init_cli) == before_manifest, "a refused switch changes nothing"
    assert settings.read_text(encoding="utf-8") == before_settings

    _init(runner, fake_main, "--backend", switch, "--region", region, "claude", "--no-routing")

    assert _runtime(init_cli) == (switch, region, None, True)
    args = _manifest(init_cli).proxy_args
    assert args[args.index("--region") + 1] == region


def test_region_does_not_leak_through_a_regionless_backend(init_env, monkeypatch) -> None:
    """Bedrock -> anthropic -> vertex must not end on Vertex with the AWS region (review on #5186)."""
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "bedrock", "--region", "us-west-2", "--memory", "claude")
    _init(runner, fake_main, "--backend", "anthropic", "claude", "--no-routing")

    refused = runner.invoke(fake_main, ["init", "--backend", "vertex", "claude", "--no-routing"])

    assert refused.exit_code != 0
    assert "--region" in refused.output
    assert _runtime(init_cli) == ("anthropic", None, None, True)

    _init(
        runner,
        fake_main,
        "--backend",
        "vertex",
        "--region",
        "europe-west4",
        "claude",
        "--no-routing",
    )

    assert _runtime(init_cli) == ("vertex", "europe-west4", None, True)
    assert "us-west-2" not in _manifest(init_cli).proxy_args


def test_switching_away_from_anyllm_drops_the_saved_provider(init_env, monkeypatch) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "anyllm", "--anyllm-provider", "openai", "claude")

    _init(runner, fake_main, "--backend", "anthropic", "claude", "--no-routing")

    assert _runtime(init_cli) == ("anthropic", None, None, False)


def test_anyllm_provider_on_a_saved_anyllm_backend_is_not_called_ignored(
    init_env, monkeypatch
) -> None:
    """The warning follows the backend that is saved, not the option default (review on #5186)."""
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "anyllm", "--anyllm-provider", "openai", "claude")

    result = _init(runner, fake_main, "--anyllm-provider", "anthropic", "claude", "--no-routing")

    assert "is ignored" not in result.output
    assert _runtime(init_cli) == ("anyllm", None, "anthropic", False)


def _proxy_provider(init_cli) -> str | None:
    args = _manifest(init_cli).proxy_args
    return args[args.index("--anyllm-provider") + 1] if "--anyllm-provider" in args else None


@pytest.mark.parametrize(
    ("first", "then"),
    [("anyllm", "anyllm-groq"), ("anyllm-groq", "anyllm")],
)
def test_anyllm_alias_switch_keeps_the_saved_provider(init_env, monkeypatch, first, then) -> None:
    """``anyllm`` and ``anyllm-*`` select the same adapter (review on #5186)."""
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    routed = _init(runner, fake_main, "--backend", first, "--anyllm-provider", "groq", "claude")
    assert "is ignored" not in routed.output

    result = _init(runner, fake_main, "--backend", then, "claude", "--no-routing")

    assert "is ignored" not in result.output
    assert _runtime(init_cli) == (then, None, "groq", False)
    assert _proxy_provider(init_cli) == "groq"


def test_explicit_provider_on_a_prefixed_anyllm_backend_applies_without_a_warning(
    init_env, monkeypatch
) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "anyllm-groq", "--anyllm-provider", "groq", "claude")

    result = _init(runner, fake_main, "--anyllm-provider", "anthropic", "claude", "--no-routing")

    assert "is ignored" not in result.output
    assert _runtime(init_cli) == ("anyllm-groq", None, "anthropic", False)
    assert _proxy_provider(init_cli) == "anthropic"


@pytest.mark.parametrize("saved", ["anyllm", "anyllm-groq"])
def test_leaving_anyllm_clears_the_saved_provider(init_env, monkeypatch, saved) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", saved, "--anyllm-provider", "groq", "--memory", "claude")

    _init(
        runner,
        fake_main,
        "--backend",
        "bedrock",
        "--region",
        "us-west-2",
        "claude",
        "--no-routing",
    )

    assert _runtime(init_cli) == ("bedrock", "us-west-2", None, True)
    assert _proxy_provider(init_cli) is None


def _runtime_snapshot(init_cli) -> tuple:
    manifest = _manifest(init_cli)
    return (
        manifest.port,
        manifest.backend,
        manifest.region,
        manifest.anyllm_provider,
        manifest.memory_enabled,
        list(manifest.proxy_args),
    )


def test_no_routing_keeps_a_provider_on_an_unchanged_backend_and_the_shared_proxy_running(
    init_env, monkeypatch
) -> None:
    """A provider the backend ignores is still kept: dropping it stopped Codex's proxy (review on #5186)."""
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--anyllm-provider", "openai", "claude")
    manifest = _manifest(init_cli)
    manifest.targets = sorted({*manifest.targets, "codex"})  # Codex shares this proxy
    init_cli.save_manifest(manifest)
    before = _runtime_snapshot(init_cli)
    stopped: list[object] = []
    monkeypatch.setattr(init_cli, "stop_runtime", lambda m: stopped.append(m))

    _init(runner, fake_main, "claude", "--no-routing")

    assert stopped == []
    assert _runtime_snapshot(init_cli) == before
    assert _manifest(init_cli).anyllm_provider == "openai"
    assert "codex" in _manifest(init_cli).targets


@pytest.mark.parametrize(
    "setup",
    [
        ["--anyllm-provider", "openai"],
        ["--backend", "bedrock", "--region", "us-west-2", "--memory"],
        ["--backend", "litellm-vertex", "--region", "us-east5"],
        ["--backend", "anyllm-groq", "--anyllm-provider", "groq", "--memory"],
        ["--backend", "anyllm", "--anyllm-provider", "mistral"],
        ["--port", "18787", "--backend", "bedrock", "--anyllm-provider", "openai", "--memory"],
    ],
)
def test_no_routing_without_options_never_changes_or_stops_the_runtime(
    init_env, monkeypatch, setup
) -> None:
    """Undoing routing alone leaves the shared runtime exactly as it was, whatever was saved."""
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, *setup, "claude")
    before = _runtime_snapshot(init_cli)
    stopped: list[object] = []
    monkeypatch.setattr(init_cli, "stop_runtime", lambda m: stopped.append(m))

    _init(runner, fake_main, "claude", "--no-routing")
    _init(runner, fake_main, "claude", "--no-routing")  # and again: still a no-op

    assert stopped == []
    assert _runtime_snapshot(init_cli) == before


def test_anyllm_provider_on_a_non_anyllm_backend_is_still_called_ignored(
    init_env, monkeypatch
) -> None:
    init_cli, fake_main, _settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    _init(runner, fake_main, "--backend", "bedrock", "--region", "us-west-2", "claude")

    result = _init(runner, fake_main, "--anyllm-provider", "openai", "claude", "--no-routing")

    assert "--anyllm-provider is ignored unless --backend anyllm (got --backend bedrock)" in (
        result.output
    )


def test_cancelled_legacy_prompt_leaves_runtime_and_settings_unchanged(
    init_env, monkeypatch
) -> None:
    import dataclasses

    import click

    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18787", "claude"]).exit_code == 0
    _make_legacy(init_cli)
    before_settings = settings.read_text(encoding="utf-8")
    before_manifest = dataclasses.asdict(_manifest(init_cli))
    changed: list[str] = []
    real_ensure = init_cli._ensure_runtime_manifest
    monkeypatch.setattr(
        init_cli,
        "_ensure_runtime_manifest",
        lambda **kw: changed.append("runtime") or real_ensure(**kw),
    )

    def cancel(url: str, path: object) -> bool:
        raise click.Abort()  # what Ctrl+C at click.confirm raises

    monkeypatch.setattr(init_cli, "_legacy_routing_removal_confirmed", cancel)

    result = runner.invoke(fake_main, ["init", "--port", "18790", "claude", "--no-routing"])

    assert result.exit_code != 0
    assert changed == [], "the runtime must not be touched before the answer"
    assert settings.read_text(encoding="utf-8") == before_settings
    assert dataclasses.asdict(_manifest(init_cli)) == before_manifest


def test_noninteractive_legacy_run_still_lets_a_later_run_confirm(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18788", "claude"]).exit_code == 0
    _make_legacy(init_cli)

    # Automation: no terminal, so the URL is kept and nothing is claimed.
    first = runner.invoke(fake_main, ["init", "claude", "--no-routing"])
    assert first.exit_code == 0, first.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18788"

    # Then an operator in a terminal confirms.
    asked: list[str] = []
    monkeypatch.setattr(
        init_cli,
        "_legacy_routing_removal_confirmed",
        lambda url, path: asked.append(url) or True,
    )
    second = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert second.exit_code == 0, second.output
    assert asked == ["http://127.0.0.1:18788"]
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env


def test_replaced_pending_url_is_kept_without_a_prompt(init_env, monkeypatch) -> None:
    """Another tool replaced the deferred URL: it is not the old init's (review on #5186)."""
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    runner = CliRunner()
    assert runner.invoke(fake_main, ["init", "--port", "18788", "claude"]).exit_code == 0
    _make_legacy(init_cli)
    assert runner.invoke(fake_main, ["init", "claude", "--no-routing"]).exit_code == 0

    # e.g. `headroom wrap vscode-claude` writes a project endpoint in its place.
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:8787/p/my-project"
    settings.write_text(json.dumps(payload), encoding="utf-8")
    asked: list[str] = []
    monkeypatch.setattr(
        init_cli,
        "_legacy_routing_removal_confirmed",
        lambda url, path: asked.append(url) or True,
    )

    result = runner.invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert asked == [], "the replacement must not be offered for removal"
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787/p/my-project"

    # The deferral is cleared: a later run does not ask about it either.
    assert runner.invoke(fake_main, ["init", "claude", "--no-routing"]).exit_code == 0
    assert asked == []


def test_hook_only_init_names_a_shell_base_url_instead_of_promising_direct_traffic(
    init_env, monkeypatch
) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9999")

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert "api.anthropic.com directly" not in result.output
    assert "Remote Control stays available" not in result.output
    assert f"No ANTHROPIC_BASE_URL in {settings}" in result.output
    assert "your shell sets ANTHROPIC_BASE_URL" in result.output
    assert "127.0.0.1:9999" not in result.output
    # The shell value is reported, never written into or removed from a file.
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env


def test_hook_only_init_scopes_its_claim_to_the_edited_settings_file(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert f"No ANTHROPIC_BASE_URL in {settings}" in result.output
    assert "other Claude Code settings files" in result.output
    assert "api.anthropic.com directly" not in result.output


# A gateway URL can carry credentials in its userinfo, path or query.
_SECRET_URL = "https://team:s3cr3t-pw@gateway.example.com/v1/tok-abc123?api_key=k-xyz789"
_SECRETS = ("s3cr3t-pw", "tok-abc123", "k-xyz789", "team:")


def test_hook_only_init_never_prints_a_shell_base_url(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", _SECRET_URL)

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert "your shell sets ANTHROPIC_BASE_URL" in result.output
    for secret in _SECRETS:
        assert secret not in result.output
    env = json.loads(settings.read_text(encoding="utf-8")).get("env") or {}
    assert "ANTHROPIC_BASE_URL" not in env


def test_hook_only_init_never_prints_a_kept_settings_base_url(init_env, monkeypatch) -> None:
    init_cli, fake_main, settings = init_env
    _set_version(monkeypatch, init_cli, GATED)
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {"ANTHROPIC_BASE_URL": _SECRET_URL}}), encoding="utf-8")

    result = CliRunner().invoke(fake_main, ["init", "claude", "--no-routing"])

    assert result.exit_code == 0, result.output
    assert f"Kept ANTHROPIC_BASE_URL in {settings}" in result.output
    for secret in _SECRETS:
        assert secret not in result.output
    env = json.loads(settings.read_text(encoding="utf-8"))["env"]
    assert env["ANTHROPIC_BASE_URL"] == _SECRET_URL


def test_legacy_removal_prompt_shows_only_scheme_host_and_port(init_env, monkeypatch) -> None:
    init_cli, _fake_main, settings = init_env
    prompts: list[str] = []
    monkeypatch.setattr(init_cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(
        init_cli.click, "confirm", lambda text, default=False: prompts.append(text) or False
    )

    init_cli._legacy_routing_removal_confirmed(
        "http://team:s3cr3t-pw@127.0.0.1:8787/tok-abc123?api_key=k-xyz789", settings
    )

    assert len(prompts) == 1
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8787," in prompts[0]
    for secret in _SECRETS:
        assert secret not in prompts[0]
