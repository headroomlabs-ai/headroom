from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from headroom.cli import install as inst
from headroom.cli.main import main
from headroom.install.models import ArtifactRecord, DeploymentManifest, ManagedMutation
from headroom.install.planner import build_tool_envs
from headroom.install.state import load_manifest as load_state_manifest
from headroom.install.state import save_manifest_strict, save_recovery_manifest


def test_require_manifest_resolves_single_profile_when_default_missing(monkeypatch):
    """On an init'd machine (one profile, e.g. init-user), a bare lifecycle
    command whose --profile defaults to 'default' resolves to the single
    installed deployment instead of dead-ending (#2811)."""
    only = SimpleNamespace(profile="init-user")
    monkeypatch.delenv("HEADROOM_DEPLOYMENT_PROFILE", raising=False)
    monkeypatch.setattr(inst, "load_manifest", lambda profile: None)
    monkeypatch.setattr(inst, "list_manifests", lambda: [only])

    assert inst._require_manifest("default") is only


def test_require_manifest_honors_env_profile(monkeypatch):
    """An explicit HEADROOM_DEPLOYMENT_PROFILE (exported by the runtime) selects
    the target even when the requested profile is not installed."""
    target = SimpleNamespace(profile="init-user")
    monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "init-user")
    monkeypatch.setattr(
        inst, "load_manifest", lambda profile: target if profile == "init-user" else None
    )
    monkeypatch.setattr(inst, "list_manifests", lambda: [target])

    assert inst._require_manifest("default") is target


def test_require_manifest_lists_installed_profiles_when_ambiguous(monkeypatch):
    """With several installed profiles and no signal, the error names them and
    points at --profile instead of dead-ending on 'default'."""
    monkeypatch.delenv("HEADROOM_DEPLOYMENT_PROFILE", raising=False)
    monkeypatch.setattr(inst, "load_manifest", lambda profile: None)
    monkeypatch.setattr(
        inst,
        "list_manifests",
        lambda: [SimpleNamespace(profile="init-user"), SimpleNamespace(profile="ci")],
    )

    with pytest.raises(click.ClickException) as exc:
        inst._require_manifest("default")
    msg = str(exc.value)
    assert "ci" in msg and "init-user" in msg and "--profile" in msg


def _status_manifest(profile: str) -> SimpleNamespace:
    return SimpleNamespace(
        profile=profile,
        preset="persistent-task",
        runtime_kind="python",
        supervisor_kind="none",
        scope="user",
        port=8787,
        health_url="http://127.0.0.1:8787/readyz",
        backend="anthropic",
    )


def test_install_status_explicit_missing_profile_is_not_redirected_to_env(monkeypatch):
    """An explicit --profile must be honored or rejected verbatim, never
    redirected to HEADROOM_DEPLOYMENT_PROFILE or a lone installed deployment: a
    typo must fail even when the env profile exists (#2832 review). Only a
    CliRunner invocation exercises the default-vs-explicit distinction."""
    init_user = _status_manifest("init-user")
    monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "init-user")
    monkeypatch.setattr(inst, "load_manifest", lambda p: init_user if p == "init-user" else None)
    monkeypatch.setattr(inst, "list_manifests", lambda: [init_user])

    res = CliRunner().invoke(main, ["install", "status", "--profile", "typo"])

    assert res.exit_code != 0
    assert "typo" in res.output
    # The error names the installed profile, but the command never operated on it.
    assert "Preset:" not in res.output
    assert "Status:" not in res.output


def test_install_status_stale_env_profile_is_not_redirected_to_lone_manifest(monkeypatch):
    """A non-empty HEADROOM_DEPLOYMENT_PROFILE is an explicit selection: if it
    names a missing/stale profile the command must fail naming that profile, never
    silently redirect to a different lone installed deployment (#2832 review)."""
    init_user = _status_manifest("init-user")
    monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "missing")
    monkeypatch.setattr(inst, "load_manifest", lambda p: init_user if p == "init-user" else None)
    monkeypatch.setattr(inst, "list_manifests", lambda: [init_user])

    res = CliRunner().invoke(main, ["install", "status"])

    assert res.exit_code != 0
    assert "missing" in res.output
    # Never operated on the lone init-user deployment.
    assert "Preset:" not in res.output
    assert "Status:" not in res.output


def test_install_status_omitted_profile_resolves_env_deployment(monkeypatch):
    """With --profile omitted (Click default), HEADROOM_DEPLOYMENT_PROFILE selects
    the target so the documented bare command works on an init'd machine."""
    init_user = _status_manifest("init-user")
    monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "init-user")
    monkeypatch.setattr(inst, "load_manifest", lambda p: init_user if p == "init-user" else None)
    monkeypatch.setattr(inst, "list_manifests", lambda: [init_user])
    monkeypatch.setattr(inst, "probe_json", lambda url: None)
    monkeypatch.setattr(inst, "runtime_status", lambda m: "running")
    monkeypatch.setattr(inst, "probe_ready", lambda url: True)

    res = CliRunner().invoke(main, ["install", "status"])

    assert res.exit_code == 0, res.output
    assert "Profile:    init-user" in res.output


def test_install_apply_starts_service_supervisor(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]
        mutations = [object()]
        mutations = []
        targets = ["claude", "codex"]
        artifacts = []

    manifest = Manifest()

    monkeypatch.setattr("headroom.cli.install.build_manifest", lambda **_: manifest)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations",
        lambda deployment: calls.append("apply") or [],
    )
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr(
        "headroom.cli.install.save_manifest", lambda deployment: calls.append("save")
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda deployment: calls.append("start_service")
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent", lambda profile: calls.append("start_agent")
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_persistent_docker",
        lambda deployment: calls.append("start_docker"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")

    result = runner.invoke(main, ["install", "apply"])

    assert result.exit_code == 0, result.output
    assert "Installed persistent deployment 'default'" in result.output
    assert "Targets: claude, codex" in result.output
    assert calls == ["save", "save", "start_service", "apply", "save"]


def test_install_apply_announces_windows_service_fallback(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-task"
        runtime_kind = "python"
        supervisor_kind = "task"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations: list[object] = []
        targets: list[str] = []
        artifacts: list[object] = []

    monkeypatch.setattr("headroom.cli.install._is_windows", lambda: True)
    monkeypatch.setattr("headroom.cli.install.build_manifest", lambda **_: Manifest())
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")
    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent", lambda profile: calls.append("start_agent")
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )

    result = runner.invoke(main, ["install", "apply", "--preset", "persistent-service"])

    assert result.exit_code == 0, result.output
    assert "Falling back to persistent-task with Task Scheduler" in result.output
    assert "sc.exe" not in result.output
    assert calls == ["start_agent"]


def test_install_apply_forwards_no_http2_to_build_manifest(monkeypatch) -> None:
    runner = CliRunner()
    captured: dict[str, object] = {}

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]
        mutations = [object()]
        targets = ["claude"]
        mutations = []
        artifacts = []

    manifest = Manifest()

    def fake_build_manifest(**kwargs):
        captured.update(kwargs)
        return manifest

    monkeypatch.setattr("headroom.cli.install.build_manifest", fake_build_manifest)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_supervisor", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_detached_agent", lambda profile: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )

    result = runner.invoke(main, ["install", "apply", "--no-http2"])

    assert result.exit_code == 0, result.output
    assert captured["no_http2"] is True


def _patch_apply_pipeline(monkeypatch, captured: dict[str, object]):
    """Stub out the apply side effects and capture ``build_manifest`` kwargs."""

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        targets = ["claude"]
        mutations: list = []
        artifacts: list = []

    def fake_build_manifest(**kwargs):
        captured.update(kwargs)
        return Manifest()

    monkeypatch.setattr("headroom.cli.install.build_manifest", fake_build_manifest)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_supervisor", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_detached_agent", lambda profile: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )


def test_install_apply_honors_headroom_port_env(monkeypatch) -> None:
    """An explicit HEADROOM_PORT must reach build_manifest, like `proxy --port` honors it.

    Regression for #3072 bug 1: `install apply` ignored HEADROOM_PORT and always
    configured 8787 because the --port option had no envvar binding.
    """
    captured: dict[str, object] = {}
    _patch_apply_pipeline(monkeypatch, captured)
    monkeypatch.setenv("HEADROOM_PORT", "8788")

    result = CliRunner().invoke(main, ["install", "apply"])

    assert result.exit_code == 0, result.output
    assert captured["port"] == 8788


def test_install_apply_explicit_port_overrides_env(monkeypatch) -> None:
    """An explicit --port still wins over HEADROOM_PORT (Click precedence)."""
    captured: dict[str, object] = {}
    _patch_apply_pipeline(monkeypatch, captured)
    monkeypatch.setenv("HEADROOM_PORT", "8788")

    result = CliRunner().invoke(main, ["install", "apply", "--port", "9999"])

    assert result.exit_code == 0, result.output
    assert captured["port"] == 9999


def test_deploy_honors_headroom_port_env(monkeypatch) -> None:
    """`headroom deploy` must honor HEADROOM_PORT the same way (#3072 bug 1)."""
    captured: dict[str, object] = {}

    plan = SimpleNamespace(
        preset="persistent-service",
        runtime="python",
        reason="test",
        supervisor_kind="service",
        base_env={},
    )
    manifest = SimpleNamespace(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        port=0,
        health_url="http://127.0.0.1:8788/readyz",
        targets=["claude"],
    )

    def fake_build(**kwargs):
        captured.update(kwargs)
        return manifest

    monkeypatch.setattr(
        "headroom.cli.install._select_turnkey_plan", lambda prefer_docker=True: plan
    )
    monkeypatch.setattr("headroom.cli.install._build_deployment_manifest", fake_build)
    monkeypatch.setattr("headroom.cli.install._apply_manifest", lambda m: None)
    monkeypatch.setattr("headroom.cli.install._echo_installed", lambda m, prefix="": None)
    monkeypatch.setenv("HEADROOM_PORT", "8788")

    result = CliRunner().invoke(main, ["deploy"])

    assert result.exit_code == 0, result.output
    assert captured["port"] == 8788


def test_install_apply_help_lists_no_http2() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["install", "apply", "--help"])

    assert result.exit_code == 0, result.output
    assert "--no-http2" in result.output


def test_capture_passthrough_env_skips_empty_and_unrelated() -> None:
    from headroom.cli.install import _capture_passthrough_env

    captured = _capture_passthrough_env(
        {
            "ANTHROPIC_TARGET_API_URL": "https://gw.example/v1",
            "OPENAI_TARGET_API_URL": "",  # unset-equivalent, must be skipped
            "SOME_UNRELATED_VAR": "x",
        }
    )

    assert captured == {"ANTHROPIC_TARGET_API_URL": "https://gw.example/v1"}


def _apply_capturing_build_manifest(monkeypatch) -> dict[str, object]:
    """Stub install-apply side effects and return the captured build_manifest kwargs."""
    captured: dict[str, object] = {}

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        targets = ["claude"]
        mutations: list[object] = []
        artifacts: list[object] = []

    def fake_build_manifest(**kwargs):
        captured.update(kwargs)
        return Manifest()

    monkeypatch.setattr("headroom.cli.install.build_manifest", fake_build_manifest)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_supervisor", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_detached_agent", lambda profile: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )
    return captured


def test_install_apply_captures_target_api_url_from_env(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_TARGET_API_URL", "https://gateway.internal/v1")
    captured = _apply_capturing_build_manifest(monkeypatch)

    result = CliRunner().invoke(main, ["install", "apply"])

    assert result.exit_code == 0, result.output
    # The exported gateway URL rode into the manifest env so the supervised
    # proxy forwards there instead of the public Anthropic endpoint (#2240).
    assert captured["extra_env"]["ANTHROPIC_TARGET_API_URL"] == "https://gateway.internal/v1"


def test_install_apply_explicit_env_overrides_captured(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_TARGET_API_URL", "https://auto.internal/v1")
    captured = _apply_capturing_build_manifest(monkeypatch)

    result = CliRunner().invoke(
        main,
        ["install", "apply", "--env", "ANTHROPIC_TARGET_API_URL=https://explicit.internal/v1"],
    )

    assert result.exit_code == 0, result.output
    # An explicit --env must win over the auto-captured value.
    assert captured["extra_env"]["ANTHROPIC_TARGET_API_URL"] == "https://explicit.internal/v1"


@pytest.mark.parametrize(
    ("anthropic_url", "openai_url", "anthropic_target", "openai_target"),
    [
        (None, None, "default", "default"),
        ("", "", "default", "default"),
        ("https://anthropic-user:fake-secret@anthropic.invalid/v1", None, "configured", "default"),
        (None, "https://openai-user:fake-secret@openai.invalid/v1", "default", "configured"),
        (
            "https://anthropic-user:fake-secret@anthropic.invalid/v1",
            "https://openai-user:fake-secret@openai.invalid/v1",
            "configured",
            "configured",
        ),
    ],
)
def test_install_status_includes_protocol_targets_from_health_probe(
    monkeypatch, anthropic_url, openai_url, anthropic_target, openai_target
) -> None:
    monkeypatch.setattr(inst, "load_manifest", lambda profile: _status_manifest(profile))
    monkeypatch.setattr(inst, "runtime_status", lambda manifest: "running")
    monkeypatch.setattr(inst, "probe_ready", lambda url: True)
    monkeypatch.setattr(
        inst,
        "probe_json",
        lambda url: {
            "config": {
                "backend": "openai",
                "anthropic_api_url": anthropic_url,
                "openai_api_url": openai_url,
            }
        },
    )

    result = CliRunner().invoke(main, ["install", "status"])

    assert result.exit_code == 0, result.output
    assert "Status:     running" in result.output
    assert "Healthy:    yes" in result.output
    assert "Default backend:  openai" in result.output
    assert f"Anthropic target: {anthropic_target}" in result.output
    assert f"OpenAI target:    {openai_target}" in result.output
    for secret in ("fake-secret", "anthropic-user", "openai-user", ".invalid"):
        assert secret not in result.output


def test_install_status_treats_ready_proxy_as_running(monkeypatch) -> None:
    """Health wins when PID/container bookkeeping incorrectly says stopped.

    Regression for #3072 bug 2: status previously printed the contradictory
    pair ``Status: stopped`` and ``Healthy: yes`` while doctor correctly
    reported the same proxy as running.
    """
    manifest = _status_manifest("default")
    monkeypatch.setattr(inst, "load_manifest", lambda profile: manifest)
    monkeypatch.setattr(inst, "probe_json", lambda url: None)
    monkeypatch.setattr(inst, "probe_ready", lambda url: True)
    monkeypatch.setattr(inst, "runtime_status", lambda deployment: "stopped")

    result = CliRunner().invoke(main, ["install", "status"])

    assert result.exit_code == 0, result.output
    assert "Status:     running" in result.output
    assert "Healthy:    yes" in result.output
    assert "Status:     stopped" not in result.output


def test_install_status_keeps_runtime_status_when_not_ready(monkeypatch) -> None:
    """An unhealthy live process remains distinguishable from a stopped one."""
    manifest = _status_manifest("default")
    monkeypatch.setattr(inst, "load_manifest", lambda profile: manifest)
    monkeypatch.setattr(inst, "probe_json", lambda url: None)
    monkeypatch.setattr(inst, "probe_ready", lambda url: False)
    monkeypatch.setattr(inst, "runtime_status", lambda deployment: "running")

    result = CliRunner().invoke(main, ["install", "status"])

    assert result.exit_code == 0, result.output
    assert "Status:     running" in result.output
    assert "Healthy:    no" in result.output


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "healthy"},
        {"config": {}},
        {"config": {"backend": "anthropic"}},
        {"config": None},
        {"config": "not-a-config"},
        {"config": []},
        {"config": 42},
        {"config": {"anthropic_api_url": False, "openai_api_url": 0}},
        {"config": {"anthropic_api_url": [], "openai_api_url": {}}},
        {"config": {"anthropic_api_url": ["malformed"], "openai_api_url": {"url": "bad"}}},
    ],
)
def test_install_status_survives_unavailable_config(monkeypatch, payload) -> None:
    """Redacted or malformed config is unknown, not evidence of unset URLs."""
    monkeypatch.setattr(inst, "load_manifest", lambda profile: _status_manifest(profile))
    monkeypatch.setattr(inst, "runtime_status", lambda manifest: "running")
    monkeypatch.setattr(inst, "probe_ready", lambda url: True)
    monkeypatch.setattr(inst, "probe_json", lambda url: payload)

    result = CliRunner().invoke(main, ["install", "status"])

    assert result.exit_code == 0, result.output
    assert "Default backend:  anthropic" in result.output
    assert "Anthropic target: unknown" in result.output
    assert "OpenAI target:    unknown" in result.output


@pytest.mark.parametrize(
    ("payload", "anthropic_target", "openai_target"),
    [
        ({"status": "healthy", "ready": True}, "unknown", "unknown"),
        ({"config": {}}, "unknown", "unknown"),
        (
            {"config": {"anthropic_api_url": None, "openai_api_url": None}},
            "default",
            "default",
        ),
        (
            {"config": {"openai_api_url": "https://user:fake-secret@openai.invalid/v1"}},
            "unknown",
            "configured",
        ),
        ({"config": {"anthropic_api_url": ""}}, "default", "unknown"),
        ({"config": {"anthropic_api_url": False, "openai_api_url": None}}, "unknown", "default"),
    ],
)
def test_install_status_probes_live_health_response(
    tmp_path, monkeypatch, payload, anthropic_target, openai_target
) -> None:
    """Exercise manifest persistence, HTTP probes and CLI rendering together.

    The redacted response is the shape returned to an untrusted Docker bridge
    peer. This fixture is an HTTP server, not a Docker networking test.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setenv("HEADROOM_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("HEADROOM_DEPLOYMENT_PROFILE", raising=False)
    requests = []

    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = json.dumps({"ready": True} if self.path == "/readyz" else payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), HealthHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            save_manifest_strict(
                DeploymentManifest(
                    profile="status-proof",
                    preset="persistent-task",
                    runtime_kind="python",
                    supervisor_kind="none",
                    scope="user",
                    provider_mode="manual",
                    targets=[],
                    port=port,
                    host="127.0.0.1",
                    backend="anthropic",
                    health_url=f"http://127.0.0.1:{port}/readyz",
                    base_env={
                        "OPENAI_TARGET_API_URL": "https://stale:fake-secret@stale.invalid/v1"
                    },
                )
            )

            result = CliRunner().invoke(main, ["install", "status", "--profile", "status-proof"])
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert result.exit_code == 0, result.output
    assert requests == ["/health", "/readyz"]
    assert "Status:     running" in result.output
    assert "Healthy:    yes" in result.output
    assert "Default backend:  anthropic" in result.output
    assert f"Anthropic target: {anthropic_target}" in result.output
    assert f"OpenAI target:    {openai_target}" in result.output
    assert "fake-secret" not in result.output
    assert ".invalid" not in result.output


def test_install_restart_uses_internal_helpers(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr(
        "headroom.cli.install.revert_mutations",
        lambda manifest, **kwargs: calls.append("revert"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.stop_supervisor", lambda manifest: calls.append("stop_supervisor")
    )
    monkeypatch.setattr(
        "headroom.cli.install.stop_runtime", lambda manifest: calls.append("stop_runtime")
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda manifest: calls.append("start_supervisor")
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda manifest, timeout_seconds=45, **kwargs: True
    )
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations", lambda manifest: calls.append("apply") or []
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda manifest: calls.append("save"))
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.wait_stopped", lambda manifest: True)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")

    result = runner.invoke(main, ["install", "restart"])

    assert result.exit_code == 0, result.output
    assert "Restarted deployment 'default'." in result.output
    assert calls == [
        "revert",
        "save",
        "stop_supervisor",
        "stop_runtime",
        "start_supervisor",
        "apply",
        "save",
    ]


@pytest.mark.parametrize("supervisor_kind", ["service", "task"])
def test_stop_deployment_stops_external_supervisor_before_docker(
    monkeypatch, supervisor_kind: str
) -> None:
    calls: list[str] = []
    manifest = SimpleNamespace(
        profile="default",
        preset="persistent-service",
        runtime_kind="docker",
        supervisor_kind=supervisor_kind,
        health_url="http://127.0.0.1:8787/readyz",
    )
    monkeypatch.setattr(inst, "stop_supervisor", lambda current: calls.append("supervisor"))
    monkeypatch.setattr(inst, "stop_runtime", lambda current: calls.append("runtime"))
    monkeypatch.setattr(inst, "wait_stopped", lambda current: calls.append("wait_stopped") or True)

    inst._stop_deployment(manifest)

    assert calls == ["supervisor", "runtime", "wait_stopped"]


def test_stop_deployment_stops_docker_even_when_supervisor_stop_fails(monkeypatch) -> None:
    calls: list[str] = []
    manifest = SimpleNamespace(
        profile="default",
        preset="persistent-service",
        runtime_kind="docker",
        supervisor_kind="service",
    )

    def fail_supervisor(current):
        calls.append("supervisor")
        raise RuntimeError("supervisor unavailable")

    monkeypatch.setattr(inst, "stop_supervisor", fail_supervisor)
    monkeypatch.setattr(inst, "stop_runtime", lambda current: calls.append("runtime"))

    with pytest.raises(RuntimeError, match="supervisor unavailable"):
        inst._stop_deployment(manifest)
    assert calls == ["supervisor", "runtime"]


def test_remove_deployment_retains_manifest_when_supervisor_stop_fails(monkeypatch) -> None:
    calls: list[str] = []
    manifest = SimpleNamespace(
        profile="default",
        preset="persistent-service",
        runtime_kind="docker",
        supervisor_kind="service",
        mutations=[],
    )
    monkeypatch.setattr(
        inst,
        "stop_supervisor",
        lambda current: (_ for _ in ()).throw(RuntimeError("supervisor unavailable")),
    )
    monkeypatch.setattr(inst, "stop_runtime", lambda current: calls.append("runtime"))
    monkeypatch.setattr(
        inst, "remove_supervisor", lambda current: calls.append("remove-supervisor")
    )
    monkeypatch.setattr(inst, "delete_manifest", lambda profile: calls.append("delete"))

    with pytest.raises(RuntimeError, match="supervisor unavailable"):
        inst._remove_deployment(manifest)
    assert calls == ["runtime", "remove-supervisor"]


def test_remove_deployment_reports_all_cleanup_failures(monkeypatch) -> None:
    manifest = SimpleNamespace(profile="default", mutations=[object()])
    monkeypatch.setattr(
        inst,
        "_deactivate_deployment_mutations",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("mutation failed")),
    )
    monkeypatch.setattr(
        inst,
        "_stop_deployment",
        lambda current: (_ for _ in ()).throw(RuntimeError("runtime failed")),
    )
    monkeypatch.setattr(
        inst,
        "remove_supervisor",
        lambda current: (_ for _ in ()).throw(RuntimeError("supervisor failed")),
    )

    with pytest.raises(RuntimeError) as exc:
        inst._remove_deployment(manifest)

    message = str(exc.value)
    assert all(
        item in message for item in ("mutation failed", "runtime failed", "supervisor failed")
    )


def _restart_race_manifest():
    class Manifest:
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        port = 8787
        health_url = "http://127.0.0.1:8787/readyz"
        backend = "anthropic"
        targets: list[str] = []
        tool_envs: dict[str, dict[str, str]] = {}
        mutations: list = []

    return Manifest()


def test_install_restart_waits_for_old_process_before_starting(monkeypatch) -> None:
    """#3658: the old proxy still answers /readyz right after stop; restart must
    wait for it to go away, otherwise start is skipped and the service stays down."""

    runner = CliRunner()
    calls: list[str] = []

    monkeypatch.setattr(
        "headroom.cli.install.load_manifest", lambda profile: _restart_race_manifest()
    )
    monkeypatch.setattr(
        "headroom.cli.install.stop_supervisor", lambda manifest: calls.append("stop_supervisor")
    )
    monkeypatch.setattr(
        "headroom.cli.install.stop_runtime", lambda manifest: calls.append("stop_runtime")
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_stopped",
        lambda manifest, timeout_seconds=15: calls.append("wait_stopped") or True,
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda manifest: calls.append("start_supervisor")
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready",
        lambda manifest, timeout_seconds=45, **kwargs: True,
    )
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda manifest: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda manifest: None)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")

    result = runner.invoke(main, ["install", "restart"])

    assert result.exit_code == 0, result.output
    assert calls == ["stop_supervisor", "stop_runtime", "wait_stopped", "start_supervisor"]


@pytest.mark.parametrize("command", ["stop", "restart"])
def test_install_stop_and_restart_fail_when_old_process_never_stops(monkeypatch, command) -> None:
    runner = CliRunner()
    calls: list[str] = []

    monkeypatch.setattr(
        "headroom.cli.install.load_manifest", lambda profile: _restart_race_manifest()
    )
    monkeypatch.setattr("headroom.cli.install.stop_supervisor", lambda manifest: None)
    monkeypatch.setattr("headroom.cli.install.stop_runtime", lambda manifest: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_stopped", lambda manifest, timeout_seconds=15: False
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda manifest: calls.append("start_supervisor")
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda manifest: None)

    result = runner.invoke(main, ["install", command])

    assert result.exit_code != 0
    assert "still answering" in result.output
    assert "deployment 'default'." not in result.output
    assert calls == []


def test_install_start_noops_when_already_healthy(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = build_tool_envs(8787, "anthropic", ["claude"])
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "running")
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: True)
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda manifest: calls.append("start_supervisor")
    )

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code == 0, result.output
    assert "Started deployment 'default'." in result.output
    assert calls == []


def test_start_deployment_requires_identity_for_post_start_readiness(monkeypatch) -> None:
    manifest = SimpleNamespace(
        profile="default",
        preset="persistent-task",
        runtime_kind="python",
        supervisor_kind="none",
        health_url="http://127.0.0.1:8787/readyz",
    )
    waits: list[dict[str, object]] = []
    monkeypatch.setattr(inst, "runtime_status", lambda current: "stopped")
    monkeypatch.setattr(inst, "start_detached_agent", lambda profile: None)
    monkeypatch.setattr(
        inst,
        "wait_ready",
        lambda current, timeout_seconds, **kwargs: waits.append(kwargs) or True,
    )

    inst._start_deployment(manifest, assume_start_lock=True)

    assert waits == [{"require_identity": True}]


def test_install_start_noops_for_healthy_docker_without_docker_on_path(monkeypatch) -> None:
    runner = CliRunner()

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = build_tool_envs(8787, "anthropic", ["claude"])
        profile = "default"
        preset = "persistent-docker"
        runtime_kind = "docker"
        supervisor_kind = "none"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "running")
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: True)
    monkeypatch.setattr("headroom.cli.install.shutil.which", lambda name, *args, **kwargs: None)

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code != 0
    assert "docker' was not found on PATH" in result.output


def test_install_start_does_not_spawn_when_start_lock_is_contended(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = []

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield False

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda manifest: calls.append("start_supervisor")
    )

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code == 0, result.output
    assert "start is already in progress" in result.output
    assert calls == []


def test_install_start_restarts_wedged_runtime_under_single_lock(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    probe_calls = {"count": 0}

    def fake_probe_ready(url: str) -> bool:
        probe_calls["count"] += 1
        return probe_calls["count"] > 2

    monkeypatch.setattr("headroom.cli.install.probe_ready", fake_probe_ready)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "running")
    wait_results = iter([False, True])
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready",
        lambda manifest, timeout_seconds, **kwargs: next(wait_results),
    )
    monkeypatch.setattr(
        "headroom.cli.install.revert_mutations",
        lambda manifest, **kwargs: calls.append("revert"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations", lambda manifest: calls.append("apply") or []
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda manifest: calls.append("save"))
    monkeypatch.setattr("headroom.cli.install.stop_runtime", lambda manifest: calls.append("stop"))
    monkeypatch.setattr(
        "headroom.cli.install.start_supervisor", lambda manifest: calls.append("start_supervisor")
    )

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code == 0, result.output
    assert calls == ["revert", "save", "stop", "start_supervisor", "apply", "save"]


def test_install_apply_rejects_invalid_profile() -> None:
    runner = CliRunner()

    result = runner.invoke(main, ["install", "apply", "--profile", "../bad"])

    assert result.exit_code != 0
    assert "Invalid profile name '../bad'" in result.output


def test_install_apply_rejects_provider_scope_targets_without_support() -> None:
    runner = CliRunner()

    result = runner.invoke(
        main,
        ["install", "apply", "--scope", "provider", "--providers", "manual", "--target", "copilot"],
    )

    assert result.exit_code != 0
    assert "Provider scope supports only claude, codex, openclaw, and opencode" in result.output


def test_install_apply_accepts_opencode_target(monkeypatch) -> None:
    runner = CliRunner()
    captured: dict[str, object] = {}

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "provider"
        health_url = "http://127.0.0.1:8787/readyz"
        targets = ["opencode"]
        mutations = []
        artifacts = []

    manifest = Manifest()

    def fake_build_manifest(**kwargs):
        captured.update(kwargs)
        return manifest

    monkeypatch.setattr("headroom.cli.install.build_manifest", fake_build_manifest)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_supervisor", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.start_detached_agent", lambda profile: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )

    result = runner.invoke(
        main,
        [
            "install",
            "apply",
            "--scope",
            "provider",
            "--providers",
            "manual",
            "--target",
            "opencode",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["targets"] == ["opencode"]
    assert "Targets: opencode" in result.output


def test_install_apply_old_removal_failure_is_actionable_and_does_not_start_new(
    monkeypatch,
) -> None:
    previous = SimpleNamespace(profile="default")
    new = SimpleNamespace(profile="default", artifacts=[], mutations=[])
    calls: list[str] = []
    monkeypatch.setattr(inst, "load_manifest", lambda profile: previous)
    monkeypatch.setattr(inst, "_save_recovery_snapshot", lambda *args: calls.append("snapshot"))
    monkeypatch.setattr(
        inst,
        "_remove_deployment",
        lambda manifest, **kwargs: (_ for _ in ()).throw(RuntimeError("old removal failed")),
    )
    monkeypatch.setattr(inst, "_start_deployment", lambda manifest: calls.append("start"))

    with pytest.raises(click.ClickException) as exc:
        inst._apply_manifest(new)

    assert "old removal failed" in str(exc.value)
    assert "no new owner was started" in str(exc.value)
    assert calls == ["snapshot"]


def test_install_apply_uses_requested_profile_for_recovery_snapshot(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    previous = DeploymentManifest(
        profile="loaded-profile",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["old"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    new = DeploymentManifest(
        profile="requested-profile",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["new"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    monkeypatch.setattr(inst, "load_manifest", lambda profile: previous)
    monkeypatch.setattr(inst, "_remove_deployment", lambda manifest, **kwargs: None)
    monkeypatch.setattr(inst, "_save_apply_manifest", lambda manifest: None)
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    monkeypatch.setattr(
        inst,
        "_start_deployment",
        lambda manifest: (_ for _ in ()).throw(click.ClickException("startup failed")),
    )

    with pytest.raises(click.ClickException):
        inst._apply_manifest(new)

    assert (tmp_path / ".headroom" / "deploy" / "requested-profile.recovery.json").exists()
    assert not (tmp_path / ".headroom" / "deploy" / "loaded-profile.recovery.json").exists()


def test_restore_deployment_requires_durable_manifest_before_start(monkeypatch) -> None:
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    calls: list[str] = []
    monkeypatch.setattr(inst, "install_supervisor", lambda current, **kwargs: [])
    monkeypatch.setattr(
        inst,
        "_save_apply_manifest",
        lambda current: (_ for _ in ()).throw(OSError("restore manifest busy")),
    )
    monkeypatch.setattr(inst, "_start_deployment", lambda current: calls.append("start"))

    with pytest.raises(OSError, match="restore manifest busy"):
        inst._restore_deployment(manifest)
    assert calls == []


def test_apply_persists_before_darwin_bootstrap_or_start_on_save_failure(monkeypatch) -> None:
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    install_calls: list[bool] = []
    bootstrap_calls: list[str] = []
    start_calls: list[str] = []
    save_calls = 0

    def save(current) -> None:
        nonlocal save_calls
        save_calls += 1
        if save_calls == 2:
            raise OSError("active manifest busy")

    def install(current, *, start=True):
        install_calls.append(start)
        if start:
            bootstrap_calls.append(current.profile)
        return []

    monkeypatch.setattr(inst, "load_manifest", lambda profile: None)
    monkeypatch.setattr(inst, "_save_apply_manifest", save)
    monkeypatch.setattr(inst, "install_supervisor", install)
    monkeypatch.setattr(
        inst, "_start_deployment", lambda current: start_calls.append(current.profile)
    )
    monkeypatch.setattr(inst, "_remove_deployment", lambda current, **kwargs: None)

    with pytest.raises(click.ClickException, match="active manifest busy"):
        inst._apply_manifest(manifest)

    assert install_calls == [False]
    assert bootstrap_calls == []
    assert start_calls == []


def test_activate_mutations_reverts_side_effects_when_strict_save_fails(monkeypatch) -> None:
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    mutation = ManagedMutation(target="env", kind="shell-block", path="settings")
    reverted: list[ManagedMutation] = []
    monkeypatch.setattr(inst, "apply_mutations", lambda current: [mutation])
    monkeypatch.setattr(
        inst,
        "_save_apply_manifest",
        lambda current: (_ for _ in ()).throw(OSError("manifest busy")),
    )
    monkeypatch.setattr(
        inst,
        "revert_mutations",
        lambda current, **kwargs: reverted.extend(current.mutations),
    )

    with pytest.raises(OSError, match="manifest busy"):
        inst._activate_deployment_mutations(manifest)
    assert reverted == [mutation]
    assert manifest.mutations == []


def test_recovery_snapshot_delete_failure_is_actionable(monkeypatch) -> None:
    monkeypatch.setattr(
        inst,
        "delete_recovery_manifest",
        lambda profile: (_ for _ in ()).throw(OSError("snapshot busy")),
    )

    with pytest.raises(click.ClickException, match="could not be deleted") as exc:
        inst._delete_recovery_snapshot("default")
    assert "snapshot busy" in str(exc.value)
    assert "retained" in str(exc.value)


def test_install_apply_keeps_new_owner_recovery_fail_closed(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["old"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    new = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["new"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )

    monkeypatch.setattr(inst, "load_manifest", lambda profile: previous)

    def remove(manifest, **kwargs):
        if manifest is new:
            raise RuntimeError("new deployment cleanup failed")

    monkeypatch.setattr(inst, "_remove_deployment", remove)
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    monkeypatch.setattr(
        inst,
        "_start_deployment",
        lambda manifest: (_ for _ in ()).throw(click.ClickException("startup failed")),
    )

    with pytest.raises(click.ClickException):
        inst._apply_manifest(new)

    owner = load_state_manifest("default")
    assert owner is not None
    assert owner.targets == ["new"]
    recovery = tmp_path / ".headroom" / "deploy" / "default.recovery.json"
    assert json.loads(recovery.read_text(encoding="utf-8"))["targets"] == ["old"]


def test_install_apply_keeps_snapshot_when_active_persistence_fails(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["old"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    new = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["new"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    monkeypatch.setattr(inst, "load_manifest", lambda profile: previous)
    monkeypatch.setattr(inst, "_remove_deployment", lambda manifest, **kwargs: None)
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    saves = 0

    def fail_active_save(manifest):
        nonlocal saves
        saves += 1
        if saves == 1:
            inst.save_manifest_strict(manifest)
            return
        raise OSError("active manifest busy")

    monkeypatch.setattr(inst, "_save_apply_manifest", fail_active_save)

    with pytest.raises(click.ClickException):
        inst._apply_manifest(new)

    owner = load_state_manifest("default")
    assert owner is not None
    assert owner.targets == ["new"]
    recovery = tmp_path / ".headroom" / "deploy" / "default.recovery.json"
    assert json.loads(recovery.read_text(encoding="utf-8"))["targets"] == ["old"]


def test_install_start_rejects_task_lifecycle(monkeypatch) -> None:
    runner = CliRunner()

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-task"
        runtime_kind = "python"
        supervisor_kind = "task"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code != 0
    assert "headroom install start" in result.output


def test_install_apply_uses_docker_runtime_for_persistent_docker(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-docker"
        runtime_kind = "docker"
        supervisor_kind = "none"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        container_name = "headroom-default"
        targets: list[str] = []
        mutations = []
        artifacts = []

    monkeypatch.setattr("headroom.cli.install.build_manifest", lambda **_: Manifest())
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda deployment: "stopped")

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install.start_persistent_docker",
        lambda deployment: calls.append("start_docker"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda deployment: "stopped")
    # _start_deployment guards the persistent-docker preset with
    # `shutil.which("docker")`. Fake docker as present so the test exercises the
    # runtime-selection path itself rather than the host's docker install —
    # otherwise it passes on dev machines with Docker but fails on CI runners
    # (e.g. macos-latest) that have no docker on PATH.
    monkeypatch.setattr(
        "headroom.cli.install.shutil.which",
        lambda name, *args, **kwargs: "/usr/local/bin/docker" if name == "docker" else None,
    )

    result = runner.invoke(main, ["install", "apply", "--preset", "persistent-docker"])

    assert result.exit_code == 0, result.output
    assert calls == ["start_docker"]


def test_deploy_prefers_docker_when_available(monkeypatch) -> None:
    runner = CliRunner()
    captured: dict[str, object] = {}
    calls: list[str] = []

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-docker"
        runtime_kind = "docker"
        supervisor_kind = "none"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        targets = ["claude", "codex"]
        mutations = []
        artifacts = []

    def fake_build(**kwargs):
        captured.update(kwargs)
        return Manifest()

    monkeypatch.setattr(
        "headroom.cli.install._command_available", lambda command: command == "docker"
    )
    monkeypatch.setattr(
        "headroom.cli.install.shutil.which",
        lambda name, *args, **kwargs: "/usr/local/bin/docker" if name == "docker" else None,
    )
    monkeypatch.setattr("headroom.cli.install.build_manifest", fake_build)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda deployment: "stopped")

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install.start_persistent_docker",
        lambda deployment: calls.append("start_docker"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )

    result = runner.invoke(main, ["deploy"])

    assert result.exit_code == 0, result.output
    assert "Selected persistent-docker" in result.output
    assert "Deployed turnkey deployment 'default'" in result.output
    assert captured["preset"] == "persistent-docker"
    assert captured["runtime_kind"] == "docker"
    assert calls == ["start_docker"]


def test_deploy_prefers_gpu_docker_when_available(monkeypatch) -> None:
    runner = CliRunner()
    captured: dict[str, object] = {}

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-docker"
        runtime_kind = "docker"
        supervisor_kind = "none"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        targets: list[str] = []
        base_env: dict[str, str] = {}
        mutations = []
        artifacts = []

    manifest = Manifest()

    def fake_build(**kwargs):
        captured.update(kwargs)
        return manifest

    monkeypatch.setattr("headroom.cli.install._detect_nvidia_gpu_names", lambda: ["RTX 4090"])
    monkeypatch.setattr("headroom.cli.install._docker_supports_nvidia_gpus", lambda: True)
    monkeypatch.setattr(
        "headroom.cli.install.shutil.which",
        lambda name, *args, **kwargs: "/usr/local/bin/docker" if name == "docker" else None,
    )
    monkeypatch.setattr("headroom.cli.install.build_manifest", fake_build)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr("headroom.cli.install.install_supervisor", lambda deployment, **kwargs: [])
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda deployment: "stopped")

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr("headroom.cli.install.start_persistent_docker", lambda deployment: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )

    result = runner.invoke(main, ["deploy"])

    assert result.exit_code == 0, result.output
    assert "RTX 4090" in result.output
    assert captured["preset"] == "persistent-docker"
    assert captured["runtime_kind"] == "docker"
    assert manifest.base_env["HEADROOM_DOCKER_GPUS"] == "all"


def test_deploy_falls_back_to_detached_python_without_supervisor(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-task"
        runtime_kind = "python"
        supervisor_kind = "task"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        targets: list[str] = []
        mutations = []
        artifacts = []

    manifest = Manifest()

    monkeypatch.setattr("headroom.cli.install._command_available", lambda command: False)
    monkeypatch.setattr("headroom.cli.install.build_manifest", lambda **_: manifest)
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: None)
    monkeypatch.setattr("headroom.cli.install.apply_mutations", lambda deployment: [])
    monkeypatch.setattr(
        "headroom.cli.install.install_supervisor",
        lambda deployment, **kwargs: calls.append(f"supervisor:{deployment.supervisor_kind}") or [],
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda deployment: None)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda deployment: "stopped")

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent",
        lambda profile: calls.append(f"agent:{profile}"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda deployment, timeout_seconds=45, **kwargs: True
    )

    result = runner.invoke(main, ["deploy", "--no-docker"])

    assert result.exit_code == 0, result.output
    assert "No supported supervisor was detected" in result.output
    assert manifest.supervisor_kind == "none"
    assert calls == ["supervisor:none", "agent:default"]


def test_install_remove_retains_manifest_when_runtime_teardown_errors(monkeypatch) -> None:
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr(
        "headroom.cli.install.revert_mutations",
        lambda manifest, **kwargs: calls.append("revert"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.stop_supervisor",
        lambda manifest: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(
        "headroom.cli.install.stop_runtime",
        lambda manifest: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    monkeypatch.setattr(
        "headroom.cli.install.remove_supervisor", lambda manifest: calls.append("remove_supervisor")
    )
    monkeypatch.setattr(
        "headroom.cli.install.delete_manifest", lambda profile: calls.append("delete")
    )

    result = runner.invoke(main, ["install", "remove"])

    assert result.exit_code != 0
    assert "Error: Failed to remove deployment 'default': cleanup failed:" in result.output
    assert "Traceback" not in result.output
    assert calls == ["revert", "remove_supervisor"]


def test_install_agent_ensure_reports_already_healthy(monkeypatch) -> None:
    runner = CliRunner()

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = []

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "running")
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: True)

    result = runner.invoke(main, ["install", "agent", "ensure"])

    assert result.exit_code == 0, result.output
    assert "already healthy" in result.output


def test_install_agent_run_exits_with_foreground_status(monkeypatch) -> None:
    runner = CliRunner()

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.run_foreground", lambda manifest: 7)

    result = runner.invoke(main, ["install", "agent", "run"])

    assert result.exit_code == 7


def test_install_agent_ensure_no_spawn_when_lock_not_acquired(monkeypatch) -> None:
    """Ensure does not spawn a runtime when the start lock is contended."""
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield False

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent",
        lambda profile: calls.append("start_agent"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_persistent_docker",
        lambda manifest: calls.append("start_docker"),
    )

    result = runner.invoke(main, ["install", "agent", "ensure"])
    assert result.exit_code == 0, result.output
    assert "already in progress" in result.output
    assert calls == []


def test_install_agent_ensure_stops_wedged_runtime_before_restart(monkeypatch) -> None:
    """Ensure stops a wedged runtime (running but not ready) before starting fresh."""
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"
        preset = "persistent-task"
        supervisor_kind = "none"
        scope = "user"
        mutations = []
        scope = "user"
        mutations = []
        scope = "user"
        mutations = []
        scope = "user"
        mutations = [object()]

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "running")
    wait_calls: list[dict[str, object]] = []

    def fake_wait_ready(manifest, timeout_seconds, **kwargs):
        wait_calls.append(kwargs)
        return False

    monkeypatch.setattr("headroom.cli.install.wait_ready", fake_wait_ready)
    monkeypatch.setattr(
        "headroom.cli.install.revert_mutations",
        lambda manifest, **kwargs: calls.append("revert"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations", lambda manifest: calls.append("apply") or []
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda manifest: calls.append("save"))
    monkeypatch.setattr("headroom.cli.install.stop_runtime", lambda manifest: calls.append("stop"))
    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent",
        lambda profile: calls.append("start_agent"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_persistent_docker",
        lambda manifest: calls.append("start_docker"),
    )

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install._start_deployment",
        lambda manifest, **kwargs: calls.append("start_deployment"),
    )

    result = runner.invoke(main, ["install", "agent", "ensure"])
    assert result.exit_code == 0, result.output
    # stop must come before start_deployment — that's the bug guard.
    assert calls.index("revert") < calls.index("stop")
    assert calls.index("stop") < calls.index("start_deployment")
    assert calls.index("start_deployment") < calls.index("apply")
    assert wait_calls == [{"require_identity": True}]
    assert "start_agent" not in calls
    assert "start_docker" not in calls


def test_install_agent_ensure_starts_when_stopped_and_lock_acquired(monkeypatch) -> None:
    """Ensure starts a runtime when none is running and lock is acquired."""
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"
        preset = "persistent-task"
        supervisor_kind = "none"
        scope = "user"
        mutations = []

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations", lambda manifest: calls.append("apply") or []
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda manifest: calls.append("save"))
    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent",
        lambda profile: calls.append("start_agent"),
    )
    monkeypatch.setattr(
        "headroom.cli.install.start_persistent_docker",
        lambda manifest: calls.append("start_docker"),
    )

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda manifest, timeout_seconds, **kwargs: True
    )

    result = runner.invoke(main, ["install", "agent", "ensure"])
    assert result.exit_code == 0, result.output
    assert calls == ["start_agent", "apply", "save"]


def test_install_agent_ensure_no_duplicate_spawn_after_lock_recheck(monkeypatch) -> None:
    """Ensure does not spawn if proxy becomes ready between initial probe and lock."""
    runner = CliRunner()
    calls: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"

    # First probe_ready (before lock) returns False, second (after lock) returns True
    probe_results = iter([False, True])
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "running")
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: next(probe_results))

    monkeypatch.setattr(
        "headroom.cli.install.start_detached_agent",
        lambda profile: calls.append("start_agent"),
    )

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)

    result = runner.invoke(main, ["install", "agent", "ensure"])
    assert result.exit_code == 0, result.output
    assert "already healthy" in result.output
    assert calls == []


def test_install_agent_ensure_propagates_start_deployment_failure(monkeypatch) -> None:
    """Ensure must exit non-zero and surface the error when _start_deployment fails.

    Regression for review feedback on PR #1301: the previous implementation wrapped
    the guarded block in `except Exception` and returned normally, which made
    a failed ensure indistinguishable from a successful one. Automation callers
    need a non-zero exit code to detect that the deployment did not come up.
    """
    runner = CliRunner()

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs = {}
        profile = "default"
        health_url = "http://127.0.0.1:8787/readyz"
        preset = "persistent-task"
        supervisor_kind = "none"
        scope = "user"
        mutations = []

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: Manifest())
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.cli.install.runtime_status", lambda manifest: "stopped")

    import contextlib

    @contextlib.contextmanager
    def fake_lock(profile):
        yield True

    monkeypatch.setattr("headroom.cli.install.acquire_runtime_start_lock", fake_lock)

    def boom(manifest, **kwargs):
        raise click.ClickException("simulated start failure")

    monkeypatch.setattr("headroom.cli.install._start_deployment", boom)

    result = runner.invoke(main, ["install", "agent", "ensure"])
    assert result.exit_code != 0, f"expected non-zero exit, got {result.exit_code}: {result.output}"
    assert "simulated start failure" in result.output


def test_install_start_reconciles_a_healthy_deployment(monkeypatch) -> None:
    """The regression this whole change exists for.

    ``install start`` activated mutations only when the deployment had NONE
    recorded. A normally-installed, working deployment always has some, so the
    reconcile never ran on the one command the affected users actually type --
    and the stale env var stayed stale forever.
    """
    runner = CliRunner()
    applied: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        # Pre-#746: base URL written, tool search never enabled.
        tool_envs = {"claude": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]  # healthy AND already mutated: the skipped case
        artifacts = []

    manifest = Manifest()
    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: manifest)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: True)
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations", lambda m: applied.append("apply") or []
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda m: None)
    monkeypatch.setattr("headroom.cli.install.start_supervisor", lambda m: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda m, timeout_seconds=None, **kwargs: True
    )

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code == 0, result.output
    assert "ENABLE_TOOL_SEARCH" in manifest.tool_envs["claude"]
    assert applied == ["apply"]  # re-applied so the new key reaches the config


def test_install_start_still_skips_when_nothing_is_pending(monkeypatch) -> None:
    """A deployment that is already current must not be perturbed."""
    runner = CliRunner()
    applied: list[str] = []

    class Manifest:
        targets = ["claude"]
        port = 8787
        backend = "anthropic"
        tool_envs: dict = {}
        profile = "default"
        preset = "persistent-service"
        runtime_kind = "python"
        supervisor_kind = "service"
        scope = "user"
        health_url = "http://127.0.0.1:8787/readyz"
        mutations = [object()]
        artifacts = []

    manifest = Manifest()
    from headroom.cli.install import _reconcile_tool_envs

    _reconcile_tool_envs(manifest)  # bring it fully up to date first

    monkeypatch.setattr("headroom.cli.install.load_manifest", lambda profile: manifest)
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: True)
    monkeypatch.setattr(
        "headroom.cli.install.apply_mutations", lambda m: applied.append("apply") or []
    )
    monkeypatch.setattr("headroom.cli.install.save_manifest", lambda m: None)
    monkeypatch.setattr("headroom.cli.install.start_supervisor", lambda m: None)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda m, timeout_seconds=None, **kwargs: True
    )

    result = runner.invoke(main, ["install", "start"])

    assert result.exit_code == 0, result.output
    assert applied == []


def test_install_apply_rejects_bad_opencode_extra_model_spec(monkeypatch) -> None:
    """A malformed spec fails before anything is deployed (#3970).

    It would otherwise surface only when provider config is applied, after the
    new runtime has started.
    """
    applied: list[object] = []
    monkeypatch.setattr("headroom.cli.install._apply_manifest", applied.append)

    result = CliRunner().invoke(
        main,
        [
            "install",
            "apply",
            "--scope",
            "provider",
            "--providers",
            "manual",
            "--target",
            "opencode",
            "--env",
            "HEADROOM_OPENCODE_EXTRA_MODELS=deepseek-chat=DeepSeek=lots",
        ],
    )

    assert result.exit_code != 0
    assert "non-integer context window" in result.output
    assert applied == []


@pytest.mark.parametrize("lifecycle", ["apply", "restart", "ensure"])
def test_opencode_reactivation_preserves_edits(
    lifecycle: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reapply, restart, and watchdog recovery keep edits made after installation."""
    import contextlib

    from headroom.install.providers import apply_mutations

    monkeypatch.setenv("OPENCODE_CONFIG", str(tmp_path / "opencode.json"))
    config_file = tmp_path / "opencode.json"
    original = {"theme": "original", "mcp": {"local": {}}}
    config_file.write_text(json.dumps(original))
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="none",
        scope="provider",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    apply_mutations(previous)

    edited = json.loads(config_file.read_text())
    edited["theme"] = "edited after install"
    edited["provider"] = {"other": {"name": "User provider"}}
    edited["mcp"]["remote"] = {"url": "https://example.test"}
    config_file.write_text(json.dumps(edited))

    monkeypatch.setattr(inst, "_save_apply_manifest", lambda manifest: None)
    monkeypatch.setattr(inst, "save_manifest", lambda manifest: None)
    monkeypatch.setattr(inst, "load_manifest", lambda profile: previous)
    monkeypatch.setattr(inst, "_stop_deployment", lambda manifest: None)
    monkeypatch.setattr(inst, "_start_deployment", lambda manifest, **kwargs: None)
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    monkeypatch.setattr(inst, "remove_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "delete_manifest", lambda profile: None)

    if lifecycle == "apply":
        monkeypatch.setattr(inst, "_save_recovery_snapshot", lambda *args: None)
        monkeypatch.setattr(inst, "_delete_recovery_snapshot", lambda profile: None)
        new = DeploymentManifest(
            profile="default",
            preset="persistent-service",
            runtime_kind="python",
            supervisor_kind="none",
            scope="provider",
            provider_mode="manual",
            targets=["opencode"],
            port=8787,
            host="127.0.0.1",
            backend="anthropic",
        )
        inst._apply_manifest(new)
    elif lifecycle == "restart":
        monkeypatch.setattr(inst, "probe_ready", lambda url: False)
        result = CliRunner().invoke(main, ["install", "restart"])
        assert result.exit_code == 0, result.output
    else:
        monkeypatch.setattr(inst, "runtime_status", lambda manifest: "running")
        monkeypatch.setattr(inst, "probe_ready", lambda url: False)
        monkeypatch.setattr(inst, "wait_ready", lambda *args, **kwargs: False)
        monkeypatch.setattr(inst, "stop_runtime", lambda manifest: None)
        monkeypatch.setattr(
            inst, "acquire_runtime_start_lock", lambda profile: contextlib.nullcontext(True)
        )
        result = CliRunner().invoke(main, ["install", "agent", "ensure"])
        assert result.exit_code == 0, result.output

    actual = json.loads(config_file.read_text())
    assert actual["theme"] == "edited after install"
    assert actual["provider"]["other"] == {"name": "User provider"}
    assert actual["provider"]["headroom"]["options"]["baseURL"] == ("http://127.0.0.1:8787/v1")
    assert actual["mcp"]["remote"] == {"url": "https://example.test"}


def test_recovery_snapshot_captures_a_credential_rotated_in_the_tool_config(
    monkeypatch, tmp_path: Path
) -> None:
    """A key rotated by hand must reach the recovery snapshot, not the stale one.

    The snapshot was written from the loaded manifest before deactivation ran
    ``_capture_options``, so a credential rotated in the live OpenCode config
    since the last apply was missing from it and the recovery restored the old
    key.
    """
    import json as _json

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_path = tmp_path / "opencode.json"
    config_path.write_text(
        _json.dumps(
            {
                "provider": {
                    "headroom": {
                        "options": {"apiKey": "sk-rotated-in-config"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="provider",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="openai-compatible",
        proxy_args=["--openai-api-url", "https://upstream.example/v1"],
        provider_options={
            "opencode": {
                "apiKey": "sk-stale",
                "_upstream": "https://upstream.example/v1",
                "_upstream_v": 2,
            }
        },
        mutations=[ManagedMutation(target="opencode", kind="json-block", path=str(config_path))],
    )
    new = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    monkeypatch.setattr(inst, "load_manifest", lambda profile: previous)
    monkeypatch.setattr(inst, "_remove_deployment", lambda manifest, **kwargs: None)
    monkeypatch.setattr(inst, "_save_apply_manifest", lambda manifest: None)
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    # A failed start keeps the snapshot on disk, which is what recovery reads.
    monkeypatch.setattr(
        inst,
        "_start_deployment",
        lambda manifest: (_ for _ in ()).throw(click.ClickException("startup failed")),
    )

    with pytest.raises(click.ClickException):
        inst._apply_manifest(new)

    recovery = tmp_path / ".headroom" / "deploy" / "default.recovery.json"
    snapshot = _json.loads(recovery.read_text(encoding="utf-8"))
    # The store is a sidecar: an older CLI reads the manifest itself and would
    # raise TypeError on a field its DeploymentManifest does not model.
    assert "provider_options" not in snapshot
    sidecar = _json.loads(
        recovery.with_name(recovery.name + ".provider-options.json").read_text(encoding="utf-8")
    )
    assert sidecar["opencode"]["apiKey"] == "sk-rotated-in-config"


def test_install_recover_restores_the_credential_with_the_manifest(
    monkeypatch, tmp_path: Path
) -> None:
    """The manual recovery path must restore the whole snapshot, key included.

    The apply failure message points operators at the recovery snapshot, whose
    credential lives in a sidecar beside it. Copying only the manifest restored
    the deployment with no ``provider_options`` and left OpenCode
    unauthenticated, so the supported path is ``headroom install recover``.
    """
    from headroom.install.paths import recovery_manifest_path as recovery_path

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_file = tmp_path / "opencode.json"
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="provider",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="openai-compatible",
        proxy_args=["--openai-api-url", "https://upstream.example/v1"],
        provider_options={
            "opencode": {
                "apiKey": "sk-snapshot",
                "_upstream": "https://upstream.example/v1",
                "_upstream_v": 2,
            }
        },
        mutations=[ManagedMutation(target="opencode", kind="json-block", path=str(config_file))],
    )
    save_recovery_manifest(previous)

    # The failed apply left a stopped manifest behind with no credential.
    broken = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    save_manifest_strict(broken)
    # Recover recreates the supervisor; the service manager is not under test
    # here and an unrunnable systemctl would mask the credential assertions.
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    monkeypatch.setattr(inst, "_save_apply_manifest", lambda manifest: None)

    res = CliRunner().invoke(main, ["install", "recover", "--profile", "default"])

    assert res.exit_code == 0, res.output
    assert "including its provider credential" in res.output
    assert not recovery_path("default").exists()
    restored = load_state_manifest("default")
    assert restored is not None
    assert restored.scope == "provider"
    assert restored.provider_options == previous.provider_options
    # Recover re-activates the providers, so the restored record carries the
    # path this deployment resolves now rather than the snapshot's.
    assert [(mutation.target, mutation.kind) for mutation in restored.mutations] == [
        ("opencode", "json-block")
    ]


def test_install_recover_without_a_snapshot_is_a_clean_error(monkeypatch, tmp_path: Path) -> None:
    """Nothing to restore reports the missing snapshot instead of a traceback."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    res = CliRunner().invoke(main, ["install", "recover", "--profile", "default"])

    assert res.exit_code != 0
    assert "No recovery snapshot" in res.output


def test_install_recover_recreates_the_supervisor_before_deleting_the_snapshot(
    monkeypatch, tmp_path: Path
) -> None:
    """A restored profile must be startable, not just readable.

    A failed apply removes the supervisor and the profile directory before it
    bails, so restoring the manifest alone left `install start` looking for a
    service that no longer exists.
    """
    from headroom.install.paths import recovery_manifest_path as recovery_path
    from headroom.install.state import save_recovery_manifest

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        provider_options={"opencode": {"apiKey": "sk-snapshot", "_upstream_v": 2}},
        mutations=[ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path))],
    )
    save_recovery_manifest(previous)
    installed: list[str] = []
    activated: list[str] = []

    def fake_install_supervisor(manifest, **kwargs):
        installed.append(manifest.profile)
        return [ArtifactRecord(kind="service", path=str(tmp_path / "headroom.service"))]

    def fake_apply_mutations(manifest):
        activated.append(manifest.profile)
        return [
            ManagedMutation(target="opencode", kind="json-block", path=str(tmp_path)),
            ManagedMutation(target="env", kind="shell-block", path=str(tmp_path / "profile")),
        ]

    monkeypatch.setattr(inst, "install_supervisor", fake_install_supervisor)
    monkeypatch.setattr(inst, "apply_mutations", fake_apply_mutations)
    monkeypatch.setattr(inst, "save_manifest", lambda manifest: None)
    monkeypatch.setattr(inst, "_save_apply_manifest", lambda manifest: None)

    res = CliRunner().invoke(main, ["install", "recover", "--profile", "default"])

    assert res.exit_code == 0, res.output
    assert installed == ["default"]
    assert activated == ["default"]
    assert not recovery_path("default").exists()
    assert "headroom install start --profile default" in res.output


def test_install_recover_keeps_the_snapshot_when_the_profile_will_not_start(
    monkeypatch, tmp_path: Path
) -> None:
    """Failing to recreate the supervisor must keep the snapshot, not spend it."""
    from headroom.install.paths import recovery_manifest_path as recovery_path
    from headroom.install.state import save_recovery_manifest

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    save_recovery_manifest(previous)

    def fake_install_supervisor(manifest, **kwargs):
        raise RuntimeError("service manager unavailable")

    monkeypatch.setattr(inst, "install_supervisor", fake_install_supervisor)
    monkeypatch.setattr(inst, "_save_apply_manifest", lambda manifest: None)

    res = CliRunner().invoke(main, ["install", "recover", "--profile", "default"])

    assert res.exit_code != 0
    assert "service manager unavailable" in res.output
    assert "snapshot was retained" in res.output
    assert recovery_path("default").exists()


def test_retry_after_a_failed_provider_activation_configures_every_provider(
    monkeypatch, tmp_path: Path
) -> None:
    """A rolled-back provider must not leave records that make a retry skip it.

    Activation applies the providers in order and rolls the earlier ones back
    when a later one fails. If that rollback published the mutation records it
    was removing, the retry would read them back, believe the providers were
    already configured, and leave them unconfigured.
    """
    import headroom.providers.install_registry as registry

    config_file = tmp_path / "opencode.json"
    monkeypatch.setenv("OPENCODE_CONFIG", str(config_file))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="provider",
        provider_mode="manual",
        targets=["opencode", "flaky"],
        port=8787,
        host="127.0.0.1",
        backend="openai-compatible",
        proxy_args=["--openai-api-url", "https://upstream.example/v1"],
        provider_options={},
    )
    save_manifest_strict(manifest)
    handler = registry._PROVIDER_SCOPE_HANDLERS["opencode"]

    def fail_flaky(current):
        raise RuntimeError("flaky provider failed")

    with monkeypatch.context() as patched:
        patched.setitem(
            registry._PROVIDER_SCOPE_HANDLERS,
            "flaky",
            (fail_flaky, lambda mutation, current: None),
        )
        with pytest.raises(RuntimeError, match="flaky provider failed"):
            inst._activate_deployment_mutations(manifest)

    # Nothing transient was published: the stored profile still has no records.
    assert manifest.mutations == []
    stored = load_state_manifest("default")
    assert stored is not None
    assert stored.mutations == []
    assert "headroom" not in json.loads(config_file.read_text()).get("provider", {})

    with monkeypatch.context() as patched:
        patched.setitem(
            registry._PROVIDER_SCOPE_HANDLERS,
            "flaky",
            (
                lambda current: ManagedMutation(target="flaky", kind="config", path=str(tmp_path)),
                lambda mutation, current: None,
            ),
        )
        inst._activate_deployment_mutations(manifest)

    assert {mutation.target for mutation in manifest.mutations} == {"opencode", "flaky"}
    assert json.loads(config_file.read_text())["provider"]["headroom"]
    retried = load_state_manifest("default")
    assert retried is not None
    assert {mutation.target for mutation in retried.mutations} == {"opencode", "flaky"}
    del handler


def test_install_recover_reactivates_the_custom_config_without_its_env(
    monkeypatch, tmp_path: Path
) -> None:
    """Recovery must put the provider back in the file the deployment owns.

    A failed update strips the provider from the file the profile recorded and
    keeps a snapshot of it. Recover typically runs from a different shell, so
    ``OPENCODE_CONFIG`` is gone: resolving the target again would recreate the
    provider in the default config, delete the snapshot, and leave the file
    OpenCode actually reads without Headroom's models.
    """
    from headroom.install.paths import recovery_manifest_path as recovery_path
    from headroom.install.state import save_recovery_manifest
    from headroom.providers.opencode.install import apply_provider_scope, revert_provider_scope

    custom_file = tmp_path / "custom" / "opencode.json"
    custom_file.parent.mkdir(parents=True)
    custom_file.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:DEEPSEEK_API_KEY}"}}}}),
        encoding="utf-8",
    )
    default_file = tmp_path / ".config" / "opencode" / "opencode.json"
    monkeypatch.setenv("OPENCODE_CONFIG", str(custom_file))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    previous = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="provider",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="openai-compatible",
        proxy_args=["--openai-api-url", "https://upstream.example/v1"],
        provider_options={},
    )
    mutation = apply_provider_scope(previous)
    assert mutation is not None and mutation.path == str(custom_file)
    previous.mutations = [mutation]
    previous.artifacts = [
        ArtifactRecord(
            kind="opencode-config-backup",
            path=str(custom_file),
            metadata={"backup_path": str(custom_file) + ".headroom-backup"},
        )
    ]
    save_recovery_manifest(previous)
    # The failed update deactivated the provider and removed the supervisor.
    revert_provider_scope(mutation, previous, restore_backup=False)
    broken = DeploymentManifest(
        profile="default",
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
    )
    save_manifest_strict(broken)
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    monkeypatch.delenv("OPENCODE_CONFIG")

    res = CliRunner().invoke(main, ["install", "recover", "--profile", "default"])

    assert res.exit_code == 0, res.output
    options = json.loads(custom_file.read_text())["provider"]["headroom"]["options"]
    assert options["apiKey"] == "{env:DEEPSEEK_API_KEY}"
    assert not default_file.exists()
    assert not recovery_path("default").exists()
    restored = load_state_manifest("default")
    assert restored is not None
    assert [(record.target, record.path) for record in restored.mutations] == [
        ("opencode", str(custom_file))
    ]


def _opencode_deployment(
    profile: str = "default",
    *,
    mutations: tuple[ManagedMutation, ...] = (),
    artifacts: tuple[ArtifactRecord, ...] = (),
) -> DeploymentManifest:
    return DeploymentManifest(
        profile=profile,
        preset="persistent-service",
        runtime_kind="python",
        supervisor_kind="service",
        scope="provider",
        provider_mode="manual",
        targets=["opencode"],
        port=8787,
        host="127.0.0.1",
        backend="openai-compatible",
        proxy_args=["--openai-api-url", "https://upstream.example/v1"],
        provider_options={},
        mutations=list(mutations),
        artifacts=list(artifacts),
    )


def test_install_remove_migrates_a_legacy_relative_record_before_teardown(
    monkeypatch, tmp_path: Path
) -> None:
    """Removing with an absolute override must repair the stored record first.

    A record written from a relative ``OPENCODE_CONFIG`` cannot be followed
    from another directory, so teardown refused it -- after the proxy was
    already told to stop. The override names the file, so both records move
    onto it before anything is reverted.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    work = tmp_path / "work"
    (work / "config").mkdir(parents=True)
    monkeypatch.chdir(work)
    config_file = work / "config" / "opencode.json"
    backup_file = config_file.with_name("opencode.json.headroom-backup")
    config_file.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:DEEPSEEK_API_KEY}"}}}}),
        encoding="utf-8",
    )
    backup_file.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    save_manifest_strict(
        _opencode_deployment(
            mutations=(
                ManagedMutation(target="opencode", kind="json-block", path="config/opencode.json"),
            ),
            artifacts=(
                ArtifactRecord(
                    kind="opencode-config-backup",
                    path="config/opencode.json",
                    metadata={"backup_path": "config/opencode.json.headroom-backup"},
                ),
            ),
        )
    )
    monkeypatch.setenv("OPENCODE_CONFIG", str(config_file))
    monkeypatch.setattr(inst, "_stop_deployment", lambda manifest, **kwargs: None)
    monkeypatch.setattr(inst, "remove_supervisor", lambda manifest: None)

    res = CliRunner().invoke(main, ["install", "remove", "--profile", "default"])

    assert res.exit_code == 0, res.output
    assert "Migrated the OpenCode config record" in res.output
    assert not config_file.exists() or "headroom" not in json.loads(config_file.read_text()).get(
        "provider", {}
    )
    assert not backup_file.exists()
    assert load_state_manifest("default") is None


def test_install_remove_migrates_a_stopped_legacy_profile_with_no_mutations(
    monkeypatch, tmp_path: Path
) -> None:
    """A profile stopped before upgrading keeps only its relative backup record.

    Stop already reverted the mutation, so removal skipped the step that
    migrates records and handed the relative backup path straight to
    restoration, which refuses it: the absolute override could not repair it.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    config_file = tmp_path / "work" / "config" / "opencode.json"
    config_file.parent.mkdir(parents=True)
    backup_file = config_file.with_name("opencode.json.headroom-backup")
    config_file.write_text(json.dumps({"theme": "light"}), encoding="utf-8")
    backup_file.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    save_manifest_strict(
        _opencode_deployment(
            mutations=(),
            artifacts=(
                ArtifactRecord(
                    kind="opencode-config-backup",
                    path="config/opencode.json",
                    metadata={"backup_path": "config/opencode.json.headroom-backup"},
                ),
            ),
        )
    )
    monkeypatch.setenv("OPENCODE_CONFIG", str(config_file))
    stopped: list[str] = []
    monkeypatch.setattr(inst, "_stop_deployment", lambda manifest, **kwargs: stopped.append("x"))
    monkeypatch.setattr(inst, "remove_supervisor", lambda manifest: None)

    res = CliRunner().invoke(main, ["install", "remove", "--profile", "default"])

    assert res.exit_code == 0, res.output
    assert "Migrated the OpenCode config record" in res.output
    assert json.loads(config_file.read_text()) == {"theme": "dark"}
    assert not backup_file.exists()
    assert stopped == ["x"]
    assert load_state_manifest("default") is None


def test_install_remove_restores_a_legacy_snapshot_that_sits_beside_the_link(
    monkeypatch, tmp_path: Path
) -> None:
    """A legacy snapshot may sit beside the link, not beside the file it wrote.

    Migration named the resolved destination and looked for the backup there,
    so removal found nothing, reported success, and left the pre-install config
    unrestored -- including the Headroom provider it had just stripped.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    target = tmp_path / "dotfiles" / "work.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:DEEPSEEK_API_KEY}"}}}}),
        encoding="utf-8",
    )
    link = tmp_path / ".config" / "opencode" / "opencode.json"
    link.parent.mkdir(parents=True)
    link_side = link.with_name(link.name + ".headroom-backup")
    link_side.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    real_resolve = Path.resolve

    def resolve(self: Path, strict: bool = False) -> Path:
        if str(self) == str(link):
            return target
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    save_manifest_strict(
        _opencode_deployment(
            mutations=(
                ManagedMutation(target="opencode", kind="json-block", path="config/opencode.json"),
            ),
            artifacts=(
                ArtifactRecord(
                    kind="opencode-config-backup",
                    path="config/opencode.json",
                    metadata={"backup_path": "config/opencode.json.headroom-backup"},
                ),
            ),
        )
    )
    monkeypatch.setenv("OPENCODE_CONFIG", str(link))
    monkeypatch.setattr(inst, "remove_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "stop_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "stop_runtime", lambda manifest: None)
    monkeypatch.setattr(inst, "wait_stopped", lambda manifest: True)

    res = CliRunner().invoke(main, ["install", "remove", "--profile", "default"])

    assert res.exit_code == 0, res.output
    assert "Migrated the OpenCode config record" in res.output
    assert json.loads(target.read_text()) == {"theme": "dark"}
    assert not link_side.exists()
    assert not target.with_name(target.name + ".headroom-backup").exists()
    assert load_state_manifest("default") is None


def test_install_remove_restores_a_legacy_snapshot_beside_a_real_symlink(
    monkeypatch, tmp_path: Path
) -> None:
    """A real link, a legacy relative record, and the snapshot beside the link.

    The pre-install snapshot is only beside the symlink. Removal has to find
    it there, restore it over the file the apply wrote, and consume it -- not
    report success having stripped the provider and restored nothing.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    work = tmp_path / "dotfiles" / "work.json"
    work.parent.mkdir(parents=True)
    target = work.resolve()
    target.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:DEEPSEEK_API_KEY}"}}}}),
        encoding="utf-8",
    )
    link = tmp_path / ".config" / "opencode" / "opencode.json"
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(work)
    except OSError as exc:  # pragma: no cover - platform privilege
        pytest.skip(f"symlinks unavailable: {exc}")
    link_side = link.with_name(link.name + ".headroom-backup")
    link_side.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    save_manifest_strict(
        _opencode_deployment(
            mutations=(
                ManagedMutation(target="opencode", kind="json-block", path="config/opencode.json"),
            ),
            artifacts=(
                ArtifactRecord(
                    kind="opencode-config-backup",
                    path="config/opencode.json",
                    metadata={"backup_path": "config/opencode.json.headroom-backup"},
                ),
            ),
        )
    )
    monkeypatch.setenv("OPENCODE_CONFIG", str(link))
    monkeypatch.setattr(inst, "remove_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "stop_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "stop_runtime", lambda manifest: None)
    monkeypatch.setattr(inst, "wait_stopped", lambda manifest: True)

    res = CliRunner().invoke(main, ["install", "remove", "--profile", "default"])

    assert res.exit_code == 0, res.output
    assert "Migrated the OpenCode config record" in res.output
    assert json.loads(target.read_text()) == {"theme": "dark"}
    assert not link_side.exists()
    assert not target.with_name(target.name + ".headroom-backup").exists()
    assert load_state_manifest("default") is None


def test_install_reapply_migrates_a_legacy_relative_record_with_an_absolute_override(
    monkeypatch, tmp_path: Path
) -> None:
    """Reapply has to repair the stored record before it captures or snapshots.

    The capture and the snapshot both read the stored path; a legacy relative
    one fails there, and the recovery snapshot it guards is never written.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    work = tmp_path / "work"
    (work / "config").mkdir(parents=True)
    monkeypatch.chdir(work)
    config_file = work / "config" / "opencode.json"
    config_file.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:DEEPSEEK_API_KEY}"}}}}),
        encoding="utf-8",
    )
    save_manifest_strict(
        _opencode_deployment(
            mutations=(
                ManagedMutation(target="opencode", kind="json-block", path="config/opencode.json"),
            ),
            artifacts=(
                ArtifactRecord(
                    kind="opencode-config-backup",
                    path="config/opencode.json",
                    metadata={"backup_path": "config/opencode.json.headroom-backup"},
                ),
            ),
        )
    )
    monkeypatch.setenv("OPENCODE_CONFIG", str(config_file))
    monkeypatch.setattr(inst, "install_supervisor", lambda manifest, **kwargs: [])
    monkeypatch.setattr(inst, "remove_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "stop_supervisor", lambda manifest: None)
    monkeypatch.setattr(inst, "stop_runtime", lambda manifest: None)
    monkeypatch.setattr(inst, "wait_stopped", lambda manifest: True)
    monkeypatch.setattr(inst, "_start_deployment", lambda manifest, **kwargs: None)
    monkeypatch.setattr(inst, "probe_ready", lambda url: False)
    monkeypatch.setattr(inst, "runtime_status", lambda manifest: "stopped")
    monkeypatch.setattr(inst, "wait_ready", lambda manifest, timeout_seconds=45, **kwargs: True)

    inst._apply_manifest(_opencode_deployment())

    stored = load_state_manifest("default")
    assert stored is not None
    assert [record.path for record in stored.mutations] == [str(config_file)]
    assert not [
        artifact
        for artifact in stored.artifacts
        if artifact.kind == "opencode-config-backup" and not Path(artifact.path).is_absolute()
    ]
    assert (
        json.loads(config_file.read_text())["provider"]["headroom"]["options"]["apiKey"]
        == "{env:DEEPSEEK_API_KEY}"
    )


def test_cleanup_keeps_the_active_config_when_a_backup_names_its_alias(
    monkeypatch, tmp_path: Path
) -> None:
    """Cleanup decides by config identity, not by path string.

    A deployment applied through a symlinked config records the link in its
    backup while the active mutation may name the target. Comparing the strings
    read the link as retired and restored the pre-install config over the
    provider the successful apply had just written.
    """
    import os

    live = tmp_path / "dotfiles" / "opencode.json"
    live.parent.mkdir(parents=True)
    live.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:LIVE_KEY}"}}}}),
        encoding="utf-8",
    )
    alias = tmp_path / ".config" / "opencode" / "opencode.json"
    alias.parent.mkdir(parents=True)
    alias.write_text(live.read_text(encoding="utf-8"), encoding="utf-8")
    backup_file = alias.with_name(alias.name + ".headroom-backup")
    backup_file.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    real_realpath = os.path.realpath
    monkeypatch.setattr(
        inst.os.path,
        "realpath",
        lambda path: (
            str(live)
            if real_realpath(path) in {real_realpath(alias), str(live)}
            else real_realpath(path)
        ),
    )
    manifest = _opencode_deployment(
        artifacts=(
            ArtifactRecord(
                kind="opencode-config-backup",
                path=str(alias),
                metadata={"backup_path": str(backup_file)},
            ),
        )
    )

    inst._restore_owned_opencode_backup(manifest, preserve_paths={str(live)})

    # The alias and the target are one file: the provider survives, the backup
    # is not consumed, and ownership is retained.
    assert json.loads(alias.read_text())["provider"]["headroom"]["options"]["apiKey"] == (
        "{env:LIVE_KEY}"
    )
    assert backup_file.exists()
    assert [artifact.path for artifact in manifest.artifacts] == [str(alias)]


def test_cleanup_restores_a_retired_config_whose_spelling_merely_differs(
    monkeypatch, tmp_path: Path
) -> None:
    """Identity must not be so eager it keeps a genuinely retired file.

    A path that merely normalizes to the same string -- not the same file --
    is still retired, or a real removal stops restoring what it replaced.
    """
    live = tmp_path / "dotfiles" / "opencode.json"
    live.parent.mkdir(parents=True)
    live.write_text(
        json.dumps({"provider": {"headroom": {"options": {"apiKey": "{env:LIVE_KEY}"}}}}),
        encoding="utf-8",
    )
    retired = tmp_path / "elsewhere" / "opencode.json"
    retired.parent.mkdir(parents=True)
    retired.write_text(
        json.dumps({"theme": "dark", "provider": {"headroom": {"options": {}}}}),
        encoding="utf-8",
    )
    backup_file = retired.with_name(retired.name + ".headroom-backup")
    backup_file.write_text(json.dumps({"theme": "dark"}), encoding="utf-8")
    manifest = _opencode_deployment(
        artifacts=(
            ArtifactRecord(
                kind="opencode-config-backup",
                path=str(retired),
                metadata={"backup_path": str(backup_file)},
            ),
        )
    )

    inst._restore_owned_opencode_backup(manifest, preserve_paths={str(live)})

    assert json.loads(retired.read_text()) == {"theme": "dark"}
    assert not backup_file.exists()
    assert manifest.artifacts == []
