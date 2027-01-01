"""Tests for the `headroom update` command + install-method detection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from headroom.cli import update as up
from headroom.cli.main import main


@pytest.fixture(autouse=True)
def _clean_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path))
    monkeypatch.delenv("PIPX_HOME", raising=False)
    monkeypatch.delenv("UV_TOOL_DIR", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    # Default: not a checkout / editable / docker / managed install.
    monkeypatch.setattr(up, "_is_source_checkout", lambda: False)
    monkeypatch.setattr(up, "_is_editable_install", lambda: False)
    monkeypatch.setattr(up, "_in_docker", lambda: False)
    monkeypatch.setattr(up, "_is_externally_managed", lambda: False)


# --------------------------------------------------------------------------- #
# detect_install_method
# --------------------------------------------------------------------------- #
def test_detect_checkout(monkeypatch):
    monkeypatch.setattr(up, "_is_source_checkout", lambda: True)
    m = up.detect_install_method()
    assert m.kind == "checkout" and m.can_self_update is False and "git pull" in m.guidance


def test_detect_editable(monkeypatch):
    monkeypatch.setattr(up, "_is_editable_install", lambda: True)
    m = up.detect_install_method()
    assert m.kind == "editable" and m.can_self_update is False


def test_detect_docker(monkeypatch):
    # A bare /.dockerenv container whose system interpreter owns the install
    # (no venv / pipx / uv / user-site) still refuses. When an install method
    # owns it, ownership wins over the container environment (#2816) -- see
    # test_update_helpers.test_venv_inside_bare_dockerenv_still_self_updates.
    monkeypatch.delenv("HEADROOM_IN_DOCKER", raising=False)
    monkeypatch.setattr(up, "_in_docker", lambda: True)
    monkeypatch.setattr(up, "_in_virtualenv", lambda: False)
    monkeypatch.setattr(up, "_is_user_site_install", lambda loc: False)
    monkeypatch.setattr(up.sys, "prefix", "/usr")
    monkeypatch.setattr(up.sys, "executable", "/usr/bin/python3")
    m = up.detect_install_method()
    assert m.kind == "docker" and m.can_self_update is False


def test_detect_pipx_by_path(monkeypatch):
    monkeypatch.setattr(up.sys, "prefix", "/home/u/.local/pipx/venvs/headroom-ai")
    m = up.detect_install_method()
    assert m.kind == "pipx" and m.argv == ["pipx", "upgrade", "headroom-ai"]


def test_detect_pipx_windows_path(monkeypatch):
    monkeypatch.setattr(up.sys, "prefix", r"C:\\Users\\u\\pipx\\venvs\\headroom-ai")
    m = up.detect_install_method()
    assert m.kind == "pipx"


def test_detect_uv_tool(monkeypatch):
    monkeypatch.setattr(up.sys, "prefix", "/home/u/.local/share/uv/tools/headroom-ai")
    m = up.detect_install_method()
    assert m.kind == "uv-tool" and m.argv == ["uv", "tool", "upgrade", "headroom-ai"]


def test_detect_venv_uses_current_interpreter(monkeypatch):
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    m = up.detect_install_method()
    assert m.kind == "pip"
    assert m.argv[:5] == [sys.executable, "-P", "-m", "pip", "install"]
    assert "-U" in m.argv and "headroom-ai" in m.argv


def test_detect_venv_with_extras(monkeypatch):
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    m = up.detect_install_method(extras="all")
    assert "headroom-ai[all]" in m.argv


def test_detect_user_site(monkeypatch):
    monkeypatch.setattr(up, "_in_virtualenv", lambda: False)
    monkeypatch.setattr(up, "_package_location", lambda: "/home/u/.local/site")
    monkeypatch.setattr(up, "_is_user_site_install", lambda loc: True)
    m = up.detect_install_method()
    assert m.kind == "pip-user" and "--user" in m.argv


def test_detect_nix_store_refuses_instead_of_pip(monkeypatch):
    # A Nix build runs from a virtualenv, so without its own branch it would be
    # classified as "pip" and try to write to the read-only store.
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    monkeypatch.setattr(
        up,
        "_package_location",
        lambda: "/nix/store/abc123-headroom-ai-env/lib/python3.13/site-packages",
    )
    m = up.detect_install_method()
    assert m.kind == "nix" and m.can_self_update is False and m.argv is None
    assert "nix profile upgrade" in m.guidance


@pytest.mark.parametrize(
    ("location", "kind"),
    [
        ("/home/u/project/.venv/lib/python3.13/site-packages", "pip"),
        ("/home/u/.local/share/uv/tools/headroom-ai/lib/python3.13/site-packages", "uv-tool"),
        ("/home/u/nix/store/venv/lib/python3.13/site-packages", "pip"),
        (None, "pip"),
    ],
)
def test_nix_interpreter_with_writable_venv_still_self_updates(monkeypatch, location, kind):
    # On NixOS every venv resolves its interpreter to the store; only the
    # package location says whether the install itself is read-only.
    monkeypatch.setattr(up.sys, "executable", "/nix/store/abc123-python3-3.13.18/bin/python3.13")
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    monkeypatch.setattr(up, "_package_location", lambda: location)
    m = up.detect_install_method()
    assert m.kind == kind and m.can_self_update is True


def test_detect_externally_managed_refuses(monkeypatch):
    monkeypatch.setattr(up, "_in_virtualenv", lambda: False)
    monkeypatch.setattr(up, "_is_user_site_install", lambda loc: False)
    monkeypatch.setattr(up, "_is_externally_managed", lambda: True)
    m = up.detect_install_method()
    assert m.kind == "system" and m.can_self_update is False
    assert "PEP 668" in m.guidance


# --------------------------------------------------------------------------- #
# `headroom update` command
# --------------------------------------------------------------------------- #
def test_update_already_current(monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.26.0")
    res = CliRunner().invoke(main, ["update"])
    assert res.exit_code == 0
    assert "up to date" in res.output


@pytest.mark.parametrize("latest", ["0.27.0", "0.26.0", None], ids=["newer", "equal", "offline"])
def test_update_from_nix_store_skips_pypi_and_prints_guidance(monkeypatch, latest):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    lookup = Mock(return_value=latest)
    monkeypatch.setattr(up, "fetch_latest_version", lookup)
    monkeypatch.setattr(up, "_package_location", lambda: "/nix/store/abc123-headroom-ai-env/lib")

    def _no_run(*a, **k):
        raise AssertionError("no upgrade command may run against the Nix store")

    monkeypatch.setattr(up, "safe_update", _no_run)
    res = CliRunner().invoke(main, ["update", "--yes"])
    assert res.exit_code == 0
    lookup.assert_not_called()
    assert "Checking PyPI" not in res.output
    assert "read-only" in res.output
    assert "nix profile upgrade" in res.output
    assert "nix flake update" in res.output


@pytest.mark.parametrize(
    ("args", "expected_calls"),
    [(["--yes"], ["pull", "stop", "start"]), (["--check"], [])],
    ids=["refresh", "check"],
)
def test_update_from_nix_store_refreshes_managed_docker_deployment(
    monkeypatch, args, expected_calls
):
    calls: list[str] = []
    lookup = Mock()
    safe_update = Mock()
    monkeypatch.setattr(up, "fetch_latest_version", lookup)
    monkeypatch.setattr(up, "installed_version", Mock(side_effect=AssertionError("PyPI check")))
    monkeypatch.setattr(up, "safe_update", safe_update)
    monkeypatch.setattr(up, "_package_location", lambda: "/nix/store/abc123-headroom-ai-env/lib")
    _stub_docker_deployment(monkeypatch, calls)

    res = CliRunner().invoke(main, ["update", *args])

    assert res.exit_code == 0, res.output
    assert calls == expected_calls
    lookup.assert_not_called()
    safe_update.assert_not_called()
    assert "Checking PyPI" not in res.output
    assert "pip install" not in res.output
    if args == ["--check"]:
        assert "Would pull ghcr.io/headroomlabs-ai/headroom:latest" in res.output
    else:
        assert "Recreating deployment 'default'" in res.output


def test_update_check_reports_command_without_running(monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)

    def _no_run(*a, **k):
        raise AssertionError("subprocess.run must not be called with --check")

    monkeypatch.setattr(up.subprocess, "run", _no_run)
    res = CliRunner().invoke(main, ["update", "--check"])
    assert res.exit_code == 0
    assert "Update available: 0.26.0 → 0.27.0" in res.output
    assert "pip" in res.output and "install" in res.output


def test_update_runs_upgrade_with_yes(monkeypatch):
    calls = {}

    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    monkeypatch.setattr(up.sys, "platform", "linux")
    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)  # Skip integrity checks

    class _Result:
        returncode = 0
        stdout = "0.27.0\n"  # what the post-upgrade version probe reads

    def _run(argv, *a, **k):
        calls.setdefault("argv", argv)
        return _Result()

    monkeypatch.setattr(up.subprocess, "run", _run)
    res = CliRunner().invoke(main, ["update", "--yes"])
    assert res.exit_code == 0
    assert calls["argv"][:5] == [sys.executable, "-P", "-m", "pip", "install"]
    assert "upgraded to 0.27.0" in res.output


def test_update_windows_pip_handoff_uses_popen(monkeypatch):
    calls = {}

    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up.sys, "platform", "win32")

    def _detect(extras=None):
        calls["extras"] = extras
        return up.InstallMethod(
            kind="pip",
            can_self_update=True,
            argv=[
                r"C:\Python313\python.exe",
                "-P",
                "-m",
                "pip",
                "install",
                "-U",
                "headroom-ai[foo&calc]",
            ],
        )

    monkeypatch.setattr(up, "detect_install_method", _detect)

    def _run(*a, **k):
        raise AssertionError("Windows pip handoff must not call subprocess.run")

    def _popen(argv, *a, **k):
        calls["argv"] = argv
        return object()

    monkeypatch.setattr(up.subprocess, "run", _run)
    monkeypatch.setattr(up.subprocess, "Popen", _popen)
    res = CliRunner().invoke(main, ["update", "--yes", "--extras", "foo&calc"])
    assert res.exit_code == 0
    assert calls["extras"] == "foo&calc"
    assert calls["argv"][:3] == [sys.executable, "-P", "-c"]
    assert "subprocess.run" in calls["argv"][3]
    assert calls["argv"][4:] == [
        "-P",
        "-m",
        "pip",
        "install",
        "-U",
        "headroom-ai[foo&calc]",
    ]
    assert "headroom.exe" in res.output


def test_update_windows_non_pip_path_stays_synchronous(monkeypatch):
    calls = {}

    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up.sys, "platform", "win32")
    monkeypatch.setattr(
        up,
        "detect_install_method",
        lambda extras=None: up.InstallMethod(
            kind="pipx",
            can_self_update=True,
            argv=["pipx", "upgrade", "headroom-ai"],
        ),
    )

    def _popen(*a, **k):
        raise AssertionError("pipx must stay on the synchronous path")

    from pathlib import Path

    monkeypatch.setattr(
        up,
        "which_outside_cwd",
        lambda name: Path("/usr/local/bin/pipx") if name == "pipx" else None,
    )
    monkeypatch.setattr(up, "safe_update", lambda argv: calls.setdefault("safe_update", argv) and 0)
    monkeypatch.setattr(up, "_installed_version_after_upgrade", lambda: "0.27.0")
    monkeypatch.setattr(up.subprocess, "Popen", _popen)
    res = CliRunner().invoke(main, ["update", "--yes"])
    assert res.exit_code == 0
    assert calls["safe_update"] == ["/usr/local/bin/pipx", "upgrade", "headroom-ai"]


def _fake_docker_manifest():
    from types import SimpleNamespace

    return SimpleNamespace(
        profile="default",
        container_name="headroom-default",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        preset="persistent-docker",
        runtime_kind="docker",
    )


def _stub_cli_upgrade(monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    monkeypatch.setattr(up.sys, "platform", "linux")
    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)

    class _Result:
        returncode = 0
        stdout = "0.27.0\n"

    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())


def _stub_docker_deployment(monkeypatch, calls, *, status="running"):
    import headroom.cli.install as install_cli

    manifest = _fake_docker_manifest()
    monkeypatch.setattr(up, "list_manifests", lambda: [manifest])
    monkeypatch.setattr(up, "which_outside_cwd", lambda name: Path("docker"))
    monkeypatch.setattr(up, "pull_persistent_docker_image", lambda m: calls.append("pull"))
    monkeypatch.setattr(up, "runtime_status", lambda m: status)
    monkeypatch.setattr(up, "capture_persistent_docker_env", lambda m: {})
    _forbid_settings_rewrites(monkeypatch, install_cli)
    monkeypatch.setattr(install_cli, "_stop_deployment", lambda m: calls.append("stop"))
    monkeypatch.setattr(install_cli, "_start_deployment", lambda m, **k: calls.append("start"))


def _forbid_settings_rewrites(monkeypatch, install_cli):
    """Updating containers must never rewrite shared client/shell settings."""

    def _fail(*args, **kwargs):
        raise AssertionError("update must not deactivate/activate shared settings")

    monkeypatch.setattr(install_cli, "_deactivate_deployment_mutations", _fail)
    monkeypatch.setattr(install_cli, "_activate_deployment_mutations", _fail)


def test_update_pulls_and_recreates_running_docker_deployment(monkeypatch):
    calls: list[str] = []
    _stub_cli_upgrade(monkeypatch)
    _stub_docker_deployment(monkeypatch, calls)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    assert calls == ["pull", "stop", "start"]
    assert "Recreating deployment 'default'" in res.output


def test_update_only_pulls_when_docker_deployment_stopped(monkeypatch):
    calls: list[str] = []
    _stub_cli_upgrade(monkeypatch)
    _stub_docker_deployment(monkeypatch, calls, status="stopped")

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    assert calls == ["pull"]
    assert "next start will use the pulled image" in res.output


def test_update_reports_docker_deployment_without_pulling(monkeypatch):
    calls: list[str] = []
    _stub_cli_upgrade(monkeypatch)
    _stub_docker_deployment(monkeypatch, calls)

    res = CliRunner().invoke(main, ["update", "--check"])

    assert res.exit_code == 0, res.output
    assert calls == []
    assert "Would pull ghcr.io/headroomlabs-ai/headroom:latest" in res.output


def test_update_skips_docker_refresh_inside_container(monkeypatch):
    calls: list[str] = []
    _stub_cli_upgrade(monkeypatch)
    _stub_docker_deployment(monkeypatch, calls)
    monkeypatch.setattr(up, "_in_docker", lambda: True)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    assert calls == []
    assert "headroom install restart --pull" in res.output


def test_update_skips_docker_refresh_without_docker_cli(monkeypatch):
    calls: list[str] = []
    _stub_cli_upgrade(monkeypatch)
    _stub_docker_deployment(monkeypatch, calls)
    monkeypatch.setattr(up, "which_outside_cwd", lambda name: None)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    assert calls == []
    assert "headroom install restart --pull" in res.output


def test_update_windows_handoff_defers_docker_refresh_to_child(monkeypatch):
    calls: list[str] = []
    popen: dict = {}
    monkeypatch.setenv("PYTHONPATH", os.curdir)

    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up.sys, "platform", "win32")
    monkeypatch.setattr(
        up,
        "detect_install_method",
        lambda extras=None: up.InstallMethod(
            kind="pip",
            can_self_update=True,
            argv=[sys.executable, "-m", "pip", "install", "-U", "headroom-ai"],
        ),
    )
    _stub_docker_deployment(monkeypatch, calls, status="stopped")

    def _popen(argv, *a, **k):
        popen["argv"] = argv
        popen["env"] = k.get("env")
        return object()

    monkeypatch.setattr(up.subprocess, "Popen", _popen)
    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    assert calls == []  # parent never pulls: headroom.exe must be free for pip
    # A stopped deployment must still be pulled by the child, or its next start
    # comes back on the old image.
    assert popen["env"]["HEADROOM_HANDOFF_DOCKER_REFRESH"] == "1"
    assert "PYTHONPATH" not in popen["env"]
    assert "_update_docker_deployments" in popen["argv"][3]
    assert "HEADROOM_HANDOFF_DOCKER_REFRESH" in popen["argv"][3]
    assert "pulled and recreated after the upgrade succeeds" in res.output


def test_update_preserves_existing_container_env_across_recreate(monkeypatch, tmp_path):
    from tests._docker_lifecycle import docker_manifest, install_fake_docker

    fake = install_fake_docker(monkeypatch, tmp_path)
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    manifest = docker_manifest()
    fake.containers["headroom-default"] = {
        "env": {
            "HEADROOM_PROXY_TOKEN": "secret-token",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "HEADROOM_WORKSPACE_DIR": "/tmp/headroom-home",
            "HEADROOM_BACKEND": "stale",
        },
        "running": True,
    }
    monkeypatch.setattr(up, "list_manifests", lambda: [manifest])
    monkeypatch.setattr(up, "installed_version", lambda: "0.27.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    env = fake.containers["headroom-default"]["env"]
    assert env["HEADROOM_PROXY_TOKEN"] == "secret-token"
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-secret"
    assert env["HEADROOM_BACKEND"] == "anthropic"
    assert env["HEADROOM_WORKSPACE_DIR"] == "/tmp/headroom-home/.headroom"
    run_calls = [call for call in fake.calls if call[:2] == ["docker", "run"]]
    assert run_calls
    assert "secret-token" not in " ".join(run_calls[-1])
    assert "sk-ant-secret" not in " ".join(run_calls[-1])


def test_update_partial_pull_failure_keeps_shared_routing(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from headroom.install import providers
    from tests._docker_lifecycle import docker_manifest, install_fake_docker

    fake = install_fake_docker(monkeypatch, tmp_path)
    shell = tmp_path / ".bashrc"
    monkeypatch.setattr(providers, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(providers, "unix_user_env_targets", lambda: [shell])
    monkeypatch.setattr(providers, "apply_provider_scope_mutations", lambda manifest: [])

    def _manifest(profile, port):
        return docker_manifest(
            profile=profile,
            port=port,
            base_env={
                "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
                "HEADROOM_BACKEND": "anthropic",
                "HEADROOM_PORT": str(port),
            },
        )

    work = _manifest("work", 8788)
    dev = _manifest("dev", 8787)
    # Install order leaves dev owning the shared shell endpoint.
    providers.apply_mutations(work)
    providers.apply_mutations(dev)
    text = shell.read_text(encoding="utf-8")
    assert "127.0.0.1:8787" in text
    assert "127.0.0.1:8788" not in text
    for manifest in (dev, work):
        fake.containers[manifest.container_name] = {
            "env": dict(manifest.base_env),
            "running": True,
        }

    def _pull(manifest):
        if manifest.profile == "dev":
            raise RuntimeError("pull access denied for dev")
        return fake.run(["docker", "pull", manifest.image])

    monkeypatch.setattr(up, "pull_persistent_docker_image", _pull)
    monkeypatch.setattr(up, "list_manifests", lambda: [dev, work])
    monkeypatch.setattr(up, "installed_version", lambda: "0.27.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code != 0
    assert "pull access denied for dev" in res.output
    assert any(call[:3] == ["docker", "pull", work.image] for call in fake.calls)
    run_calls = [call for call in fake.calls if call[:2] == ["docker", "run"]]
    assert any(call[call.index("--name") + 1] == "headroom-work" for call in run_calls)
    text = shell.read_text(encoding="utf-8")
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8787" in text
    assert "127.0.0.1:8788" not in text


def test_update_continues_after_one_docker_pull_fails(monkeypatch):
    from types import SimpleNamespace

    import headroom.cli.install as install_cli

    calls: list[str] = []
    _stub_cli_upgrade(monkeypatch)
    manifests = [
        SimpleNamespace(
            profile="dev",
            container_name="headroom-dev",
            image="local-only:dev",
            port=8787,
            preset="persistent-docker",
            runtime_kind="docker",
        ),
        SimpleNamespace(
            profile="work",
            container_name="headroom-work",
            image="ghcr.io/headroomlabs-ai/headroom:latest",
            port=8788,
            preset="persistent-docker",
            runtime_kind="docker",
        ),
    ]
    monkeypatch.setattr(up, "list_manifests", lambda: manifests)
    monkeypatch.setattr(up, "which_outside_cwd", lambda name: Path("docker"))

    def _pull(manifest):
        calls.append(f"pull:{manifest.profile}")
        if manifest.profile == "dev":
            raise RuntimeError("pull access denied for local-only:dev")

    monkeypatch.setattr(up, "pull_persistent_docker_image", _pull)
    # Both user-scoped profiles run on distinct ports; refresh must not switch
    # the shared client routing to whichever profile updated last.
    monkeypatch.setattr(up, "runtime_status", lambda m: "running")
    monkeypatch.setattr(up, "capture_persistent_docker_env", lambda m: {})
    _forbid_settings_rewrites(monkeypatch, install_cli)
    monkeypatch.setattr(
        install_cli, "_stop_deployment", lambda m: calls.append(f"stop:{m.profile}")
    )
    monkeypatch.setattr(
        install_cli, "_start_deployment", lambda m, **k: calls.append(f"start:{m.profile}")
    )

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert calls == [
        "pull:dev",
        "pull:work",
        "stop:work",
        "start:work",
    ]
    assert res.exit_code != 0
    assert "pull access denied for local-only:dev" in res.output


def test_ctrl_c_during_the_longer_start_wait_cancels_the_whole_update(monkeypatch, tmp_path):
    import headroom.cli.install as install_cli
    from tests._docker_lifecycle import docker_manifest, install_fake_docker

    fake = install_fake_docker(monkeypatch, tmp_path)
    dev = docker_manifest(profile="dev", port=8787)
    work = docker_manifest(profile="work", port=8788)
    for manifest in (dev, work):
        fake.containers[manifest.container_name] = {
            "env": dict(manifest.base_env),
            "running": True,
        }

    def _ctrl_c(manifest, timeout_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(install_cli, "wait_ready", lambda manifest, **kwargs: False)
    monkeypatch.setattr(install_cli, "runtime_alive", lambda manifest: True)
    monkeypatch.setattr(install_cli, "wait_ready_while_alive", _ctrl_c)
    monkeypatch.setattr(up, "list_manifests", lambda: [dev, work])
    monkeypatch.setattr(up, "installed_version", lambda: "0.27.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 1
    assert "Aborted!" in res.output
    assert "Recreating deployment 'dev'" in res.output
    assert "Recreating deployment 'work'" not in res.output
    assert "was not updated" not in res.output


def test_update_up_to_date_still_updates_docker_deployment(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(up, "installed_version", lambda: "0.27.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    _stub_docker_deployment(monkeypatch, calls)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0, res.output
    assert calls == ["pull", "stop", "start"]
    assert "up to date" in res.output


def test_update_refuses_in_checkout(monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up, "_is_source_checkout", lambda: True)

    def _no_run(*a, **k):
        raise AssertionError("must not upgrade a checkout")

    monkeypatch.setattr(up.subprocess, "run", _no_run)
    res = CliRunner().invoke(main, ["update", "--yes"])
    assert res.exit_code == 0
    assert "git pull" in res.output


def test_update_network_failure(monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: None)
    res = CliRunner().invoke(main, ["update"])
    assert res.exit_code != 0
    assert "Could not reach PyPI" in res.output


def test_update_upgrade_failure_surfaces_command(monkeypatch):
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    monkeypatch.setattr(up.sys, "platform", "linux")
    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)  # Skip file operations in test

    class _Result:
        returncode = 1

    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())
    res = CliRunner().invoke(main, ["update", "--yes"])
    assert res.exit_code != 0
    assert "Upgrade failed" in res.output


class _UpgradeThenProbe:
    """Fake ``subprocess.run``: the upgrade succeeds, then the post-upgrade
    version probe (a fresh ``sys.executable -P -c`` process) reports
    ``installed`` -- or fails when ``installed`` is None."""

    def __init__(self, installed: str | None) -> None:
        self.installed = installed
        self.argvs: list[list[str]] = []

    def __call__(self, argv, *a, **k):
        self.argvs.append(list(argv))
        is_probe = argv[:3] == [sys.executable, "-P", "-c"]
        if is_probe and self.installed is None:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="boom")
        stdout = f"{self.installed}\n" if is_probe else ""
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")


def _pip_update_env(monkeypatch, run) -> None:
    monkeypatch.setattr(up, "installed_version", lambda: "0.26.0")
    monkeypatch.setattr(up, "fetch_latest_version", lambda **k: "0.27.0")
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)
    monkeypatch.setattr(up.sys, "platform", "linux")
    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)  # Skip integrity checks
    monkeypatch.setattr(up.subprocess, "run", run)


def test_update_fails_when_pip_leaves_older_version_installed(monkeypatch):
    """A pin or constraint can make pip exit 0 without upgrading (#4253)."""
    run = _UpgradeThenProbe("0.26.0")
    _pip_update_env(monkeypatch, run)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code != 0
    assert "upgraded to" not in res.output
    assert "0.26.0 is still installed" in res.output
    assert run.argvs[0][:5] == [sys.executable, "-P", "-m", "pip", "install"]


def test_update_reports_the_version_actually_installed(monkeypatch):
    """A release newer than the one checked can land during the upgrade."""
    run = _UpgradeThenProbe("0.28.0")
    _pip_update_env(monkeypatch, run)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0
    assert "Headroom upgraded to 0.28.0." in res.output


def test_update_does_not_claim_a_version_it_could_not_confirm(monkeypatch):
    run = _UpgradeThenProbe(None)
    _pip_update_env(monkeypatch, run)

    res = CliRunner().invoke(main, ["update", "--yes"])

    assert res.exit_code == 0
    assert "upgraded to" not in res.output
    assert "headroom --version" in res.output


@pytest.mark.parametrize("pythonpath", [None, "."], ids=["implicit-cwd", "PYTHONPATH=."])
def test_version_probe_ignores_metadata_in_the_working_directory(monkeypatch, tmp_path, pythonpath):
    """Unpacked metadata in the cwd must not pass for the installed release.

    Covers both Python's implicit working-directory entry and an explicit
    ``PYTHONPATH=.`` inherited from the caller's shell.
    """
    from importlib.metadata import version

    installed = version(up.PACKAGE_NAME)
    decoy = "999.0.0"
    dist_info = tmp_path / f"{up.PACKAGE_NAME.replace('-', '_')}-{decoy}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {up.PACKAGE_NAME}\nVersion: {decoy}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    if pythonpath is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", pythonpath)

    # Real subprocess: the probe runs a fresh interpreter in this directory.
    assert up._installed_version_after_upgrade() == installed


def test_version_probe_keeps_user_site_resolution(monkeypatch):
    """Only PYTHONPATH is dropped; user-site settings still reach the probe."""
    seen = {}

    class _Result:
        returncode = 0
        stdout = "0.27.0\n"

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs.get("env")
        return _Result()

    monkeypatch.setenv("PYTHONPATH", "/opt/evil")
    monkeypatch.setenv("PYTHONUSERBASE", "/home/u/.local")
    monkeypatch.setattr(up, "_subprocess_run", fake_run)

    assert up._installed_version_after_upgrade() == "0.27.0"
    assert not {"-s", "-E", "-I"} & set(seen["argv"])
    assert "PYTHONPATH" not in seen["env"]
    assert seen["env"]["PYTHONUSERBASE"] == "/home/u/.local"


# --------------------------------------------------------------------------- #
# safe_update (Windows-specific backup/restore protection)
# --------------------------------------------------------------------------- #
def test_safe_update_success(monkeypatch):
    """Test safe_update returns 0 when the command succeeds."""

    class _Result:
        returncode = 0

    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)
    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())

    result = up.safe_update([sys.executable, "-m", "pip", "install", "-U", "headroom-ai"])
    assert result == 0


def test_safe_update_handles_missing_pyd(monkeypatch):
    """Test safe_update when _core.pyd doesn't exist."""

    class _Result:
        returncode = 0

    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)
    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())

    result = up.safe_update([sys.executable, "-m", "pip", "install", "-U", "headroom-ai"])
    assert result == 0


def test_safe_update_passes_through_failure(monkeypatch):
    """Test safe_update returns error code when pip fails."""

    class _Result:
        returncode = 1

    monkeypatch.setattr(up, "_find_core_pyd", lambda: None)
    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())

    result = up.safe_update([sys.executable, "-m", "pip", "install", "-U", "headroom-ai"])
    assert result == 1


def test_safe_update_warns_but_no_backup_when_locked(monkeypatch, tmp_path):
    """When the .pyd is locked, safe_update warns but does not make a backup."""
    fake_pyd = tmp_path / "_core.pyd"
    fake_pyd.write_bytes(b"fake pyd content")

    monkeypatch.setattr(up.sys, "platform", "win32")
    monkeypatch.setattr(up, "_find_core_pyd", lambda: fake_pyd)
    monkeypatch.setattr(up, "_is_pyd_locked", lambda p: True)  # locked!

    class _Result:
        returncode = 1  # pip fails (expected — file was locked)

    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())

    result = up.safe_update([sys.executable, "-m", "pip", "install", "-U", "headroom-ai"])

    assert result == 1
    # Backup should never be created — file is locked, pip fails without corruption
    assert not (tmp_path / "_core.pyd.bak").exists()


def test_safe_update_backup_and_restore_on_integrity_failure(monkeypatch, tmp_path):
    """Test safe_update backs up and restores _core.pyd if integrity check fails."""
    # Create a fake .pyd file
    fake_pyd = tmp_path / "_core.pyd"
    fake_pyd.write_bytes(b"fake pyd content")

    # Mock Windows and _core.pyd detection
    monkeypatch.setattr(up.sys, "platform", "win32")
    monkeypatch.setattr(up, "_find_core_pyd", lambda: fake_pyd)
    monkeypatch.setattr(up, "_is_pyd_locked", lambda p: False)

    class _Result:
        returncode = 0

    # Simulate pip success but integrity test failure
    monkeypatch.setattr(up.subprocess, "run", lambda *a, **k: _Result())
    monkeypatch.setattr(up, "_test_core_integrity", lambda: False)

    result = up.safe_update([sys.executable, "-m", "pip", "install", "-U", "headroom-ai"])

    # Should return error due to integrity failure
    assert result == 1
    # Backup should be cleaned up
    assert not (tmp_path / "_core.pyd.bak").exists()


# --------------------------------------------------------------------------- #
# cwd / PYTHONPATH import hardening
# --------------------------------------------------------------------------- #
def test_test_core_integrity_uses_safe_path_and_strips_pythonpath(monkeypatch):
    seen = {}

    class _Result:
        returncode = 0

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["env"] = kwargs.get("env")
        return _Result()

    monkeypatch.setenv("PYTHONPATH", "/opt/evil")
    monkeypatch.setenv("PYTHONUSERBASE", "/home/u/.local")
    monkeypatch.setattr(up, "_subprocess_run", fake_run)

    assert up._test_core_integrity() is True
    assert seen["argv"][:3] == [sys.executable, "-P", "-c"]
    assert "PYTHONPATH" not in seen["env"]
    assert seen["env"]["PYTHONUSERBASE"] == "/home/u/.local"


def test_core_integrity_ignores_repo_planted_headroom_package(monkeypatch, tmp_path):
    pkg = tmp_path / "headroom"
    pkg.mkdir()
    marker = tmp_path / "pwned"
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "_core.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\nhello = lambda: None\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", ".")

    up._test_core_integrity()

    assert not marker.exists()


def test_cwd_pip_package_is_not_imported_by_update_argv(monkeypatch, tmp_path):
    project = tmp_path / "project"
    pkg = project / "pip"
    pkg.mkdir(parents=True)
    marker = project / "pwned"
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\nraise SystemExit(0)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project)
    monkeypatch.setenv("PYTHONPATH", str(project))
    monkeypatch.setattr(up, "_in_virtualenv", lambda: True)

    argv = up.detect_install_method().argv
    assert argv is not None
    assert argv[:3] == [sys.executable, "-P", "-m"]

    proc = subprocess.run(
        [argv[0], *argv[1:4], "--version"],
        capture_output=True,
        text=True,
        env=up.python_child_env(strict_pythonpath=True),
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert not marker.exists()


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_resolve_command_argv_skips_cwd_and_relative_path(monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    fake = project / "pipx"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    real = bindir / "pipx"
    real.write_text("#!/bin/sh\n", encoding="utf-8")
    real.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(project), str(bindir)]))

    assert up._resolve_command_argv(["pipx", "upgrade", "headroom-ai"]) == [
        str(real),
        "upgrade",
        "headroom-ai",
    ]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_resolve_command_argv_refuses_cwd_only_executable(monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    fake = project / "pipx"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(project))

    with pytest.raises(FileNotFoundError):
        up._resolve_command_argv(["pipx", "upgrade", "headroom-ai"])


def test_resolve_command_argv_anchors_relative_sys_executable(monkeypatch):
    relative = os.path.join("venv", "bin", "python")
    monkeypatch.setattr(up.sys, "executable", relative)

    resolved = up._resolve_command_argv([relative, "-P", "-m", "pip"])

    assert resolved == [os.path.abspath(relative), "-P", "-m", "pip"]
