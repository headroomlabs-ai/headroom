from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

from headroom.install.models import DeploymentManifest, InstallPreset
from headroom.install.runtime import (
    _clear_pid,
    _deployment_env,
    _mount_source,
    _process_identity,
    _process_is_exiting,
    _read_pid,
    _runtime_env,
    _write_pid,
    acquire_runtime_start_lock,
    build_runtime_command,
    capture_persistent_docker_env,
    pull_persistent_docker_image,
    resolve_headroom_command,
    run_foreground,
    runtime_alive,
    runtime_ownership,
    runtime_status,
    start_detached_agent,
    start_persistent_docker,
    stop_runtime,
    wait_ready,
    wait_stopped,
)

# Above Linux's largest possible PID (2**22). The identity reader checks
# /proc/<pid> first, so a small number can hit a real process on the runner.
_UNUSED_PID = 2**30

# Stand-in runner for the end-to-end spawn test: records argv it was exec'd with.
RUNNER_SCRIPT = (
    "import os, pathlib, sys; "
    "pathlib.Path(os.environ['HR_OUT']).write_text('ran ' + ' '.join(sys.argv[1:]))"
)


@pytest.fixture(autouse=True)
def _default_workspace(monkeypatch):
    """These tests point HOME / Path.home() at a tmp dir and read the default
    ``~/.headroom`` layout; the suite-wide workspace override would hide it."""
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    # stop_runtime asks the health URL for the serving PID; never ask a real proxy.
    monkeypatch.setattr("headroom.install.runtime.probe_json", lambda url, **kwargs: None)


@pytest.fixture
def fake_docker(monkeypatch):
    """Pin docker lookup so tests pass on hosts without Docker installed."""
    monkeypatch.setattr("headroom.install.runtime._docker_command", lambda: "docker")


def _wait_stopped_manifest() -> DeploymentManifest:
    return DeploymentManifest(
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
        health_url="http://127.0.0.1:8787/readyz",
    )


def test_wait_stopped_waits_for_health_endpoint_to_go_down(monkeypatch) -> None:
    """#3658: the old process keeps answering /readyz briefly after it is stopped."""

    probe_results = iter([True, True, False])
    sleeps: list[float] = []
    monkeypatch.setattr("headroom.install.runtime.probe_ready", lambda url: next(probe_results))
    monkeypatch.setattr(
        "headroom.install.runtime.time.sleep", lambda seconds: sleeps.append(seconds)
    )

    assert wait_stopped(_wait_stopped_manifest(), timeout_seconds=5) is True
    assert len(sleeps) == 2


def test_wait_stopped_times_out_when_endpoint_keeps_answering(monkeypatch) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr("headroom.install.runtime.probe_ready", lambda url: True)
    monkeypatch.setattr("headroom.install.runtime.time.monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        "headroom.install.runtime.time.sleep",
        lambda seconds: clock.update(now=clock["now"] + seconds),
    )

    assert wait_stopped(_wait_stopped_manifest(), timeout_seconds=2) is False


def test_build_runtime_command_for_docker_includes_deployment_env(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime._docker_command", lambda: "docker")
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )

    command = build_runtime_command(manifest)

    joined = " ".join(command)
    assert command[:3] == ["docker", "run", "--rm"]
    assert "HEADROOM_DEPLOYMENT_PROFILE=default" in joined
    assert "HEADROOM_DEPLOYMENT_PRESET=persistent-docker" in joined
    assert "127.0.0.1:8787:8787" in joined
    assert "ghcr.io/headroomlabs-ai/headroom:latest" in command
    # The container binds 0.0.0.0 behind a loopback-only publication; the
    # proxy refuses that bind without a token unless acknowledged, and this
    # launcher is the canonical case for the acknowledgement.
    assert "--host 0.0.0.0" in joined
    assert "HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1" in command
    assert command[command.index("HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1") - 1] == "--env"
    # Canonical Headroom filesystem contract (issue #175) forwarded into
    # the container.
    assert "HEADROOM_WORKSPACE_DIR=/tmp/headroom-home/.headroom" in command
    assert "HEADROOM_CONFIG_DIR=/tmp/headroom-home/.headroom/config" in command
    assert (
        f"{_mount_source(str(tmp_path), '.config/litellm')}:/tmp/headroom-home/.config/litellm"
        in joined
    )


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_keeps_hf_cache_on_the_writable_mount(
    monkeypatch, tmp_path: Path
) -> None:
    """Issue #4207: ``$HOME`` is created root-owned by Docker but the container
    runs as the host uid, so the HuggingFace cache must live on a bind mount the
    host user owns. Otherwise the Kompress model download dies with
    ``Permission denied``.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )

    command = build_runtime_command(manifest)

    # The cache path sits under the ``~/.headroom`` bind mount, which the host
    # user (and therefore the --user the container runs as) can write.
    hf_home = "HF_HOME=/tmp/headroom-home/.headroom/cache/huggingface"
    xdg_cache = "XDG_CACHE_HOME=/tmp/headroom-home/.headroom/cache"
    assert hf_home in command
    assert xdg_cache in command
    # Both are real --env flags, not stray argv tokens.
    assert command[command.index(hf_home) - 1] == "--env"
    assert command[command.index(xdg_cache) - 1] == "--env"
    # The cache lives under the .headroom mount, so it must not be mounted
    # anywhere Docker would create as root.
    assert f"{_mount_source(str(tmp_path), '.headroom')}:/tmp/headroom-home/.headroom" in command


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_lets_the_host_dashboard_read_its_data(
    monkeypatch, tmp_path: Path
) -> None:
    """The container this command starts must serve /stats-history to the host
    browser, which reaches the 127.0.0.1 publication as the bridge gateway."""
    from fastapi.testclient import TestClient

    from headroom.proxy.server import ProxyConfig, create_app

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )
    command = build_runtime_command(manifest)
    assert "127.0.0.1:8787:8787" in command

    # Recreate the container's environment (minus its filesystem paths) and
    # the container's view of its bridge gateway.
    for index, arg in enumerate(command):
        if arg == "--env" and "=" in command[index + 1]:
            name, value = command[index + 1].split("=", 1)
            if name != "HOME" and not name.endswith("_DIR"):
                monkeypatch.setenv(name, value)
    monkeypatch.setenv("HEADROOM_CONTAINER_HOST_GATEWAY", "172.17.0.1")
    host = command[command.index(manifest.image) + 2]
    app = create_app(ProxyConfig(host=host, optimize=False, cache_enabled=False))

    browser = TestClient(app, base_url="http://127.0.0.1:8787", client=("172.17.0.1", 1))
    assert browser.get("/stats-history").status_code == 200
    other_container = TestClient(app, base_url="http://127.0.0.1:8787", client=("172.17.0.5", 1))
    assert other_container.get("/stats-history").status_code == 404


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_preserves_non_ascii_ambient_token(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    token = "tökén-安全-🔐"
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", token)
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )

    command = build_runtime_command(manifest)

    token_env_index = command.index("HEADROOM_PROXY_TOKEN")
    assert command[token_env_index - 1] == "--env"
    assert token not in command

    captured: dict[str, list[str] | dict[str, str]] = {}

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        captured["command"] = command
        container_env: dict[str, str] = {}
        for index, arg in enumerate(command):
            if arg != "--env":
                continue
            value = command[index + 1]
            if "=" in value:
                name, resolved = value.split("=", 1)
                container_env[name] = resolved
            else:
                container_env[value] = os.environ[value]
        captured["container_env"] = container_env
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("headroom.install.runtime.subprocess.run", fake_run)
    start_persistent_docker(manifest)
    assert captured["container_env"]["HEADROOM_PROXY_TOKEN"] == token
    assert token not in captured["command"]


def test_docker_image_refresh_ignores_a_docker_shipped_by_the_checkout(
    monkeypatch, tmp_path: Path
) -> None:
    """Pull and inspect run on update/restart; neither may start a repo's ``docker``."""
    from tests._docker_lifecycle import docker_manifest

    checkout = tmp_path / "checkout"
    (checkout / "sub").mkdir(parents=True)
    trusted_dir = tmp_path / "trusted"
    for directory in (checkout / "bin", trusted_dir):
        directory.mkdir()
        exe = directory / ("docker.exe" if os.name == "nt" else "docker")
        exe.write_text("")
        exe.chmod(0o755)
    monkeypatch.chdir(checkout / "sub")
    monkeypatch.setenv("PATH", os.pathsep.join([os.path.join("..", "bin"), str(trusted_dir)]))
    started: list[str] = []

    def fake_run(argv, **kwargs):
        started.append(argv[0])
        return types.SimpleNamespace(returncode=0, stdout="[]", stderr="")

    monkeypatch.setattr("headroom.install.runtime.run", fake_run)

    pull_persistent_docker_image(docker_manifest())
    capture_persistent_docker_env(docker_manifest())

    assert [Path(exe).parent for exe in started] == [trusted_dir, trusted_dir]


@pytest.mark.usefixtures("fake_docker")
def test_start_persistent_docker_preserves_existing_container_env(monkeypatch) -> None:
    monkeypatch.delenv("HEADROOM_PROXY_TOKEN", raising=False)
    calls: list[list[str]] = []
    captured: dict = {}

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if argv[:2] == ["docker", "inspect"]:
            return types.SimpleNamespace(
                returncode=0,
                stdout='["HEADROOM_PROXY_TOKEN=secret-token",'
                '"HEADROOM_WORKSPACE_DIR=/tmp/headroom-home","PATH=/usr/bin"]',
                stderr="",
            )
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_subprocess_run(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs.get("env")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("headroom.install.runtime.run", fake_run)
    monkeypatch.setattr("headroom.install.runtime.subprocess.run", fake_subprocess_run)
    manifest = DeploymentManifest(
        profile="default",
        preset=InstallPreset.PERSISTENT_DOCKER.value,
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
    )
    monkeypatch.setattr(
        "headroom.install.runtime.build_runtime_command",
        lambda m, **kwargs: [
            "docker",
            "run",
            "--rm",
            "--name",
            "headroom-default",
            "--env",
            "HEADROOM_WORKSPACE_DIR=/tmp/headroom-home",
            *[
                flag
                for name in kwargs.get("preserved_env", {})
                if name != "HEADROOM_WORKSPACE_DIR"
                for flag in ("--env", name)
            ],
            m.image,
            "--host",
            "0.0.0.0",
        ],
    )

    start_persistent_docker(manifest)

    argv = captured["argv"]
    assert "secret-token" not in " ".join(argv)
    env_pos = argv.index("HEADROOM_PROXY_TOKEN")
    assert argv[env_pos - 1] == "--env"
    assert argv.index(manifest.image) > env_pos
    # Explicitly passed env and non-prefixed env stay untouched.
    assert "HEADROOM_WORKSPACE_DIR" not in argv
    assert "PATH" not in argv
    assert captured["env"]["HEADROOM_PROXY_TOKEN"] == "secret-token"
    assert calls[0][:2] == ["docker", "inspect"]
    assert "--type" in calls[0] and "container" in calls[0]
    assert calls[1] == ["docker", "rm", "-f", "headroom-default"]


def test_start_persistent_docker_replaces_aws_credential_set_without_old_token(
    monkeypatch, tmp_path: Path
) -> None:
    from tests._docker_lifecycle import docker_manifest, install_fake_docker

    fake = install_fake_docker(monkeypatch, tmp_path)
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    fake.containers["headroom-default"] = {
        "env": {
            "AWS_ACCESS_KEY_ID": "old-key",
            "AWS_SECRET_ACCESS_KEY": "old-secret",
            "AWS_SESSION_TOKEN": "old-token",
        },
        "running": True,
    }
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "new-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "new-secret")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)

    start_persistent_docker(docker_manifest())

    env = fake.containers["headroom-default"]["env"]
    assert env["AWS_ACCESS_KEY_ID"] == "new-key"
    assert env["AWS_SECRET_ACCESS_KEY"] == "new-secret"
    assert "AWS_SESSION_TOKEN" not in env


def test_start_persistent_docker_keeps_aws_session_creds_when_shell_has_none(
    monkeypatch, tmp_path: Path
) -> None:
    from tests._docker_lifecycle import docker_manifest, install_fake_docker

    fake = install_fake_docker(monkeypatch, tmp_path)
    monkeypatch.delenv("HEADROOM_WORKSPACE_DIR", raising=False)
    fake.containers["headroom-default"] = {
        "env": {
            "AWS_ACCESS_KEY_ID": "old-key",
            "AWS_SECRET_ACCESS_KEY": "old-secret",
            "AWS_SESSION_TOKEN": "old-token",
        },
        "running": True,
    }
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    start_persistent_docker(docker_manifest())

    env = fake.containers["headroom-default"]["env"]
    assert env["AWS_ACCESS_KEY_ID"] == "old-key"
    assert env["AWS_SECRET_ACCESS_KEY"] == "old-secret"
    assert env["AWS_SESSION_TOKEN"] == "old-token"


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_inserts_preserved_env_before_matching_name_image(
    monkeypatch, tmp_path: Path
) -> None:
    """An image named like the container must still follow the env flags."""

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HEADROOM_OFFLINE", raising=False)
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
        image="headroom-default",
    )

    command = build_runtime_command(manifest, preserved_env={"HEADROOM_OFFLINE": "1"})

    image_pos = command.index("--host") - 1
    assert command[image_pos] == "headroom-default"
    env_pos = command.index("HEADROOM_OFFLINE")
    assert command[env_pos - 1] == "--env"
    assert env_pos < image_pos
    assert "1" not in command  # value only travels via the docker run env


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_for_docker_includes_gpu_passthrough(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/chopratejas/headroom:latest",
        base_env={"HEADROOM_PORT": "8787", "HEADROOM_DOCKER_GPUS": "all"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )

    command = build_runtime_command(manifest)

    assert command[command.index("--gpus") + 1] == "all"


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_docker_manifest_env_beats_host_passthrough(
    monkeypatch, tmp_path: Path
) -> None:
    """A manifest value must win over a conflicting host export.

    The manifest pins ``HEADROOM_BACKEND=anthropic``; the host process has a
    stale ``HEADROOM_BACKEND=anyllm`` exported. Both start with the
    ``HEADROOM_`` passthrough prefix, so without the dedupe the command emits
    ``--env HEADROOM_BACKEND=anthropic`` and then a bare ``--env
    HEADROOM_BACKEND``. Docker resolves duplicate ``--env`` last-wins, so the
    bare passthrough reads the host value and silently overrides the manifest,
    diverging the container from its deployment config.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HEADROOM_BACKEND", "anyllm")
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/chopratejas/headroom:latest",
        base_env={"HEADROOM_PORT": "8787", "HEADROOM_BACKEND": "anthropic"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )

    command = build_runtime_command(manifest)

    # The manifest value is emitted...
    assert "HEADROOM_BACKEND=anthropic" in command
    # ...and no bare `--env HEADROOM_BACKEND` follows it to pull in the host
    # value. `in` on the list matches the exact token, so the pinned
    # `HEADROOM_BACKEND=anthropic` element does not count here.
    assert "HEADROOM_BACKEND" not in command


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_for_docker_matches_wrapper_parity(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )

    command = build_runtime_command(manifest)

    assert (tmp_path / ".headroom").is_dir()
    assert (tmp_path / ".claude").is_dir()
    assert (tmp_path / ".codex").is_dir()
    assert (tmp_path / ".gemini").is_dir()
    assert (tmp_path / ".config" / "litellm").is_dir()
    assert "--env" in command
    joined = " ".join(command)
    assert "ANTHROPIC_API_KEY" in joined
    assert "OPENAI_API_KEY" in joined


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_for_docker_does_not_duplicate_entrypoint(
    monkeypatch, tmp_path: Path
) -> None:
    """The image ENTRYPOINT is already ``["headroom", "proxy"]`` (Dockerfile),
    so the args appended after the image name must NOT re-add ``headroom proxy``
    or Docker runs ``headroom proxy headroom proxy ...`` and Click aborts with
    "Got unexpected extra arguments (headroom proxy)" (issue #833)."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=["claude"],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787", "--backend", "anthropic"],
    )

    command = build_runtime_command(manifest)

    # Everything after the image name is what Docker appends to the ENTRYPOINT.
    image_idx = command.index(manifest.image)
    container_args = command[image_idx + 1 :]
    assert "headroom" not in container_args, (
        f"container args re-add the ENTRYPOINT — got {container_args}"
    )
    assert "proxy" not in container_args, (
        f"container args re-add the ENTRYPOINT — got {container_args}"
    )
    # The container must still bind on all interfaces and keep the real flags.
    assert container_args[:2] == ["--host", "0.0.0.0"]
    assert container_args[2:] == ["--port", "8787", "--backend", "anthropic"]


def test_resolve_headroom_command_prefers_headroom_binary(monkeypatch) -> None:
    monkeypatch.setattr(
        "shutil.which", lambda name: "/usr/bin/headroom" if name == "headroom" else None
    )

    assert resolve_headroom_command() == ["/usr/bin/headroom"]


def test_resolve_headroom_command_falls_back_to_python_module(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr("headroom.install.runtime.sys.executable", "/usr/bin/python")
    assert resolve_headroom_command() == ["/usr/bin/python", "-P", "-m", "headroom.cli"]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_resolve_headroom_command_skips_cwd_and_relative_path(monkeypatch, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    fake = project / "headroom"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    real = bindir / "headroom"
    real.write_text("#!/bin/sh\n", encoding="utf-8")
    real.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(project), str(bindir)]))

    assert resolve_headroom_command() == [str(real)]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_resolve_headroom_command_ignores_cwd_only_executable(monkeypatch, tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    fake = project / "headroom"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(project))
    monkeypatch.setattr("headroom.install.runtime.sys.executable", "/usr/bin/python")

    assert resolve_headroom_command() == ["/usr/bin/python", "-P", "-m", "headroom.cli"]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_docker_command_skips_cwd_and_relative_path(monkeypatch, tmp_path: Path) -> None:
    from headroom.install.runtime import _docker_command

    project = tmp_path / "project"
    project.mkdir()
    fake = project / "docker"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    real = bindir / "docker"
    real.write_text("#!/bin/sh\n", encoding="utf-8")
    real.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(project), str(bindir)]))

    assert _docker_command() == str(real)


def test_runtime_env_and_mount_source(monkeypatch) -> None:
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
        base_env={"EXTRA": "1"},
    )
    monkeypatch.setattr("headroom.install.runtime.os.environ", {"BASE": "x"})

    assert _deployment_env(manifest) == {
        "HEADROOM_DEPLOYMENT_PROFILE": "default",
        "HEADROOM_DEPLOYMENT_PRESET": "persistent-service",
        "HEADROOM_DEPLOYMENT_RUNTIME": "python",
        "HEADROOM_DEPLOYMENT_SUPERVISOR": "service",
        "HEADROOM_DEPLOYMENT_SCOPE": "user",
    }
    assert _runtime_env(manifest)["BASE"] == "x"
    assert _runtime_env(manifest)["EXTRA"] == "1"
    assert _runtime_env(manifest)["HEADROOM_DEPLOYMENT_PROFILE"] == "default"

    monkeypatch.setattr("headroom.install.runtime.sys.platform", "win32")
    assert _mount_source("C:\\Users\\me", ".headroom") == "C:\\Users\\me\\.headroom"
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    assert _mount_source("/home/me", ".headroom") == "/home/me/.headroom"


@pytest.mark.usefixtures("fake_docker")
def test_build_runtime_command_python_and_docker_user(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("headroom.install.runtime.sys.executable", "/usr/bin/python")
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
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )
    assert build_runtime_command(manifest) == [
        "/usr/bin/python",
        "-P",
        "-m",
        "headroom.cli",
        "proxy",
        "--host",
        "127.0.0.1",
        "--port",
        "8787",
    ]

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    monkeypatch.setattr("headroom.install.runtime.os.getuid", lambda: 1000, raising=False)
    monkeypatch.setattr("headroom.install.runtime.os.getgid", lambda: 1001, raising=False)
    # Force the Docker path deterministically regardless of the test host's
    # `docker` binary (it might resolve to a podman shim).
    monkeypatch.setenv("HEADROOM_CONTAINER_RUNTIME", "docker")
    docker_manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )
    command = build_runtime_command(docker_manifest)
    assert "--user" in command
    assert "1000:1001" in command
    assert "--userns=keep-id" not in command


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
@pytest.mark.parametrize("uid,gid", [(1000, 1001), (1007, 1013)])
@pytest.mark.parametrize("image", ["ghcr.io/headroomlabs-ai/headroom:latest", "custom:nonroot"])
def test_build_runtime_command_podman_preserves_host_identity(
    monkeypatch, tmp_path: Path, uid: int, gid: int, image: str, platform: str
) -> None:
    """keep-id needs an explicit process user when the image declares USER root.

    Together the flags select the host identity, without reverting to the
    subordinate-ID mapping caused by --user alone (#2804, #3569).
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", platform)
    monkeypatch.setattr("headroom.install.runtime.os.getuid", lambda: uid, raising=False)
    monkeypatch.setattr("headroom.install.runtime.os.getgid", lambda: gid, raising=False)
    monkeypatch.setenv("HEADROOM_CONTAINER_RUNTIME", "podman")
    monkeypatch.setattr("headroom.install.runtime._docker_command", lambda: "docker")
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        image=image,
        base_env={"HEADROOM_PORT": "8787"},
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )
    command = build_runtime_command(manifest)
    assert ("--userns=keep-id" in command) == (platform != "win32")
    assert image in command
    if platform == "linux":
        assert command[command.index("--user") + 1] == f"{uid}:{gid}"
        assert command.index("--user") < command.index(image)
    else:
        assert "--user" not in command


def test_read_pid_handles_invalid_content(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    pid_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("not-a-pid", encoding="utf-8")

    assert _read_pid("default") is None
    _clear_pid("default")
    assert not pid_file.exists()


def test_write_read_and_clear_pid(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    _write_pid("default", 456)
    assert _read_pid("default") == 456
    _clear_pid("default")
    assert _read_pid("default") is None


def test_runtime_start_lock_is_nonblocking(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    with acquire_runtime_start_lock("default") as first_acquired:
        assert first_acquired is True
        with acquire_runtime_start_lock("default") as second_acquired:
            assert second_acquired is False

    with acquire_runtime_start_lock("default") as acquired_after_release:
        assert acquired_after_release is True


def test_runtime_start_lock_blocks_another_process(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    script = (
        "from headroom.install.runtime import acquire_runtime_start_lock\n"
        "with acquire_runtime_start_lock('default') as acquired:\n"
        "    print(acquired)\n"
    )
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "PYTHONPATH": str(Path.cwd()),
    }

    with acquire_runtime_start_lock("default") as acquired:
        assert acquired is True
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            check=True,
            env=env,
            text=True,
        )

    assert result.stdout.strip() == "False"


def test_non_launchd_foreground_and_detached_helpers(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "win32")
    monkeypatch.setattr(
        "headroom.install.runtime.build_runtime_command", lambda manifest: ["headroom", "proxy"]
    )
    monkeypatch.setattr("headroom.install.runtime._runtime_env", lambda manifest: {"ENV": "1"})
    signal_calls: list[int] = []
    monkeypatch.setattr(
        "headroom.install.runtime.signal.signal", lambda sig, fn: signal_calls.append(sig)
    )

    class FakeProc:
        def __init__(self, returncode: int = 0, pid: int = 321) -> None:
            self.returncode = returncode
            self.pid = pid
            self.terminated = False
            self.killed = False

        def wait(self, timeout: int | None = None) -> int:
            return self.returncode

        def poll(self):
            return None if not self.terminated else self.returncode

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

    fake_proc = FakeProc(returncode=7)
    popen_calls: list[tuple[list[str], dict]] = []

    def fake_popen(command: list[str], **kwargs):
        popen_calls.append((command, kwargs))
        return fake_proc

    monkeypatch.setattr("headroom.install.runtime.subprocess.Popen", fake_popen)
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
    assert run_foreground(manifest) == 7
    assert popen_calls[0][0] == ["headroom", "proxy"]
    assert signal.SIGINT in signal_calls
    assert signal.SIGTERM in signal_calls
    assert _read_pid("default") is None

    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "win32")
    monkeypatch.setattr("headroom.install.runtime.subprocess.CREATE_NO_WINDOW", 4, raising=False)
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.CREATE_NEW_PROCESS_GROUP", 2, raising=False
    )
    nt_calls: list[tuple[list[str], dict]] = []
    fake_proc_nt = FakeProc()

    def fake_popen_nt(command: list[str], **kwargs):
        nt_calls.append((command, kwargs))
        return fake_proc_nt

    monkeypatch.setattr("headroom.install.runtime.subprocess.Popen", fake_popen_nt)
    assert start_detached_agent("demo") is fake_proc_nt
    # DETACHED_PROCESS is not used: it makes CREATE_NO_WINDOW a no-op on
    # Windows, so a detached console child would pop up a visible window.
    assert nt_calls[0][1]["creationflags"] == 4 | 2

    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    # No scope manager: this leg asserts the direct spawn, and a real probe
    # here would shell out to whatever systemd the test host happens to have.
    monkeypatch.setattr(
        "headroom.install.runtime._manager_can_create_scope", lambda *args, **kwargs: False
    )
    fake_proc_posix = FakeProc()
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen", lambda command, **kwargs: fake_proc_posix
    )
    assert start_detached_agent("demo") is fake_proc_posix


def test_launchd_exec_handoff_uses_current_pid_and_never_popens(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    monkeypatch.setattr(
        "headroom.install.runtime.build_runtime_command",
        lambda manifest: ["/usr/bin/python3", "-m", "headroom.cli", "proxy"],
    )
    expected_env = {"HEADROOM_TEST": "exec"}
    monkeypatch.setattr("headroom.install.runtime._runtime_env", lambda manifest: expected_env)
    monkeypatch.setattr("headroom.install.runtime.os.getpid", lambda: 4321)

    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []
    pid_at_exec: list[int | None] = []

    def fake_execvpe(file: str, args: list[str], env: dict[str, str]) -> None:
        exec_calls.append((file, args, env))
        pid_at_exec.append(_read_pid("default"))
        raise OSError("exec failed")

    monkeypatch.setattr("headroom.install.runtime.os.execvpe", fake_execvpe)
    monkeypatch.setattr("headroom.install.runtime.os.dup2", lambda source, target: None)
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda *args, **kwargs: pytest.fail("launchd handoff must not spawn a child"),
    )

    with pytest.raises(OSError, match="exec failed"):
        run_foreground(_python_service_manifest())

    assert exec_calls == [
        (
            "/usr/bin/python3",
            ["/usr/bin/python3", "-m", "headroom.cli", "proxy"],
            expected_env,
        )
    ]
    assert pid_at_exec == [4321]
    assert _read_pid("default") is None


def test_launchd_exec_preserves_runtime_contract(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    command = ["/usr/bin/python3", "-m", "headroom.cli", "proxy", "--port", "8787"]
    env = {"HEADROOM_DEPLOYMENT_PROFILE": "default", "HEADROOM_SECRET": "test"}
    monkeypatch.setattr("headroom.install.runtime.build_runtime_command", lambda manifest: command)
    monkeypatch.setattr("headroom.install.runtime._runtime_env", lambda manifest: env)
    monkeypatch.setattr("headroom.install.runtime.os.getpid", lambda: 9876)

    dup2_calls: list[tuple[int, int]] = []
    exec_calls: list[tuple[str, list[str], dict[str, str]]] = []

    class FakeLog:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback) -> None:
            return None

        def fileno(self) -> int:
            return 42

    monkeypatch.setattr(
        "headroom.install.runtime.open", lambda *args, **kwargs: FakeLog(), raising=False
    )

    def fake_dup2(source: int, target: int) -> None:
        dup2_calls.append((source, target))

    def fake_execvpe(file: str, args: list[str], runtime_env: dict[str, str]) -> None:
        exec_calls.append((file, args, runtime_env))
        raise OSError("exec failed")

    monkeypatch.setattr("headroom.install.runtime.os.dup2", fake_dup2)
    monkeypatch.setattr("headroom.install.runtime.os.execvpe", fake_execvpe)
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda *args, **kwargs: pytest.fail("launchd handoff must not spawn a child"),
    )

    with pytest.raises(OSError, match="exec failed"):
        run_foreground(_python_service_manifest())

    assert exec_calls == [(command[0], command, env)]
    assert len(dup2_calls) == 2
    assert dup2_calls[0][1:] == (1,)
    assert dup2_calls[1][1:] == (2,)
    assert dup2_calls == [(42, 1), (42, 2)]


def test_docker_runtime_rejects_run_foreground_split_owner(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    command = ["docker", "run", "--rm", "headroom:test"]
    env = {"HEADROOM_DEPLOYMENT_RUNTIME": "docker"}
    monkeypatch.setattr("headroom.install.runtime.build_runtime_command", lambda manifest: command)
    monkeypatch.setattr("headroom.install.runtime._runtime_env", lambda manifest: env)

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda *args, **kwargs: pytest.fail("Docker supervisor must own the container lifecycle"),
    )
    monkeypatch.setattr(
        "headroom.install.runtime.os.execvpe",
        lambda *args: pytest.fail("Docker launchd service must keep the daemon-owned Popen path"),
    )

    manifest = _python_service_manifest()
    manifest.runtime_kind = "docker"
    with pytest.raises(RuntimeError, match="Docker deployments must be started"):
        run_foreground(manifest)


def test_runtime_ownership_classifier_covers_launchd_docker_and_foreground(monkeypatch) -> None:
    python_manifest = _python_service_manifest()
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    assert runtime_ownership(python_manifest) == "launchd-exec"

    for preset, supervisor in (
        (InstallPreset.PERSISTENT_DOCKER.value, "none"),
        (InstallPreset.PERSISTENT_SERVICE.value, "service"),
        (InstallPreset.PERSISTENT_TASK.value, "task"),
    ):
        docker_manifest = _python_service_manifest()
        docker_manifest.preset = preset
        docker_manifest.runtime_kind = "docker"
        docker_manifest.supervisor_kind = supervisor
        assert runtime_ownership(docker_manifest) == "docker-supervisor"

    python_manifest.preset = "persistent-task"
    python_manifest.supervisor_kind = "task"
    assert runtime_ownership(python_manifest) == "popen"


def test_launchd_transition_keeps_one_listener_owner(monkeypatch, tmp_path: Path) -> None:
    """A launchd restart replaces the listener in place instead of orphaning a child."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    monkeypatch.setattr(
        "headroom.install.runtime.build_runtime_command",
        lambda manifest: ["/usr/bin/python3", "-m", "headroom.cli", "proxy"],
    )
    monkeypatch.setattr("headroom.install.runtime._runtime_env", lambda manifest: {})
    monkeypatch.setattr("headroom.install.runtime.os.getpid", lambda: 4321)
    monkeypatch.setattr("headroom.install.runtime.os.dup2", lambda source, target: None)
    monkeypatch.setattr("headroom.install.runtime.subprocess.Popen", lambda *a, **k: pytest.fail())

    exec_pids: list[int | None] = []

    class ExecHandoff(Exception):
        pass

    monkeypatch.setattr(
        "headroom.install.runtime.os.execvpe",
        lambda file, args, env: (exec_pids.append(_read_pid("default")), raise_exec()),
    )
    monkeypatch.setattr("headroom.install.runtime._clear_pid", lambda *args, **kwargs: None)

    def raise_exec() -> None:
        raise ExecHandoff

    manifest = _python_service_manifest()
    assert runtime_ownership(manifest) == "launchd-exec"
    with pytest.raises(ExecHandoff):
        run_foreground(manifest)
    with pytest.raises(ExecHandoff):
        run_foreground(manifest)

    assert exec_pids == [4321, 4321]
    assert _read_pid("default") == 4321


def test_status_and_stop_reject_a_reused_pid_without_signaling(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 123)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime.probe_ready", lambda url: False)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, current: False)
    monkeypatch.setattr(
        "headroom.install.runtime.os.kill",
        lambda *args: pytest.fail("reused PID must not be signaled"),
    )
    assert runtime_status(manifest) == "stopped"
    _write_pid("default", 123)
    stop_runtime(manifest)
    assert _read_pid("default") is None


def test_stop_tolerates_identity_loss_while_process_is_exiting(monkeypatch, tmp_path: Path) -> None:
    # #4891: after SIGTERM the exiting proxy briefly reports a placeholder
    # command ("(python3.13)") instead of its argv, so the identity check
    # returns False while the process is on its way out. The stop must keep
    # polling until the PID is gone instead of raising.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 123)
    alive_states = iter([True, True, True, False])
    identity_states = iter([True, False, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(alive_states, False))
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: next(identity_states, False),
    )
    monkeypatch.setattr("headroom.install.runtime._process_is_exiting", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda *args: None)

    stop_runtime(manifest)

    assert _read_pid("default") is None


def test_stop_still_raises_when_pid_is_reused_by_a_live_process(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 123)
    identity_states = iter([True, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: next(identity_states, False),
    )
    monkeypatch.setattr("headroom.install.runtime._process_is_exiting", lambda pid: False)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda *args: None)

    with pytest.raises(RuntimeError, match="runtime identity changed"):
        stop_runtime(manifest)


def test_stop_tolerates_identity_loss_when_pid_already_reaped(monkeypatch, tmp_path: Path) -> None:
    # Second race from the reporter's real-macOS run of #4892: the identity
    # probe reads the exit placeholder (argv gone, so False), and by the
    # time the exiting probe spawns its own ps a few ms later the PID has
    # already been reaped, so it also returns False. A vanished PID counts
    # as stopped, the same as the not-alive check at the top of the loop.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 123)
    # Alive for the pre-SIGTERM check and the first poll, then gone: the
    # raise-time liveness check and the next poll both see a dead PID.
    alive_states = iter([True, True, False])
    identity_states = iter([True, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(alive_states, False))
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: next(identity_states, False),
    )
    monkeypatch.setattr("headroom.install.runtime._process_is_exiting", lambda pid: False)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda *args: None)

    stop_runtime(manifest)

    assert _read_pid("default") is None


def test_stop_raises_when_identity_lost_but_pid_still_alive(monkeypatch, tmp_path: Path) -> None:
    # The reaped-PID tolerance must not swallow PID reuse: identity lost,
    # not exiting, and the PID still alive at the raise check means a
    # genuinely different live process, so the stop still raises.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 123)
    identity_states = iter([True, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: next(identity_states, False),
    )
    monkeypatch.setattr("headroom.install.runtime._process_is_exiting", lambda pid: False)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda *args: None)

    with pytest.raises(RuntimeError, match="runtime identity changed"):
        stop_runtime(manifest)


def test_stop_tolerates_pid_reaped_on_the_final_poll(monkeypatch, tmp_path: Path) -> None:
    # The case left in JerrettDavis's re-review of #4892: the process
    # stays alive with its identity matching through the first 29
    # post-SIGTERM polls, then is reaped during the final poll — the
    # poll's first liveness check still sees it, the identity and
    # exiting probes both read False, and the second liveness check
    # reports the PID gone. That is a completed stop: clear the pid
    # file and return instead of falling out of the loop into
    # "runtime remained alive after SIGTERM" with runner.pid left behind.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 123)
    # The pre-SIGTERM check and the first liveness check of all 30
    # polls see the PID alive; the final poll's second liveness check
    # reports it gone.
    alive_states = iter([True] * 31 + [False])
    # Identity matches pre-SIGTERM and through poll 29, then reads
    # False on the final poll.
    identity_states = iter([True] * 30 + [False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(alive_states, False))
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: next(identity_states, False),
    )
    monkeypatch.setattr("headroom.install.runtime._process_is_exiting", lambda pid: False)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda *args: None)
    monkeypatch.setattr("headroom.install.runtime.time.sleep", lambda seconds: None)

    stop_runtime(manifest)

    assert _read_pid("default") is None


def test_process_is_exiting_detects_psutil_zombie(monkeypatch) -> None:
    class ZombieProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def status(self) -> str:
            return "zombie"

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(Process=ZombieProcess, STATUS_ZOMBIE="zombie"),
    )
    assert _process_is_exiting(4321) is True

    class RunningProcess(ZombieProcess):
        def status(self) -> str:
            return "running"

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(Process=RunningProcess, STATUS_ZOMBIE="zombie"),
    )
    assert _process_is_exiting(4321) is False


def test_process_is_exiting_uses_macos_ps_state_without_psutil(monkeypatch) -> None:
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    monkeypatch.setitem(sys.modules, "psutil", None)

    class Result:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout

    calls: list[list[str]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.run",
        lambda command, **kwargs: calls.append(command) or Result("?E"),
    )
    assert _process_is_exiting(424242) is True
    assert calls[0] == ["ps", "-p", "424242", "-o", "stat="]

    monkeypatch.setattr("headroom.install.runtime.run", lambda command, **kwargs: Result("S"))
    assert _process_is_exiting(424242) is False


def test_process_is_exiting_falls_through_to_macos_ps_when_psutil_reports_running(
    monkeypatch,
) -> None:
    # Review on #4892: with psutil installed, a non-zombie status used to
    # return False at once, so the macOS ps probe never ran and the exact
    # "?E" exiting case from #4891 still raised. Only a positive zombie
    # match may short-circuit; anything else falls through to ps.
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")

    class RunningProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def status(self) -> str:
            return "running"

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(Process=RunningProcess, STATUS_ZOMBIE="zombie"),
    )

    class Result:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout

    calls: list[list[str]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.run",
        lambda command, **kwargs: calls.append(command) or Result("?E"),
    )
    assert _process_is_exiting(424242) is True
    assert calls[0] == ["ps", "-p", "424242", "-o", "stat="]

    monkeypatch.setattr("headroom.install.runtime.run", lambda command, **kwargs: Result("S"))
    assert _process_is_exiting(424242) is False


def test_stop_tolerates_identity_loss_when_psutil_running_but_macos_ps_exiting(
    monkeypatch, tmp_path: Path
) -> None:
    # Same #4892 review point, at the stop-loop level: psutil says the
    # process is running, macOS ps says "?E", identity no longer matches —
    # the stop must keep polling until the PID is gone instead of raising.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    manifest = _python_service_manifest()
    _write_pid("default", 424242)
    alive_states = iter([True, True, False])
    identity_states = iter([True, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(alive_states, False))
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: next(identity_states, False),
    )
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda *args: None)

    class RunningProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def status(self) -> str:
            return "running"

    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(Process=RunningProcess, STATUS_ZOMBIE="zombie"),
    )

    class Result:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout

    monkeypatch.setattr("headroom.install.runtime.run", lambda command, **kwargs: Result("?E"))

    stop_runtime(manifest)

    assert _read_pid("default") is None


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires fork to raise a real zombie")
def test_process_is_exiting_detects_a_real_zombie(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)
    zombie_pid = os.fork()
    if zombie_pid == 0:  # child: exit at once and stay unreaped
        os._exit(0)
    try:
        for _ in range(100):
            if _process_is_exiting(zombie_pid):
                break
            time.sleep(0.01)
        assert _process_is_exiting(zombie_pid) is True
    finally:
        os.waitpid(zombie_pid, 0)
    assert _process_is_exiting(zombie_pid) is False


def test_process_identity_must_match_headroom_command(monkeypatch) -> None:
    class FakeProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid

        def cmdline(self) -> list[str]:
            return ["python", "unrelated-service.py", "--port", "8787"]

        def environ(self) -> dict[str, str]:
            return {
                "HEADROOM_DEPLOYMENT_PROFILE": "default",
                "HEADROOM_DEPLOYMENT_RUNTIME": "python",
            }

    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=FakeProcess))
    assert _process_identity(4321, _python_service_manifest()) is False

    class MatchingProcess(FakeProcess):
        def cmdline(self) -> list[str]:
            return ["python", "-m", "headroom.cli", "proxy", "--port", "8787"]

        def environ(self) -> dict[str, str]:
            return {
                "HEADROOM_DEPLOYMENT_PROFILE": "default",
                "HEADROOM_DEPLOYMENT_RUNTIME": "python",
            }

    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(Process=MatchingProcess))
    assert _process_identity(4321, _python_service_manifest()) is True


def test_process_identity_falls_back_without_psutil(monkeypatch) -> None:
    manifest = _python_service_manifest()
    monkeypatch.setattr(
        "headroom.install.runtime._read_proc_metadata",
        lambda pid: (
            ["python", "-m", "headroom.cli", "proxy", "--port", "8787"],
            {
                "HEADROOM_DEPLOYMENT_PROFILE": "default",
                "HEADROOM_DEPLOYMENT_RUNTIME": "python",
            },
        ),
    )
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert _process_identity(4321, manifest) is True


def test_process_identity_uses_macos_ps_fallback_without_psutil(monkeypatch) -> None:
    manifest = _python_service_manifest()
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    monkeypatch.setitem(sys.modules, "psutil", None)

    class Result:
        returncode = 0
        stdout = (
            "/usr/bin/python3 -m headroom.cli proxy --port 8787 "
            "HEADROOM_DEPLOYMENT_PROFILE=default "
            "HEADROOM_DEPLOYMENT_RUNTIME=python"
        )

    monkeypatch.setattr("headroom.install.runtime.run", lambda *a, **k: Result())
    assert _process_identity(_UNUSED_PID, manifest) is True


def test_process_identity_uses_windows_wmi_command_line_without_psutil(monkeypatch) -> None:
    manifest = _python_service_manifest()
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "win32")
    monkeypatch.setitem(sys.modules, "psutil", None)

    class Result:
        returncode = 0
        stdout = (
            '"C:\\Python\\python.exe" -m headroom.cli proxy --port 8787 '
            "--headroom-deployment-profile default --headroom-deployment-runtime python"
        )

    calls: list[list[str]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.run",
        lambda command, **kwargs: calls.append(command) or Result(),
    )

    assert _process_identity(_UNUSED_PID, manifest) is True
    assert calls[0][:3] == ["powershell.exe", "-NoProfile", "-NonInteractive"]


def test_windows_runtime_status_and_stop_use_wmi_identity(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "win32")
    monkeypatch.setitem(sys.modules, "psutil", None)
    manifest = _python_service_manifest()
    _write_pid("default", _UNUSED_PID)
    pid_states = iter([True, True, False, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(pid_states))

    class Result:
        returncode = 0
        stdout = (
            '"C:\\Python\\python.exe" -m headroom.cli proxy --port 8787 '
            "--headroom-deployment-profile default --headroom-deployment-runtime python"
        )

    monkeypatch.setattr("headroom.install.runtime.run", lambda *a, **k: Result())
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.os.kill", lambda pid, sig: killed.append((pid, sig))
    )

    assert runtime_status(manifest) == "running"
    stop_runtime(manifest)
    assert killed == [(_UNUSED_PID, signal.SIGTERM)]
    assert _read_pid("default") is None


def test_windows_wmi_same_port_without_deployment_markers_is_unknown_and_safe(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "win32")
    monkeypatch.setitem(sys.modules, "psutil", None)
    manifest = _python_service_manifest()

    class Result:
        returncode = 0
        stdout = '"C:\\Python\\python.exe" -m headroom.cli proxy --port 8787'

    monkeypatch.setattr("headroom.install.runtime.run", lambda *a, **k: Result())
    _write_pid("default", _UNUSED_PID)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "headroom.install.runtime.os.kill",
        lambda *args: pytest.fail("unidentified same-port process must not be signaled"),
    )

    assert _process_identity(_UNUSED_PID, manifest) is None
    assert runtime_status(manifest) == "unknown"
    with pytest.raises(RuntimeError, match="identity unknown"):
        stop_runtime(manifest)
    assert _read_pid("default") == _UNUSED_PID


def test_process_identity_without_supported_metadata_is_unknown_and_safe(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr("headroom.install.runtime._read_proc_metadata", lambda pid: None)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr(
        "headroom.install.runtime.os.kill",
        lambda *args: pytest.fail("unknown identity must not be signaled"),
    )

    assert _process_identity(4321, manifest) is None
    assert runtime_status(manifest) == "unknown"
    with pytest.raises(RuntimeError, match="identity unknown"):
        stop_runtime(manifest)
    assert _read_pid("default") == 4321


def test_runtime_status_does_not_use_ready_probe_for_failed_identity(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, m: False)
    monkeypatch.setattr("headroom.install.runtime.probe_ready", lambda url: True)

    assert runtime_status(manifest) == "stopped"
    assert _read_pid("default") is None


def test_process_identity_rejects_current_pid(monkeypatch) -> None:
    monkeypatch.setattr("headroom.install.runtime.os.getpid", lambda: 4321)
    assert _process_identity(4321, _python_service_manifest()) is False


def test_darwin_task_preserves_popen_path(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "darwin")
    monkeypatch.setattr(
        "headroom.install.runtime.build_runtime_command", lambda manifest: ["headroom", "proxy"]
    )
    monkeypatch.setattr("headroom.install.runtime._runtime_env", lambda manifest: {"ENV": "1"})

    class FakeProc:
        pid = 8765

        def wait(self, timeout: int | None = None) -> int:
            return 0

    popen_calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda command, **kwargs: popen_calls.append((command, kwargs)) or FakeProc(),
    )
    monkeypatch.setattr(
        "headroom.install.runtime.os.execvpe",
        lambda *args: pytest.fail("Darwin task must preserve Popen"),
    )

    task_manifest = _python_service_manifest()
    task_manifest.preset = "persistent-task"
    task_manifest.supervisor_kind = "task"
    assert run_foreground(task_manifest) == 0
    assert popen_calls[0][0] == ["headroom", "proxy"]
    assert _read_pid("default") is None


def test_start_detached_agent_closes_parent_log_fd(monkeypatch, tmp_path: Path) -> None:
    """The parent must close its copy of the log file after Popen.

    The child inherits the descriptor, so leaving the parent's copy open
    leaks one fd per call and pins the log file open against rotation.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")

    captured: dict[str, object] = {}

    class FakeProc:
        pid = 999

    def fake_popen(command: list[str], **kwargs):
        captured["stdout"] = kwargs["stdout"]
        captured["stderr"] = kwargs["stderr"]
        return FakeProc()

    monkeypatch.setattr("headroom.install.runtime.subprocess.Popen", fake_popen)
    monkeypatch.setattr(
        "headroom.install.runtime._manager_can_create_scope", lambda *args, **kwargs: False
    )

    start_detached_agent("demo")

    log_handle = captured["stdout"]
    # Same handle is passed to both streams, and the parent closed it.
    assert captured["stderr"] is log_handle
    assert log_handle.closed is True


def test_start_detached_agent_escapes_caller_systemd_cgroup(monkeypatch, tmp_path: Path) -> None:
    """Under a systemd unit, spawn through ``systemd-run --user --scope``.

    ``start_new_session`` does not leave the caller's cgroup, so a oneshot
    caller's ``KillMode=control-group`` teardown kills the freshly started
    runner. A transient scope unit is outside that cgroup.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")

    commands: list[list[str]] = []

    class FakeProc:
        pid = 999

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda command, **kwargs: commands.append(command) or FakeProc(),
    )

    monkeypatch.setenv("INVOCATION_ID", "abc123")
    monkeypatch.setattr(
        "headroom.install.runtime.which_outside_cwd", lambda name: "/usr/bin/systemd-run"
    )
    monkeypatch.setattr("headroom.install.runtime._user_bus_reachable", lambda: True)
    monkeypatch.setattr(
        "headroom.install.runtime._manager_can_create_scope", lambda *args, **kwargs: True
    )
    start_detached_agent("demo")
    assert commands[0] == [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--collect",
        "--quiet",
        "--",
        "headroom",
        "install",
        "agent",
        "run",
        "--profile",
        "demo",
    ]

    # No systemd-run binary: plain spawn (detached as before).
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: None)
    start_detached_agent("demo")
    assert commands[1] == ["headroom", "install", "agent", "run", "--profile", "demo"]

    # Not invoked by a systemd unit: nothing to escape.
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    monkeypatch.setattr(
        "headroom.install.runtime.which_outside_cwd", lambda name: "/usr/bin/systemd-run"
    )
    start_detached_agent("demo")
    assert commands[2] == ["headroom", "install", "agent", "run", "--profile", "demo"]


def test_start_detached_agent_skips_scope_when_no_manager_is_reachable(
    monkeypatch, tmp_path: Path
) -> None:
    """No reachable manager means a plain spawn, not a dead ``systemd-run``.

    A system-level unit has ``INVOCATION_ID`` but no user bus; spawning
    ``systemd-run --user`` there exits before running Headroom and the caller
    then waits out its readiness budget for a runner that never starts.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    monkeypatch.setenv("INVOCATION_ID", "abc123")
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(
        "headroom.install.runtime.which_outside_cwd", lambda name: "/usr/bin/systemd-run"
    )

    commands: list[list[str]] = []

    class FakeProc:
        pid = 999

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda command, **kwargs: commands.append(command) or FakeProc(),
    )

    # Non-root system service: neither manager is usable.
    monkeypatch.setattr("headroom.install.runtime.os.geteuid", lambda: 1000, raising=False)
    start_detached_agent("demo")
    assert commands[0] == ["headroom", "install", "agent", "run", "--profile", "demo"]

    # Root system service: the system manager is reachable, so escape there.
    monkeypatch.setattr("headroom.install.runtime.os.geteuid", lambda: 0, raising=False)
    monkeypatch.setattr("headroom.install.runtime._system_bus_reachable", lambda: True)
    monkeypatch.setattr(
        "headroom.install.runtime._manager_can_create_scope", lambda *args, **kwargs: True
    )
    start_detached_agent("demo")
    assert commands[1] == [
        "/usr/bin/systemd-run",
        "--scope",
        "--collect",
        "--quiet",
        "--",
        "headroom",
        "install",
        "agent",
        "run",
        "--profile",
        "demo",
    ]


def test_unix_bus_paths_parses_dbus_address_options() -> None:
    """A D-Bus address is not a filename: parse its bounded path values."""
    from headroom.install.runtime import _unix_bus_paths

    assert _unix_bus_paths("unix:path=/run/user/1000/bus") == ["/run/user/1000/bus"]
    assert _unix_bus_paths("unix:path=/run/user/1000/bus,guid=abc123") == ["/run/user/1000/bus"]
    assert _unix_bus_paths("unix:path=/run/user/1000/%62us,guid=abc") == ["/run/user/1000/bus"]
    assert _unix_bus_paths("unix:path=/first;unix:path=/second") == ["/first", "/second"]
    assert _unix_bus_paths("tcp:host=localhost,port=1") == []
    assert _unix_bus_paths("") == []


def test_user_bus_reachable_ignores_non_unix_address(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-unix D-Bus address is not a verifiable user bus."""
    from headroom.install.runtime import _user_bus_reachable

    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "tcp:host=localhost,port=1")
    assert _user_bus_reachable() is False


@pytest.fixture
def short_socket_dir() -> Iterator[Path]:
    """A socket directory short enough for ``AF_UNIX`` on macOS.

    ``sockaddr_un.sun_path`` is 104 bytes on macOS and ``tmp_path`` under
    pytest is routinely longer than that, so the listener tests bind here.
    """
    base = "/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir()
    directory = Path(tempfile.mkdtemp(dir=base, prefix="hr"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _listen(path: Path) -> socket.socket:
    """Bind a listening ``AF_UNIX`` socket at ``path``, replacing any file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        path.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(path))
        server.listen(1)
    except OSError:
        server.close()
        raise
    return server


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires AF_UNIX")
def test_connect_unix_is_bounded_when_the_accept_queue_is_full(
    monkeypatch, short_socket_dir: Path
) -> None:
    """A listener that never accepts must not stall the probe forever.

    ``connect`` on a Unix socket whose accept queue is full blocks until the
    listener drains it, so the bound on the probe is only real if it survives a
    full queue. Fill the queue, then assert the probe gives up quickly instead
    of hanging before the readiness timeout even starts.
    """
    from headroom.install import runtime

    server = _listen(short_socket_dir / "saturated")
    monkeypatch.setattr(runtime, "_BUS_PROBE_TIMEOUT_SECONDS", 0.25)
    pending: list[socket.socket] = []
    try:
        # A backlog of 1, so two queued connects saturate it: the first may
        # complete, the second fills the queue and any further one blocks.
        for _ in range(8):
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(0.25)
            try:
                client.connect(str(short_socket_dir / "saturated"))
            except OSError:
                client.close()
                break
            pending.append(client)

        started = time.monotonic()
        with pytest.raises(OSError):
            runtime._connect_unix(str(short_socket_dir / "saturated"))
        assert time.monotonic() - started < 2.0
    finally:
        for client in pending:
            client.close()
        server.close()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires AF_UNIX")
def test_user_bus_reachable_needs_a_listening_socket(monkeypatch, short_socket_dir: Path) -> None:
    """Only a socket we can contact counts as a reachable user manager."""
    from headroom.install.runtime import _user_bus_reachable

    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_socket_dir))

    bus = short_socket_dir / "bus"

    # An ordinary file named ``bus`` is not a listening socket, and the
    # private manager socket does not exist either.
    bus.write_text("", encoding="utf-8")
    assert _user_bus_reachable() is False

    # The session bus socket counts.
    server = _listen(bus)
    try:
        assert _user_bus_reachable() is True
    finally:
        server.close()
        bus.unlink()

    # The private systemd manager socket counts on its own.
    private = short_socket_dir / "systemd" / "private"
    server = _listen(private)
    try:
        assert _user_bus_reachable() is True
    finally:
        server.close()
        private.unlink()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires AF_UNIX")
def test_user_bus_reachable_accepts_dbus_address_options(
    monkeypatch, short_socket_dir: Path
) -> None:
    """A reachable address still selects ``--user`` with options or escapes."""
    from headroom.install.runtime import _user_bus_reachable

    # Keep the runtime-dir probe out of the picture: this test is about
    # D-Bus address parsing, not about a bus file in XDG_RUNTIME_DIR.
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_socket_dir / "empty"))
    bus = short_socket_dir / "bus"
    server = _listen(bus)
    try:
        monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus},guid=abc123")
        assert _user_bus_reachable() is True

        escaped_dir = short_socket_dir / "esc"
        escaped = escaped_dir / "bus"
        server2 = _listen(escaped)
        try:
            monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={escaped_dir}/%62us")
            assert _user_bus_reachable() is True
        finally:
            server2.close()
    finally:
        server.close()


def test_user_bus_reachable_rejects_unreachable_address(
    monkeypatch: pytest.MonkeyPatch, short_socket_dir: Path
) -> None:
    """An address we cannot contact is not a reachable user manager."""
    from headroom.install.runtime import _user_bus_reachable

    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    missing = short_socket_dir / "absent"
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", f"unix:path={missing}")
    assert _user_bus_reachable() is False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell shim")
def test_start_detached_agent_really_runs_runner_through_scope_launcher(
    monkeypatch, tmp_path: Path
) -> None:
    """End-to-end spawn: no mocked ``Popen``, real fork/exec through the shim.

    A stand-in ``systemd-run`` runs here the way it does on a real host: it
    records its argv, then execs the runner with the caller's environment.
    Verifies the runner actually starts after the ``--`` separator and that
    the caller's env survives the scope launcher.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    monkeypatch.setenv("INVOCATION_ID", "abc123")

    capture = tmp_path / "argv.txt"
    out = tmp_path / "ran.txt"
    shim = tmp_path / "systemd-run"
    shim_text = [
        "#!/bin/sh",
        f'printf "%s\\n" "$@" > "{capture}"',
        'while [ "$1" != "--" ]; do shift; done',
        "shift",
        'exec "$@"',
        "",
    ]
    shim.write_text("\n".join(shim_text), encoding="utf-8")
    shim.chmod(0o755)

    monkeypatch.setenv("HR_OUT", str(out))
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: str(shim))
    monkeypatch.setattr("headroom.install.runtime._user_bus_reachable", lambda: True)
    monkeypatch.setattr(
        "headroom.install.runtime.resolve_headroom_command",
        lambda: [sys.executable, "-c", RUNNER_SCRIPT],
    )

    proc = start_detached_agent("demo")
    try:
        deadline = time.time() + 30
        while time.time() < deadline and not out.exists():
            time.sleep(0.05)
    finally:
        proc.wait(timeout=30)

    argv = capture.read_text(encoding="utf-8").splitlines()
    assert argv[:4] == ["--user", "--scope", "--collect", "--quiet"]
    assert argv[4] == "--"
    assert argv[5] == sys.executable
    assert out.read_text(encoding="utf-8") == "ran install agent run --profile demo"


def test_real_systemd_regression_does_not_import_the_implementation() -> None:
    """The live regression must fail on survival, not on a missing import.

    It runs against a pre-fix worktree via ``HEADROOM_SCOPE_PROOF_TARGET``, so it
    cannot reference helpers this change introduces: a pre-fix head would fail
    during collection and prove nothing about the cgroup escape.
    """
    import ast

    path = Path(__file__).with_name("test_runtime_systemd_scope_real.py")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    leaked = sorted(name for name in imported if name.split(".")[0] == "headroom")
    assert leaked == [], f"module-level headroom imports in {path.name}: {leaked}"


def test_start_detached_agent_closes_log_fd_when_popen_raises(monkeypatch, tmp_path: Path) -> None:
    """A Popen failure must not leak the just-opened log file handle."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")

    captured: dict[str, object] = {}

    def boom(command: list[str], **kwargs):
        captured["stdout"] = kwargs["stdout"]
        raise OSError("spawn failed")

    monkeypatch.setattr("headroom.install.runtime.subprocess.Popen", boom)

    with pytest.raises(OSError, match="spawn failed"):
        start_detached_agent("demo")

    assert captured["stdout"].closed is True


@pytest.mark.usefixtures("fake_docker")
def test_start_stop_wait_and_runtime_status_branches(monkeypatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.run",
        lambda command, **kwargs: (
            calls.append(command)
            or type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        ),
    )
    monkeypatch.setattr(
        "headroom.install.runtime.build_runtime_command",
        lambda manifest, **kwargs: [
            "docker",
            "run",
            "--rm",
            "--name",
            "demo",
            "-p",
            "127.0.0.1:8787:8787",
            "image",
        ],
    )
    manifest = DeploymentManifest(
        profile="default",
        preset=InstallPreset.PERSISTENT_DOCKER.value,
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
    )
    start_persistent_docker(manifest)
    assert calls == [
        [
            "docker",
            "inspect",
            "--type",
            "container",
            "--format",
            "{{json .Config.Env}}",
            "headroom-default",
        ],
        ["docker", "rm", "-f", "headroom-default"],
        [
            "docker",
            "run",
            "-d",
            "--restart",
            "unless-stopped",
            "--name",
            "headroom-default",
            "-p",
            "127.0.0.1:8787:8787",
            "image",
        ],
    ]

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    python_manifest = DeploymentManifest(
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
        health_url="http://127.0.0.1:8787/health",
    )
    _write_pid("default", 123)
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(
        "headroom.install.runtime.os.kill", lambda pid, sig: killed.append((pid, sig))
    )
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, manifest: True)
    pid_states = iter([True, False, False, True, False, False])
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(pid_states))
    stop_runtime(python_manifest)
    assert killed == [(123, signal.SIGTERM)]
    assert _read_pid("default") is None

    _write_pid("default", 124)
    monkeypatch.setattr(
        "headroom.install.runtime.os.kill",
        lambda pid, sig: (_ for _ in ()).throw(OSError("gone")),
    )
    stop_runtime(python_manifest)
    assert _read_pid("default") is None

    probe_results = iter([False, False, True])
    sleeps: list[int] = []
    monkeypatch.setattr("headroom.install.runtime.probe_ready", lambda url: next(probe_results))
    monkeypatch.setattr(
        "headroom.install.runtime.time.sleep", lambda seconds: sleeps.append(seconds)
    )
    assert wait_ready(python_manifest, timeout_seconds=3) is True
    assert sleeps == [1, 1]

    monkeypatch.setattr("headroom.install.runtime.probe_ready", lambda url: False)
    sleeps.clear()
    assert wait_ready(python_manifest, timeout_seconds=2) is False
    assert sleeps == [1, 1]

    class Result:
        def __init__(self, stdout: str = "") -> None:
            self.stdout = stdout

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.run",
        lambda command, **kwargs: Result(stdout=""),
    )
    assert runtime_status(manifest) == "stopped"
    assert runtime_status(python_manifest) == "stopped"

    _write_pid("default", 125)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: False)
    assert runtime_status(python_manifest) == "stopped"
    assert _read_pid("default") is None


@pytest.mark.parametrize(
    ("listed", "restarting", "alive"),
    [
        ("headroom-default\n", "", True),
        ("headroom-default\n", "headroom-default\n", False),
        ("headroom-default\n", "headroom-default-2\n", True),
        ("", "", False),
    ],
    ids=["up", "crash-loop", "other-container-crash-loop", "stopped"],
)
def test_runtime_alive_rejects_a_container_that_keeps_restarting(
    monkeypatch, listed, restarting, alive
) -> None:
    """`docker ps` lists a crash-looping container next to the healthy ones."""
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
    )
    calls: list[list[str]] = []
    monkeypatch.setattr("headroom.install.runtime._docker_command", lambda: "/custom/docker")
    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.run",
        lambda command, **kwargs: (
            calls.append(list(command))
            or types.SimpleNamespace(
                stdout=restarting if "status=restarting" in command else listed
            )
        ),
    )

    assert runtime_alive(manifest) is alive
    assert calls
    assert all(command[0] == "/custom/docker" for command in calls)


def test_stop_runtime_for_docker_stops_and_removes_container(monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr("headroom.install.runtime._docker_command", lambda: "docker")
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
    )

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.run",
        lambda command, **kwargs: (
            calls.append(command)
            or type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        ),
    )

    stop_runtime(manifest)

    assert calls == [
        ["docker", "stop", "headroom-default"],
        ["docker", "rm", "-f", "headroom-default"],
    ]


def test_stop_runtime_rejects_unknown_identity(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, current: None)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)

    with pytest.raises(RuntimeError, match="identity unknown"):
        stop_runtime(manifest)
    assert _read_pid("default") == 4321


def test_stop_runtime_rejects_malformed_pid_file(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    pid_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("not-a-pid", encoding="utf-8")

    with pytest.raises(RuntimeError, match="runner.pid is invalid"):
        stop_runtime(manifest)
    assert pid_file.exists()


def test_runtime_status_reports_unknown_for_malformed_pid_file(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    pid_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("not-a-pid", encoding="utf-8")

    assert runtime_status(manifest) == "unknown"
    assert pid_file.exists()


def test_stop_runtime_rejects_identity_change_before_clearing_pid(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    identities = iter([True, False])
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity", lambda pid, current: next(identities)
    )
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda pid, sig: None)

    with pytest.raises(RuntimeError, match="identity changed"):
        stop_runtime(manifest)
    assert _read_pid("default") == 4321


def test_stop_runtime_tolerates_transient_unknown_identity_during_exit(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    identities = iter([True, None, None])
    alive = iter([True, True, False])
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity", lambda pid, current: next(identities)
    )
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: next(alive))
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda pid, sig: None)
    monkeypatch.setattr("headroom.install.runtime.time.sleep", lambda seconds: None)

    stop_runtime(manifest)
    assert _read_pid("default") is None


def test_stop_runtime_keeps_pid_when_sigterm_does_not_stop_process(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, current: True)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime.os.kill", lambda pid, sig: None)
    monkeypatch.setattr("headroom.install.runtime.time.sleep", lambda seconds: None)

    with pytest.raises(RuntimeError, match="remained alive"):
        stop_runtime(manifest)
    assert _read_pid("default") == 4321


@pytest.mark.usefixtures("fake_docker")
def test_stop_runtime_surfaces_docker_stop_failure(monkeypatch) -> None:
    manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
    )

    class Result:
        returncode = 1
        stdout = ""
        stderr = "permission denied"

    monkeypatch.setattr("headroom.install.runtime.run", lambda *args, **kwargs: Result())

    with pytest.raises(RuntimeError, match="docker stop failed"):
        stop_runtime(manifest)


@pytest.mark.usefixtures("fake_docker")
def test_runtime_status_reads_container_and_pid_state(monkeypatch, tmp_path: Path) -> None:
    docker_manifest = DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
    )

    class Result:
        def __init__(self, stdout: str = "") -> None:
            self.stdout = stdout

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.run",
        lambda command, **kwargs: Result(stdout="headroom-default\n"),
    )
    assert runtime_status(docker_manifest) == "running"

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    pid_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("123", encoding="utf-8")
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, manifest: True)
    python_manifest = DeploymentManifest(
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
    assert runtime_status(python_manifest) == "running"


def _python_service_manifest() -> DeploymentManifest:
    return DeploymentManifest(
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


def test_runtime_status_reports_live_pid_without_terminating(monkeypatch, tmp_path: Path) -> None:
    """#1544: status on a live detached PID stays 'running' and never signals it."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    pid_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("25212", encoding="utf-8")

    def fail_kill(pid: int, sig: int) -> None:
        raise AssertionError(f"status must not signal the live proxy (pid={pid}, sig={sig})")

    monkeypatch.setattr("headroom.install.runtime.os.kill", fail_kill)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, manifest: True)

    assert runtime_status(_python_service_manifest()) == "running"
    assert pid_file.exists()  # status left the deployment untouched


def test_runtime_status_survives_winerror87_systemerror(monkeypatch, tmp_path: Path) -> None:
    """#1544: a WinError 87 SystemError from the liveness probe yields 'stopped', not a crash."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    pid_file = tmp_path / ".headroom" / "deploy" / "default" / "runner.pid"
    pid_file.parent.mkdir(parents=True)
    pid_file.write_text("25212", encoding="utf-8")

    # Force the psutil fast-path to bail so the os.kill fallback runs...
    fake_psutil = types.SimpleNamespace(
        pid_exists=lambda pid: (_ for _ in ()).throw(RuntimeError("no psutil"))
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    # ...where Windows surfaces WinError 87 as a SystemError, not an OSError.
    monkeypatch.setattr(
        "headroom._subprocess.os.kill",
        lambda pid, sig: (_ for _ in ()).throw(SystemError("WinError 87")),
    )

    assert runtime_status(_python_service_manifest()) == "stopped"


class TestRestartCurrentDeployment:
    """detect_current_deployment / restart_current_deployment (settings apply)."""

    def _clear_deployment_env(self, monkeypatch) -> None:
        monkeypatch.delenv("HEADROOM_DEPLOYMENT_PROFILE", raising=False)
        monkeypatch.delenv("HEADROOM_DEPLOYMENT_PRESET", raising=False)

    def test_foreground_when_no_deployment_env(self, monkeypatch) -> None:
        from headroom.install import runtime as rt

        self._clear_deployment_env(monkeypatch)
        popen_calls: list = []
        monkeypatch.setattr(rt.subprocess, "Popen", lambda *a, **k: popen_calls.append(a))

        manifest, mode = rt.detect_current_deployment()
        assert manifest is None
        assert mode == "foreground"

        result = rt.restart_current_deployment()
        assert result["restarted"] is False
        assert result["mode"] == "foreground"
        assert "instruction" in result
        assert popen_calls == []  # never restarts a foreground proxy

    def test_docker_returns_host_command_without_restarting(self, monkeypatch) -> None:
        from headroom.install import runtime as rt

        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "default")
        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PRESET", InstallPreset.PERSISTENT_DOCKER.value)
        monkeypatch.setattr(rt, "load_manifest", lambda profile: None)
        popen_calls: list = []
        monkeypatch.setattr(rt.subprocess, "Popen", lambda *a, **k: popen_calls.append(a))

        _manifest, mode = rt.detect_current_deployment()
        assert mode == "docker"

        result = rt.restart_current_deployment()
        assert result["restarted"] is False
        assert result["mode"] == "docker"
        assert result["command"] == "headroom install restart --profile default"
        assert popen_calls == []  # cannot run docker from inside the container

    def test_runtime_env_docker_returns_host_command_without_restarting(self, monkeypatch) -> None:
        from headroom.install import runtime as rt

        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "default")
        monkeypatch.setenv("HEADROOM_DEPLOYMENT_RUNTIME", "docker")
        monkeypatch.delenv("HEADROOM_DEPLOYMENT_PRESET", raising=False)
        monkeypatch.setattr(rt, "load_manifest", lambda profile: None)

        _manifest, mode = rt.detect_current_deployment()
        assert mode == "docker"

    def test_task_mode_detected_and_not_restarted(self, monkeypatch) -> None:
        """A persistent-task deployment must not be told it's a self-restartable 'service'.

        ``headroom install start/stop/restart`` all reject SupervisorKind.TASK
        deployments (see cli/install.py:_reject_task_lifecycle); a detached
        ``headroom install restart`` against a task manifest would previously
        fail silently (stdout/stderr to DEVNULL) after the API had already
        returned ``{"restarted": true}``.
        """
        from headroom.install import runtime as rt

        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "default")
        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PRESET", "persistent-task")
        stub = types.SimpleNamespace(profile="default", supervisor_kind="task")
        monkeypatch.setattr(rt, "load_manifest", lambda profile: stub)
        popen_calls: list = []
        monkeypatch.setattr(rt.subprocess, "Popen", lambda *a, **k: popen_calls.append(a))

        _manifest, mode = rt.detect_current_deployment()
        assert mode == "task"

        result = rt.restart_current_deployment()
        assert result["restarted"] is False
        assert result["mode"] == "task"
        assert "instruction" in result
        assert popen_calls == []  # never spawns `headroom install restart` for task deployments

    def test_service_spawns_detached_restart(self, monkeypatch) -> None:
        from headroom.install import runtime as rt

        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PROFILE", "default")
        monkeypatch.setenv("HEADROOM_DEPLOYMENT_PRESET", "persistent-service")
        stub = types.SimpleNamespace(profile="default", supervisor_kind="service")
        monkeypatch.setattr(rt, "load_manifest", lambda profile: stub)
        recorded: dict = {}

        def fake_popen(command, **kwargs):
            recorded["command"] = command
            recorded["kwargs"] = kwargs
            return object()

        monkeypatch.setattr(rt.subprocess, "Popen", fake_popen)

        _manifest, mode = rt.detect_current_deployment()
        assert mode == "service"

        result = rt.restart_current_deployment()
        assert result["restarted"] is True
        assert result["mode"] == "service"
        assert recorded["command"][-4:] == ["install", "restart", "--profile", "default"]


def test_stop_runtime_clears_pid_of_dead_process(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    _write_pid("default", 4321)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: False)
    monkeypatch.setattr(
        "headroom.install.runtime._process_identity",
        lambda pid, current: pytest.fail("a dead PID has no identity to check"),
    )

    stop_runtime(manifest)
    assert _read_pid("default") is None


def test_start_detached_agent_spawns_directly_when_the_manager_refuses_a_scope(
    monkeypatch, tmp_path: Path
) -> None:
    """A reachable manager that cannot create a scope must not be used.

    A socket answers for more than scope creation (a ``--user`` bus with no
    user manager, a systemd without cgroup delegation, a read-only manager).
    ``systemd-run`` then exits before starting the runner and the caller waits
    for a readiness that never comes, so an unusable manager falls back to the
    direct spawn instead of being trusted because its socket accepted a connect.
    """
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    monkeypatch.setenv("INVOCATION_ID", "abc123")
    monkeypatch.setattr(
        "headroom.install.runtime.which_outside_cwd", lambda name: "/usr/bin/systemd-run"
    )
    monkeypatch.setattr("headroom.install.runtime._user_bus_reachable", lambda: True)
    monkeypatch.setattr("headroom.install.runtime._system_bus_reachable", lambda: True)

    probed: list[bool] = []

    def refusing_probe(systemd_run: str, *, user: bool) -> bool:
        probed.append(user)
        return False

    monkeypatch.setattr("headroom.install.runtime._manager_can_create_scope", refusing_probe)

    commands: list[list[str]] = []

    class FakeProc:
        pid = 999

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.Popen",
        lambda command, **kwargs: commands.append(command) or FakeProc(),
    )

    start_detached_agent("demo")

    direct = ["headroom", "install", "agent", "run", "--profile", "demo"]
    assert commands == [direct]
    # Both managers were asked before giving up on escaping the cgroup.
    assert probed == [True, False]


def test_manager_can_create_scope_reports_the_probe_exit_status(monkeypatch) -> None:
    """The probe is the manager's own verdict: exit 0 means a scope was made."""
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("headroom.install.runtime.subprocess.run", fake_run)

    from headroom.install.runtime import _manager_can_create_scope

    assert _manager_can_create_scope("/usr/bin/systemd-run", user=True) is True
    assert calls[0][:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
    assert calls[0][-4:] == [sys.executable, "-P", "-c", ""]

    monkeypatch.setattr(
        "headroom.install.runtime.subprocess.run",
        lambda command, **kwargs: types.SimpleNamespace(returncode=1),
    )
    assert _manager_can_create_scope("/usr/bin/systemd-run", user=False) is False

    def exploding_run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 5.0)

    monkeypatch.setattr("headroom.install.runtime.subprocess.run", exploding_run)
    assert _manager_can_create_scope("/usr/bin/systemd-run", user=True) is False


def _docker_only_manifest() -> DeploymentManifest:
    return DeploymentManifest(
        profile="default",
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=8787,
        host="127.0.0.1",
        backend="anthropic",
        container_name="headroom-default",
        image="ghcr.io/headroomlabs-ai/headroom:latest",
        proxy_args=["--host", "127.0.0.1", "--port", "8787"],
    )


def test_docker_command_missing_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: None)
    from headroom.install.runtime import _docker_command

    with pytest.raises(FileNotFoundError, match="docker"):
        _docker_command()


def test_build_runtime_command_missing_docker_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: None)
    with pytest.raises(FileNotFoundError, match="docker"):
        build_runtime_command(_docker_only_manifest())


def test_runtime_status_missing_docker_is_unknown(monkeypatch) -> None:
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: None)
    assert runtime_status(_docker_only_manifest()) == "unknown"


def test_stop_runtime_missing_docker_raises(monkeypatch) -> None:
    monkeypatch.setattr("headroom.install.runtime.which_outside_cwd", lambda name: None)
    with pytest.raises(FileNotFoundError, match="docker"):
        stop_runtime(_docker_only_manifest())


def test_start_detached_agent_sanitizes_pythonpath(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("headroom.install.runtime.resolve_headroom_command", lambda: ["headroom"])
    monkeypatch.setattr("headroom.install.runtime.sys.platform", "linux")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([".", "relative", "/opt/worktree"]))
    monkeypatch.setattr("headroom.install.runtime._escape_caller_cgroup", lambda command: command)
    captured: dict[str, dict[str, str]] = {}

    class FakeProc:
        pid = 999

    def fake_popen(command, **kwargs):
        captured["env"] = kwargs["env"]
        return FakeProc()

    monkeypatch.setattr("headroom.install.runtime.subprocess.Popen", fake_popen)

    start_detached_agent("demo")

    assert captured["env"]["PYTHONPATH"] == "/opt/worktree"


@pytest.mark.parametrize("recorded_pid", [None, _UNUSED_PID, "not-a-pid"])
def test_stop_kills_answering_proxy_that_runner_pid_does_not_name(
    monkeypatch, tmp_path: Path, recorded_pid: int | str | None
) -> None:
    # A lost or stale runner.pid made stop report success while the proxy kept
    # the port, so `deploy` over a running install could never replace it.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    manifest = _python_service_manifest()
    if recorded_pid is not None:
        _write_pid("default", recorded_pid)
    alive = {4242}
    urls: list[str] = []

    def health(url: str, **kwargs) -> dict:
        urls.append(url)
        return {"deployment": {"profile": "default"}, "config": {"pid": 4242}}

    monkeypatch.setattr("headroom.install.runtime.probe_json", health)
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: pid in alive)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, m: True)
    monkeypatch.setattr("headroom.install.runtime._is_windows", lambda: True)
    commands: list[list[str]] = []

    def fake_run(command, **kwargs):
        commands.append(command)
        alive.clear()

    monkeypatch.setattr("headroom.install.runtime.run", fake_run)

    stop_runtime(manifest)

    assert not alive
    assert commands[0][1:] == ["/F", "/T", "/PID", "4242"]
    assert urls[0].endswith("/health")


@pytest.mark.parametrize(
    ("profile", "identity"), [("other", True), ("default", False), ("default", None)]
)
def test_stop_leaves_unverified_answering_process_alone(
    monkeypatch, tmp_path: Path, profile: str, identity: bool | None
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        "headroom.install.runtime.probe_json",
        lambda url, **kwargs: {"deployment": {"profile": profile}, "config": {"pid": 4242}},
    )
    monkeypatch.setattr("headroom.install.runtime.pid_alive", lambda pid: True)
    monkeypatch.setattr("headroom.install.runtime._process_identity", lambda pid, m: identity)

    def forbidden(*args, **kwargs):
        raise AssertionError("must not signal an unverified process")

    monkeypatch.setattr("headroom.install.runtime.os.kill", forbidden)
    monkeypatch.setattr("headroom.install.runtime.run", forbidden)

    stop_runtime(_python_service_manifest())
