"""In-memory Docker fake for persistent-deployment lifecycle tests."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from headroom.install.models import DeploymentManifest


class FakeDocker:
    """Minimal Docker CLI behaviour backed by a dict of containers."""

    def __init__(self) -> None:
        self.containers: dict[str, dict] = {}
        self.calls: list[list[str]] = []

    def _result(self, argv, returncode=0, stdout="", stderr=""):
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

    def run(self, argv, **kwargs):
        argv = list(argv)
        self.calls.append(argv)
        if not argv or argv[0] != "docker":
            raise FileNotFoundError(argv[0] if argv else "")
        command = argv[1]
        if command == "inspect" and "--type" in argv:
            name = argv[-1]
            container = self.containers.get(name)
            if container is None:
                return self._result(argv, 1, "", f"Error: No such object: {name}")
            env = [f"{key}={value}" for key, value in container["env"].items()]
            return self._result(argv, 0, json.dumps(env))
        if command == "pull":
            return self._result(argv, 0)
        if command == "ps":
            stdout = "\n".join(
                name for name, container in self.containers.items() if container["running"]
            )
            return self._result(argv, 0, stdout)
        if command == "stop":
            name = argv[-1]
            if name in self.containers:
                self.containers[name]["running"] = False
            return self._result(argv, 0)
        if command == "rm":
            self.containers.pop(argv[-1], None)
            return self._result(argv, 0)
        if command == "run":
            proc_env = dict(kwargs.get("env") or os.environ)
            env: dict[str, str] = {}
            name = None
            for index, arg in enumerate(argv):
                if arg == "--name":
                    name = argv[index + 1]
                elif arg == "--env":
                    spec = argv[index + 1]
                    if "=" in spec:
                        key, value = spec.split("=", 1)
                        env[key] = value
                    elif spec in proc_env:
                        env[spec] = proc_env[spec]
            if name is None:
                return self._result(argv, 125, "", "docker run missing --name")
            self.containers[name] = {"env": env, "running": True}
            return self._result(argv, 0)
        return self._result(argv, 0)


def install_fake_docker(monkeypatch, tmp_path: Path) -> FakeDocker:
    """Route Docker CLI calls to an in-memory FakeDocker; stub HTTP probes."""

    fake = FakeDocker()
    monkeypatch.setattr("headroom.install.runtime.run", fake.run)
    monkeypatch.setattr("headroom.install.runtime.subprocess.run", fake.run)
    # Resolve docker without a host install; FakeDocker matches on the bare name.
    for module in ("headroom.install.runtime", "headroom.cli.install", "headroom.cli.update"):
        monkeypatch.setattr(f"{module}.which_outside_cwd", lambda name: Path("docker"))
    monkeypatch.setattr("headroom.cli.install.probe_ready", lambda url: False)
    monkeypatch.setattr(
        "headroom.cli.install.wait_ready", lambda manifest, timeout_seconds=45, **kwargs: True
    )
    monkeypatch.setattr("headroom.cli.install.wait_stopped", lambda manifest: True)
    monkeypatch.setenv("HEADROOM_CONTAINER_RUNTIME", "docker")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return fake


def docker_manifest(
    *, profile: str = "default", port: int = 8787, container_name: str | None = None, **kwargs
) -> DeploymentManifest:
    base_env = kwargs.pop("base_env", {"HEADROOM_BACKEND": "anthropic", "HEADROOM_PORT": str(port)})
    return DeploymentManifest(
        profile=profile,
        preset="persistent-docker",
        runtime_kind="docker",
        supervisor_kind="none",
        scope="user",
        provider_mode="manual",
        targets=[],
        port=port,
        host="127.0.0.1",
        backend="anthropic",
        container_name=container_name or f"headroom-{profile}",
        health_url=f"http://127.0.0.1:{port}/readyz",
        base_env=base_env,
        proxy_args=["--host", "127.0.0.1", "--port", str(port)],
        **kwargs,
    )
