"""Runtime helpers for persistent deployments."""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote

from headroom._subprocess import pid_alive, python_child_env, run
from headroom.binaries import which_outside_cwd

from ..proxy.bind_policy import OPEN_BIND_ACK_ENV
from .health import probe_json, probe_ready
from .models import DeploymentManifest, InstallPreset, RuntimeKind, SupervisorKind
from .paths import log_path, pid_path, profile_root
from .state import load_manifest

_STOP_POLL_ATTEMPTS = 30
_STOP_POLL_DELAY = 0.1

# Seconds each D-Bus socket connect may block. Kept small: the probe runs
# inline before the readiness timeout, so a hung connect must fail fast and
# let the caller fall back to a plain detached spawn.
_BUS_PROBE_TIMEOUT_SECONDS = 1.0
# One throwaway ``systemd-run --scope`` costs a manager round trip; bound it so
# a wedged manager cannot hold up `headroom install start`.
_SCOPE_PROBE_TIMEOUT_SECONDS = 5.0

# Inside the container the proxy must listen on every interface so the
# host-side published port (127.0.0.1:<port>) can reach it. The proxy refuses
# a non-loopback bind with no HEADROOM_PROXY_TOKEN unless it is acknowledged;
# this launcher always publishes on 127.0.0.1, so it acknowledges (see
# build_runtime_command). A token in the host env still flows through the
# HEADROOM_ passthrough and takes precedence over the acknowledgement.
CONTAINER_BIND_HOST = "0.0.0.0"  # noqa: S104 — container-internal bind, published only on 127.0.0.1
# proxy_args always starts with the host flag/value pair (see planner.py); we
# drop it and substitute CONTAINER_BIND_HOST for the in-container bind.
_PROXY_ARGS_HOST_PAIR_LEN = 2

PASSTHROUGH_ENV_PREFIXES = (
    "HEADROOM_",
    "ANTHROPIC_",
    "OPENAI_",
    "GEMINI_",
    "AWS_",
    "AZURE_",
    "VERTEX_",
    "GOOGLE_",
    "GOOGLE_CLOUD_",
    "MISTRAL_",
    "GROQ_",
    "OPENROUTER_",
    "XAI_",
    "TOGETHER_",
    "COHERE_",
    "OLLAMA_",
    "LITELLM_",
    "OTEL_",
    "QDRANT_",
    "NEO4J_",
    "LANGSMITH_",
)


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def _container_runtime_is_podman() -> bool:
    """Best-effort: is the ``docker`` command actually Podman?

    Rootless Podman maps the host user to container UID 0, so the
    ``--user <host-uid>:<host-gid>`` flag that is correct for Docker instead
    selects a subordinate UID that owns none of the bind-mounted host
    directories, and every write into ``~/.headroom`` fails (#2804). Detect the
    common ``docker -> podman`` shim (e.g. NixOS
    ``/run/current-system/sw/bin/docker -> podman``) by resolving the binary and
    checking its real name. ``HEADROOM_CONTAINER_RUNTIME`` (``podman`` / ``docker``)
    is an explicit override for setups the symlink heuristic cannot see, such as a
    wrapper script. No subprocess is spawned.
    """
    override = os.environ.get("HEADROOM_CONTAINER_RUNTIME", "").strip().lower()
    if override:
        return override == "podman"
    found = which_outside_cwd("docker")
    if not found:
        return False
    resolved = str(found)
    try:
        real = os.path.realpath(resolved)
    except OSError:
        real = resolved
    return "podman" in os.path.basename(real).lower()


def _docker_command() -> str:
    """Resolve the docker CLI outside the cwd; fail closed when absent."""
    found = which_outside_cwd("docker")
    if found is None:
        raise FileNotFoundError("docker was not found on PATH outside the current directory")
    return str(found)


def _deployment_env(manifest: DeploymentManifest) -> dict[str, str]:
    return {
        "HEADROOM_DEPLOYMENT_PROFILE": manifest.profile,
        "HEADROOM_DEPLOYMENT_PRESET": manifest.preset,
        "HEADROOM_DEPLOYMENT_RUNTIME": manifest.runtime_kind,
        "HEADROOM_DEPLOYMENT_SUPERVISOR": manifest.supervisor_kind,
        "HEADROOM_DEPLOYMENT_SCOPE": manifest.scope,
    }


def resolve_headroom_command() -> list[str]:
    """Resolve the most reliable command to invoke headroom.

    Only an absolute PATH hit outside the caller's working directory is
    trusted, so a repo-planted ``headroom`` executable can never be persisted
    into hooks, MCP specs, or supervisor scripts.
    """

    headroom_bin = which_outside_cwd("headroom")
    if headroom_bin:
        return [str(headroom_bin)]
    # -P: never import a `headroom/` folder from the caller's working directory.
    return [sys.executable, "-P", "-m", "headroom.cli"]


def _runtime_env(manifest: DeploymentManifest) -> dict[str, str]:
    env = python_child_env()
    env.update(manifest.base_env)
    env.update(_deployment_env(manifest))
    return env


def _ensure_host_dirs() -> None:
    for subdir in (
        ".headroom",
        ".claude",
        ".codex",
        ".gemini",
        ".config/opencode",
        ".config/litellm",
    ):
        (Path.home() / subdir).mkdir(parents=True, exist_ok=True)


def _mount_source(home: str, subdir: str) -> str:
    if _is_windows():
        return f"{home}\\{subdir}"
    return f"{home}/{subdir}"


def build_runtime_command(
    manifest: DeploymentManifest, *, preserved_env: Mapping[str, str] | None = None
) -> list[str]:
    """Build the raw foreground command that runs the proxy."""

    if manifest.runtime_kind == RuntimeKind.PYTHON.value:
        return [sys.executable, "-P", "-m", "headroom.cli", "proxy", *manifest.proxy_args]

    _ensure_host_dirs()
    home = str(Path.home())
    container_home = "/tmp/headroom-home"
    command = [
        _docker_command(),
        "run",
        "--rm",
        "--name",
        manifest.container_name,
        "-p",
        f"127.0.0.1:{manifest.port}:{manifest.port}",
        # Loopback-only publication is what makes the in-container 0.0.0.0
        # bind acceptable without a token; say so explicitly to the proxy.
        "--env",
        f"{OPEN_BIND_ACK_ENV}=1",
        "--workdir",
        container_home,
        "--env",
        f"HOME={container_home}",
        # Docker creates the parent of every bind mount as root:root when it is
        # absent from the image, so $HOME itself is NOT writable by the
        # --user <host-uid> process (issue #4207). Anything that writes under
        # $HOME outside the mounts then fails, which is what breaks the
        # HuggingFace download of the Kompress model. Point the HuggingFace and
        # XDG caches at the bind-mounted workspace instead: that directory
        # belongs to the host user the container runs as, so it is writable,
        # and it survives `docker rm` of the container.
        "--env",
        f"HF_HOME={container_home}/.headroom/cache/huggingface",
        "--env",
        f"XDG_CACHE_HOME={container_home}/.headroom/cache",
        "--env",
        "PYTHONUNBUFFERED=1",
        # Canonical Headroom filesystem contract (issue #175).
        "--env",
        f"HEADROOM_WORKSPACE_DIR={container_home}/.headroom",
        "--env",
        f"HEADROOM_CONFIG_DIR={container_home}/.headroom/config",
        "--volume",
        f"{_mount_source(home, '.headroom')}:{container_home}/.headroom",
        "--volume",
        f"{_mount_source(home, '.claude')}:{container_home}/.claude",
        "--volume",
        f"{_mount_source(home, '.codex')}:{container_home}/.codex",
        "--volume",
        f"{_mount_source(home, '.gemini')}:{container_home}/.gemini",
        "--volume",
        f"{_mount_source(home, '.config/opencode')}:{container_home}/.config/opencode",
        "--volume",
        f"{_mount_source(home, '.config/litellm')}:{container_home}/.config/litellm",
    ]
    docker_gpus = manifest.base_env.get("HEADROOM_DOCKER_GPUS", "").strip()
    if docker_gpus:
        command.extend(["--gpus", docker_gpus])
    if not _is_windows():
        podman = _container_runtime_is_podman()
        if podman:
            # keep-id maps the host UID/GID to the same IDs in the container;
            # --user alone would select subordinate host IDs (#2804). Also set
            # the process user below: Podman versions such as 5.4.2 otherwise
            # honor USER root from the image, creating files as a subordinate
            # host UID even with keep-id (#3569). Docker already maps IDs 1:1.
            command.append("--userns=keep-id")
        # macOS Podman runs remotely in a VM whose user IDs may differ from
        # the client's; retain its existing keep-id-only behavior.
        if not podman or sys.platform.startswith("linux"):
            getuid = getattr(os, "getuid", None)
            getgid = getattr(os, "getgid", None)
            if callable(getuid) and callable(getgid):
                command.extend(["--user", f"{getuid()}:{getgid()}"])
    runtime_env = {**manifest.base_env, **_deployment_env(manifest)}
    for name, value in runtime_env.items():
        command.extend(["--env", f"{name}={value}"])
    for name in sorted(os.environ):
        # Skip any name the manifest already pinned above: Docker resolves
        # duplicate `--env` last-wins, so a bare `--env HEADROOM_BACKEND`
        # passthrough (which reads the host process env at
        # `start_persistent_docker` time) would silently override the manifest's
        # `--env HEADROOM_BACKEND=<value>`, diverging the container from its
        # deployment config.
        if name.startswith(PASSTHROUGH_ENV_PREFIXES) and name not in runtime_env:
            command.extend(["--env", name])
    # Env preserved from the previous container (see start_persistent_docker):
    # bare `--env NAME` reads the value from the docker run subprocess env, so
    # secrets never land in argv. Append before the image, never by position.
    explicit_env = {
        *runtime_env,
        OPEN_BIND_ACK_ENV,
        "HOME",
        "HF_HOME",
        "XDG_CACHE_HOME",
        "PYTHONUNBUFFERED",
        "HEADROOM_WORKSPACE_DIR",
        "HEADROOM_CONFIG_DIR",
    }
    for name in sorted(preserved_env or ()):
        if name not in explicit_env and name not in os.environ:
            command.extend(["--env", name])
    # The image ENTRYPOINT already runs `headroom proxy` (see Dockerfile), so
    # the args appended after the image name are only the proxy flags — never
    # `headroom proxy` again, or Docker would run `headroom proxy headroom
    # proxy ...` and Click aborts on the extra arguments (issue #833).
    command.extend(
        [
            manifest.image,
            "--host",
            CONTAINER_BIND_HOST,
            *manifest.proxy_args[_PROXY_ARGS_HOST_PAIR_LEN:],
        ]
    )
    return command


def runtime_ownership(manifest: DeploymentManifest) -> str:
    """Classify the owner that must launch and supervise this runtime."""

    runtime_kind = getattr(manifest, "runtime_kind", None)
    if (
        runtime_kind == RuntimeKind.DOCKER.value
        or manifest.preset == InstallPreset.PERSISTENT_DOCKER.value
    ):
        return "docker-supervisor"
    if (
        sys.platform == "darwin"
        and manifest.preset == InstallPreset.PERSISTENT_SERVICE.value
        and manifest.runtime_kind == RuntimeKind.PYTHON.value
        and manifest.supervisor_kind == SupervisorKind.SERVICE.value
    ):
        return "launchd-exec"
    return "popen"


def _write_pid(profile: str, pid: int) -> None:
    path = pid_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(pid))


def _read_pid(profile: str) -> int | None:
    path = pid_path(profile)
    if not path.exists():
        return None
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_proc_metadata(pid: int) -> tuple[list[str], dict[str, str]] | None:
    """Read process identity without requiring the optional psutil package."""

    if Path(f"/proc/{pid}/cmdline").exists():
        try:
            cmdline = [
                part.decode(errors="replace")
                for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if part
            ]
            environ = {
                part.split(b"=", 1)[0].decode(errors="replace"): part.split(b"=", 1)[1].decode(
                    errors="replace"
                )
                for part in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
                if b"=" in part
            }
            return cmdline, environ
        except (OSError, ValueError):
            return None

    if _is_windows():
        # WMI is part of Windows and exposes the full command line without
        # requiring psutil. Environment blocks are not exposed reliably, so
        # the command-line identity is checked together with the PID file.
        try:
            result = run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}').CommandLine",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        raw = result.stdout.strip()
        if result.returncode != 0 or not raw:
            return None
        try:
            return shlex.split(raw, posix=False), {}
        except ValueError:
            return None

    # macOS does not expose /proc by default. `ps -wwE` is the supported
    # system interface that returns the complete command and inherited env.
    if sys.platform != "darwin":
        return None
    try:
        result = run(
            ["ps", "-wwE", "-p", str(pid), "-o", "command="],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    raw = result.stdout.strip()
    if result.returncode != 0 or not raw:
        return None
    try:
        fields = shlex.split(raw)
    except ValueError:
        return None
    environ = {}
    for field in fields:
        if field.startswith("HEADROOM_") and "=" in field:
            name, value = field.split("=", 1)
            environ[name] = value
    return fields, environ


def _proxy_command_matches(cmdline: list[str], manifest: DeploymentManifest) -> bool:
    """Require the real Headroom proxy argv shape and configured port."""
    shape = any(
        cmdline[index : index + 3] == ["-m", "headroom.cli", "proxy"]
        or cmdline[index : index + 2] == ["headroom", "proxy"]
        for index in range(len(cmdline))
    )
    if not shape:
        return False
    for index, value in enumerate(cmdline):
        if value == "--port" and index + 1 < len(cmdline):
            return cmdline[index + 1] == str(manifest.port)
        if value.startswith("--port="):
            return value.split("=", 1)[1] == str(manifest.port)
    return False


def _proxy_deployment_markers_match(cmdline: list[str], manifest: DeploymentManifest) -> bool:
    """Match the deployment identity embedded in supervisor-launched argv."""
    markers = {
        "--headroom-deployment-profile": manifest.profile,
        "--headroom-deployment-runtime": manifest.runtime_kind,
    }
    for name, expected in markers.items():
        if not any(
            cmdline[index : index + 2] == [name, str(expected)] or value == f"{name}={expected}"
            for index, value in enumerate(cmdline)
        ):
            return False
    return True


def _process_identity(pid: int, manifest: DeploymentManifest) -> bool | None:
    """Return whether a PID matches, or ``None`` when identity is unavailable."""
    if pid == os.getpid():
        return False
    try:
        import psutil  # type: ignore[import-untyped]  # optional dependency

        process = psutil.Process(pid)
        cmdline = process.cmdline()
        environ = process.environ()
    except Exception:
        metadata = _read_proc_metadata(pid)
        if metadata is None:
            return None
        cmdline, environ = metadata
    if not _proxy_command_matches(cmdline, manifest):
        return False
    if _is_windows() and not environ:
        if not _proxy_deployment_markers_match(cmdline, manifest):
            return None
        return True
    return bool(
        environ.get("HEADROOM_DEPLOYMENT_PROFILE") == manifest.profile
        and environ.get("HEADROOM_DEPLOYMENT_RUNTIME") == manifest.runtime_kind
    )


def _process_is_exiting(pid: int) -> bool:
    """Return whether a process is exiting or already a zombie.

    In that window the process image is torn down before the PID is reaped,
    so the argv the identity check matches on is gone: ``ps`` reports a
    placeholder such as ``(python3.13)`` or ``<defunct>`` instead, and psutil
    raises ``ZombieProcess`` for the command line. The process is stopping,
    not replaced by a different one (#4891).
    """
    try:
        import psutil  # type: ignore[import-untyped]  # optional dependency

        # Early return ONLY on a positive zombie match: a non-zombie psutil
        # status must not short-circuit the native probes below — on macOS
        # an exiting process reports ps state ``?E`` while psutil still sees
        # it as running, and that is exactly the #4891 window.
        if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            return True
    except Exception:
        pass
    proc_stat = Path(f"/proc/{pid}/stat")
    if proc_stat.exists():
        try:
            state = proc_stat.read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
        except (OSError, IndexError):
            return False
        return state in {"Z", "X"}
    if sys.platform == "darwin":
        try:
            result = run(
                ["ps", "-p", str(pid), "-o", "stat="],
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        state = result.stdout.strip()
        return result.returncode == 0 and ("Z" in state or "E" in state)
    return False


def _clear_pid(profile: str, *, expected_pid: int | None = None) -> None:
    path = pid_path(profile)
    if expected_pid is not None and _read_pid(profile) != expected_pid:
        return
    if path.exists():
        path.unlink()


@contextmanager
def acquire_runtime_start_lock(profile: str) -> Iterator[bool]:
    """Try to hold the profile-local runtime start lock."""

    path = profile_root(profile) / "runner.start.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8", errors="replace") as lock_file:
        acquired = False
        if _is_windows():
            import msvcrt

            lock_file.seek(0)
            msvcrt_any = cast(Any, msvcrt)
            try:
                msvcrt_any.locking(lock_file.fileno(), msvcrt_any.LK_NBLCK, 1)
                acquired = True
            except OSError:
                yield False
                return
        else:
            import fcntl

            try:
                fcntl_any = cast(Any, fcntl)
                fcntl_any.flock(lock_file.fileno(), fcntl_any.LOCK_EX | fcntl_any.LOCK_NB)
                acquired = True
            except BlockingIOError:
                yield False
                return
        try:
            lock_file.seek(0)
            lock_file.truncate()
            lock_file.write(str(os.getpid()))
            lock_file.flush()
            yield True
        finally:
            if acquired:
                if _is_windows():
                    import msvcrt

                    lock_file.seek(0)
                    msvcrt_any = cast(Any, msvcrt)
                    try:
                        msvcrt_any.locking(lock_file.fileno(), msvcrt_any.LK_UNLCK, 1)
                    except OSError:
                        pass
                else:
                    import fcntl

                    fcntl_any = cast(Any, fcntl)
                    fcntl_any.flock(lock_file.fileno(), fcntl_any.LOCK_UN)


def run_foreground(manifest: DeploymentManifest) -> int:
    """Run the raw runtime command in the foreground."""

    if runtime_ownership(manifest) == "docker-supervisor":
        raise RuntimeError(
            "Docker deployments must be started by the Docker supervisor, not run_foreground"
        )
    command = build_runtime_command(manifest)
    env = _runtime_env(manifest)
    log_file_path = log_path(manifest.profile)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_file_path, "a", encoding="utf-8", errors="replace") as log_file:
        if runtime_ownership(manifest) == "launchd-exec":
            _write_pid(manifest.profile, os.getpid())
            try:
                os.dup2(log_file.fileno(), 1)
                os.dup2(log_file.fileno(), 2)
                os.execvpe(command[0], command, env)
            except BaseException:
                _clear_pid(manifest.profile, expected_pid=os.getpid())
                raise

        proc = subprocess.Popen(command, env=env, stdout=log_file, stderr=log_file)
        _write_pid(manifest.profile, proc.pid)

        def _cleanup(signum: int | None = None, frame: Any = None) -> None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

        signal.signal(signal.SIGINT, _cleanup)
        signal.signal(signal.SIGTERM, _cleanup)
        try:
            return proc.wait()
        finally:
            _clear_pid(manifest.profile, expected_pid=proc.pid)


def _connect_unix(path: str) -> None:
    """Connect to a Unix socket path, raising OSError if it is unreachable.

    The connect is bounded so a socket whose accept queue is full (the
    connect would block indefinitely) cannot stall the probe before the
    readiness timeout starts.
    """
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        # Without AF_UNIX we cannot verify any socket, so treat it as
        # unreachable rather than silently claiming success.
        raise OSError("AF_UNIX is unavailable; socket reachability cannot be probed")
    with socket.socket(af_unix, socket.SOCK_STREAM) as sock:
        sock.settimeout(_BUS_PROBE_TIMEOUT_SECONDS)
        sock.connect(path)


def _unix_bus_paths(address: str) -> list[str]:
    """Extract bounded Unix paths from a D-Bus address.

    D-Bus addresses are comma-separated key=value fields; ``unix:path`` may be
    percent-encoded and may carry options such as ``guid``. Multiple addresses
    are separated by semicolons and tried in order.
    """
    paths: list[str] = []
    for candidate in address.split(";"):
        fields = candidate.split(",")
        if not fields[0].startswith("unix:path="):
            continue
        path = unquote(fields[0].removeprefix("unix:path="))
        if path:
            paths.append(path)
    return paths[:4]


def _connect_bus(address: str) -> None:
    """Probe the D-Bus address with bounded AF_UNIX connects."""
    paths = _unix_bus_paths(address)
    if not paths:
        raise OSError("no verifiable Unix socket path in the D-Bus address")
    errors: list[OSError] = []
    for path in paths:
        try:
            _connect_unix(path)
        except OSError as exc:
            errors.append(exc)
        else:
            return
    raise errors[0]


def _user_bus_reachable() -> bool:
    """A user systemd manager can be asked to create a scope."""
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir:
        for path in (
            Path(runtime_dir) / "bus",
            Path(runtime_dir) / "systemd" / "private",
        ):
            try:
                _connect_unix(str(path))
            except OSError:
                continue
            return True
    address = os.environ.get("DBUS_SESSION_BUS_ADDRESS")
    if not address:
        return False
    try:
        _connect_bus(address)
    except OSError:
        return False
    return True


def _system_bus_reachable() -> bool:
    """The system manager is reachable and we may talk to it.

    A path that merely exists is not a manager: ping the socket, the same way
    the user bus is probed, so a stale or foreign socket does not get picked.
    """
    getuid = getattr(os, "geteuid", None)
    if getuid is None or getuid() != 0:
        return False
    try:
        _connect_unix("/run/systemd/private")
    except OSError:
        return False
    return True


def _manager_can_create_scope(systemd_run: str, *, user: bool) -> bool:
    """Whether this manager actually accepts a transient scope.

    A reachable socket is not evidence: the manager can still refuse scopes
    (no cgroup delegation, ``--user`` bus without a user manager, read-only
    systemd, permissions), and then ``systemd-run`` exits before starting the
    runner while the caller waits forever for a readiness that never comes.
    Asking for the operation itself is the only check that answers the
    question, so probe with a throwaway scope around a no-op command.
    """
    command = [systemd_run]
    if user:
        command.append("--user")
    command += ["--scope", "--collect", "--quiet", "--", sys.executable, "-P", "-c", ""]
    try:
        probe = subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_SCOPE_PROBE_TIMEOUT_SECONDS,
            check=False,
            env=python_child_env(),
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


def _escape_caller_cgroup(command: list[str]) -> list[str]:
    """Wrap ``command`` so it runs in a systemd scope of its own.

    ``start_new_session`` leaves the session but not the caller's cgroup, so
    when the caller is a systemd unit (e.g. ``Type=oneshot`` with the default
    ``KillMode=control-group``) the child is killed the moment that unit
    stops. ``systemd-run --scope`` puts it in a transient scope unit, which
    the caller's teardown does not reach; scope mode also inherits the
    caller's environment, unlike a transient service.

    Left alone unless we are inside a systemd unit (``INVOCATION_ID``) *and*
    a manager we can actually reach exists. Picking a manager that is not
    reachable is worse than not escaping: ``systemd-run`` would exit before
    starting the runner, and the caller waits for a readiness that never
    comes. A system-level service has no user bus, so it only tries the
    system manager, and only as root.
    """
    if _is_windows() or not os.environ.get("INVOCATION_ID"):
        return command
    found = which_outside_cwd("systemd-run")
    if found is None:
        return command
    systemd_run = str(found)
    if _user_bus_reachable() and _manager_can_create_scope(systemd_run, user=True):
        manager = [systemd_run, "--user"]
    elif _system_bus_reachable() and _manager_can_create_scope(systemd_run, user=False):
        manager = [systemd_run]
    else:
        # No manager can create a scope: keep the direct spawn so the caller
        # still starts the runner instead of waiting on a launch that failed.
        return command
    return [*manager, "--scope", "--collect", "--quiet", "--", *command]


def start_detached_agent(profile: str) -> subprocess.Popen[str]:
    """Start `headroom install agent run` detached for the given profile."""

    command = _escape_caller_cgroup(
        [*resolve_headroom_command(), "install", "agent", "run", "--profile", profile]
    )
    log_file_path = log_path(profile)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_file_path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115

    kwargs: dict[str, Any] = {"stdout": log_file, "stderr": log_file}
    if _is_windows():
        # DETACHED_PROCESS makes CREATE_NO_WINDOW a no-op (per Win32 docs), so a
        # detached console child pops up a visible window. Use CREATE_NO_WINDOW
        # instead; it still detaches from the parent's console.
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(command, env=python_child_env(), **kwargs)
    finally:
        # The child has inherited the log file descriptor, so the parent's
        # copy is dead weight. Closing it (even when Popen raises) avoids
        # leaking one fd per `headroom install start` and lets the log file
        # be rotated. Wrapped in try/finally so a Popen failure can't leak.
        log_file.close()
    return proc


def pull_persistent_docker_image(manifest: DeploymentManifest) -> None:
    """Pull the deployment's image so the next container recreate picks up new code."""

    pull = run(
        [_docker_command(), "pull", manifest.image],
        capture_output=True,
        text=True,
    )
    if pull.returncode != 0:
        raise RuntimeError(f"docker pull failed: {_command_output(pull)}")


def _existing_container_env(manifest: DeploymentManifest) -> dict[str, str]:
    """Environment recorded on the deployment's current container, if any."""

    try:
        inspect = run(
            [
                _docker_command(),
                "inspect",
                "--type",
                "container",
                "--format",
                "{{json .Config.Env}}",
                manifest.container_name,
            ],
            capture_output=True,
            text=True,
        )
    except OSError:
        return {}
    if inspect.returncode != 0:
        return {}
    try:
        entries = json.loads(inspect.stdout or "[]")
    except ValueError:
        return {}
    env: dict[str, str] = {}
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, str) and "=" in entry:
                name, value = entry.split("=", 1)
                env[name] = value
    return env


# Env vars that form one rotating credential set. A member that would be
# supplied with a different value (via the manifest or the caller's env) means
# the set rotated: keeping other members from the previous container would pair
# new AWS keys with an old AWS_SESSION_TOKEN, which makes Bedrock select
# temporary-credential auth and reject every request. Supplied values equal to
# the snapshot are unchanged credentials, so snapshot-only members such as the
# matching session token are kept.
_CREDENTIAL_ENV_GROUPS = (("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"),)


def _preserved_env_to_pass(
    manifest: DeploymentManifest, existing: Mapping[str, str]
) -> dict[str, str]:
    """Prefixed env the old container had that a rebuild would otherwise drop.

    The run command is rebuilt from the manifest plus the caller's environment,
    so a token or key exported only where the container was first started (e.g.
    ``HEADROOM_PROXY_TOKEN``) vanished on restart/update. Values are passed to
    Docker through the process env (``--env NAME``), never argv.
    """

    runtime_env = {**manifest.base_env, **_deployment_env(manifest)}

    def supplied(name: str) -> str | None:
        # build_runtime_command pins the manifest value and skips a host
        # passthrough for the same name, so the manifest wins here too.
        for source in (runtime_env, os.environ):
            value = str(source.get(name) or "")
            if value.strip():
                return value
        return None

    rotated: set[str] = set()
    for group in _CREDENTIAL_ENV_GROUPS:
        supplied_group = {name: value for name in group if (value := supplied(name)) is not None}
        if supplied_group and any(
            existing.get(name) != value for name, value in supplied_group.items()
        ):
            rotated.update(group)
    return {
        name: value
        for name, value in existing.items()
        if name.startswith(PASSTHROUGH_ENV_PREFIXES)
        and name not in runtime_env
        and name not in os.environ
        and name not in rotated
    }


def capture_persistent_docker_env(manifest: DeploymentManifest) -> dict[str, str]:
    """Snapshot the current container's env before the container is removed."""

    return _existing_container_env(manifest)


def start_persistent_docker(
    manifest: DeploymentManifest, *, existing_env: Mapping[str, str] | None = None
) -> None:
    """Start a persistent Docker container with restart policy."""

    if existing_env is None:
        existing_env = _existing_container_env(manifest)
    preserved = _preserved_env_to_pass(manifest, existing_env)
    command = build_runtime_command(manifest, preserved_env=preserved)
    docker_bin = command[0]
    passed_names = {
        command[index + 1]
        for index, part in enumerate(command)
        if part == "--env" and index + 1 < len(command) and "=" not in command[index + 1]
    }
    run_env_values = {name: value for name, value in preserved.items() if name in passed_names}
    docker_cmd = [
        docker_bin,
        "run",
        "-d",
        "--restart",
        "unless-stopped",
        "--name",
        manifest.container_name,
        *command[5:],  # drop initial `docker run --rm --name ...`
    ]
    remove = run(
        [docker_bin, "rm", "-f", manifest.container_name],
        capture_output=True,
        text=True,
    )
    _require_docker_success(remove, "docker rm")
    run_env = {**os.environ, **run_env_values} if run_env_values else None
    subprocess.run(docker_cmd, check=True, env=run_env)


def _serving_pid(manifest: DeploymentManifest) -> int | None:
    """PID of this deployment's proxy as reported by whatever answers its health URL.

    ``/health`` is untrusted input, so the PID counts only when the OS command
    line of that process also identifies it as this deployment's proxy.
    """
    health_url = getattr(manifest, "health_url", None)
    if not health_url:
        return None
    # /health can wait up to 10 s on its own upstream check before answering.
    payload = probe_json(health_url.replace("/readyz", "/health"), timeout=15) or {}
    deployment, config = payload.get("deployment"), payload.get("config")
    if not isinstance(deployment, dict) or deployment.get("profile") != manifest.profile:
        return None
    pid = config.get("pid") if isinstance(config, dict) else None
    if not isinstance(pid, int) or pid <= 1 or not pid_alive(pid):
        return None
    return pid if _process_identity(pid, manifest) is True else None


def _stop_untracked_runtime(manifest: DeploymentManifest) -> bool:
    """Stop a proxy that still answers although ``runner.pid`` does not lead to it."""

    pid = _serving_pid(manifest)
    if pid is None:
        return False
    try:
        if _is_windows():
            # /T also ends children: Windows does not do that when a parent dies.
            # Full path: a bare name can resolve to the current directory first.
            system_root = os.environ.get("SystemRoot", r"C:\Windows")
            taskkill = str(Path(system_root) / "System32" / "taskkill.exe")
            run(
                [taskkill, "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                text=True,
                check=False,
            )
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, SystemError, subprocess.SubprocessError):
        pass  # the liveness poll below decides whether the stop worked
    for _ in range(_STOP_POLL_ATTEMPTS):
        if not pid_alive(pid):
            return True
        time.sleep(_STOP_POLL_DELAY)
    raise RuntimeError(
        f"Cannot stop deployment '{manifest.profile}': proxy PID {pid} is still alive; "
        "end that process and retry"
    )


def stop_runtime(manifest: DeploymentManifest) -> None:
    """Stop the raw runtime for the deployment."""

    if runtime_ownership(manifest) == "docker-supervisor":
        docker_bin = _docker_command()
        stop = run(
            [docker_bin, "stop", manifest.container_name],
            capture_output=True,
            text=True,
        )
        _require_docker_success(stop, "docker stop")
        remove = run(
            [docker_bin, "rm", "-f", manifest.container_name],
            capture_output=True,
            text=True,
        )
        _require_docker_success(remove, "docker rm")
        return

    try:
        _stop_recorded_runtime(manifest)
    except RuntimeError:
        # A bad or stale runner.pid must not hide the proxy that is serving.
        if not _stop_untracked_runtime(manifest):
            raise
        _clear_pid(manifest.profile)
    else:
        _stop_untracked_runtime(manifest)


def _stop_recorded_runtime(manifest: DeploymentManifest) -> None:
    """Stop the process named in ``runner.pid``, if it is this deployment's proxy."""

    pid = _read_pid(manifest.profile)
    if pid is None:
        if pid_path(manifest.profile).exists():
            raise RuntimeError(
                f"Cannot stop deployment '{manifest.profile}': runner.pid is invalid"
            )
        return
    if not pid_alive(pid):
        _clear_pid(manifest.profile, expected_pid=pid)
        return
    identity = _process_identity(pid, manifest)
    if identity is None:
        raise RuntimeError(f"Cannot stop deployment '{manifest.profile}': runtime identity unknown")
    if not identity:
        _clear_pid(manifest.profile, expected_pid=pid)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except (OSError, SystemError):
        # SystemError covers the Windows WinError 87 surfacing described in #1544.
        pass
    for _ in range(_STOP_POLL_ATTEMPTS):
        if not pid_alive(pid):
            _clear_pid(manifest.profile, expected_pid=pid)
            return
        # After SIGTERM the exiting process briefly stops matching its own
        # argv while the kernel tears it down (#4891); like the absent-task
        # tolerance in stop_supervisor (#4468), that counts as stopping, not
        # as a different process. The identity and exiting probes can also
        # straddle the reap itself: if the PID is already gone by the time
        # they run, that is stopped too. A live process that is not exiting
        # and does not match still means the PID was reused. The same
        # second liveness check also decides the final poll: if the PID is
        # reaped between the poll's first check and this one, the stop is
        # complete even though no further poll will run.
        if _process_identity(pid, manifest) is False and not _process_is_exiting(pid):
            if not pid_alive(pid):
                _clear_pid(manifest.profile, expected_pid=pid)
                return
            raise RuntimeError(
                f"Cannot stop deployment '{manifest.profile}': runtime identity changed"
            )
        time.sleep(_STOP_POLL_DELAY)
    raise RuntimeError(
        f"Cannot stop deployment '{manifest.profile}': runtime remained alive after SIGTERM"
    )


def _command_output(result: Any) -> str:
    return str(
        getattr(result, "stderr", "") or getattr(result, "stdout", "") or "unknown error"
    ).strip()


def _require_docker_success(result: Any, operation: str) -> None:
    if result.returncode == 0:
        return
    if result.returncode == 1 and "no such container" in _command_output(result).lower():
        return
    raise RuntimeError(f"{operation} failed: {_command_output(result)}")


def wait_ready(
    manifest: DeploymentManifest, timeout_seconds: int = 30, *, require_identity: bool = False
) -> bool:
    """Wait for the deployment to report ready."""

    for _ in range(timeout_seconds):
        if probe_ready(manifest.health_url) and (
            not require_identity or runtime_status(manifest) == "running"
        ):
            return True
        time.sleep(1)
    return False


def wait_ready_while_alive(manifest: DeploymentManifest, timeout_seconds: int) -> bool:
    """Wait for a slow start, giving up early if the runtime exits."""

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline and runtime_alive(manifest):
        if probe_ready(manifest.health_url):
            return True
        time.sleep(1)
    return False


def runtime_ready(manifest: DeploymentManifest) -> bool:
    """Return ready only when health and deployment identity both match."""
    from .health import probe_ready as current_probe_ready

    if not hasattr(manifest, "runtime_kind"):
        return bool(getattr(manifest, "health_url", None)) and current_probe_ready(
            manifest.health_url
        )
    try:
        return runtime_status(manifest) == "running" and current_probe_ready(manifest.health_url)
    except AttributeError:
        # Test doubles and old third-party callers may provide only the health
        # contract; persisted DeploymentManifest instances always have identity.
        return False


def wait_stopped(manifest: DeploymentManifest, timeout_seconds: int = 15) -> bool:
    """Wait for the deployment's health endpoint to stop answering."""

    deadline = time.monotonic() + timeout_seconds
    while probe_ready(manifest.health_url):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)
    return True


def runtime_status(manifest: DeploymentManifest) -> str:
    """Return a short status string for the deployment runtime."""

    if runtime_ownership(manifest) == "docker-supervisor":
        try:
            docker_bin = _docker_command()
        except FileNotFoundError:
            return "unknown"
        result = run(
            [docker_bin, "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
        )
        if manifest.container_name in result.stdout.splitlines():
            return "running"
        return "stopped"
    pid = _read_pid(manifest.profile)
    if pid is None:
        if pid_path(manifest.profile).exists():
            return "unknown"
        return "stopped"
    # Windows-safe liveness probe: a bare os.kill(pid, 0) here raised WinError 87
    # as a SystemError against the detached agent, crashing status and taking the
    # live proxy down with it (#1544).
    if not pid_alive(pid):
        _clear_pid(manifest.profile, expected_pid=pid)
        return "stopped"
    identity = _process_identity(pid, manifest)
    if identity is None:
        return "unknown"
    if not identity:
        _clear_pid(manifest.profile, expected_pid=pid)
        return "stopped"
    return "running"


def runtime_alive(manifest: DeploymentManifest) -> bool:
    """Return whether the runtime is up, as opposed to crashing and being restarted."""

    if runtime_status(manifest) != "running":
        return False
    if runtime_ownership(manifest) != "docker-supervisor":
        return True
    try:
        docker_bin = _docker_command()
    except FileNotFoundError:
        return False
    # `docker ps` also lists a container that is waiting to be restarted after
    # a crash, so runtime_status() reports a crash loop as "running".
    result = run(
        [docker_bin, "ps", "--filter", "status=restarting", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
    )
    return manifest.container_name not in result.stdout.splitlines()


def detect_current_deployment() -> tuple[DeploymentManifest | None, str]:
    """Detect how THIS running proxy was launched.

    Returns ``(manifest_or_none, mode)`` where ``mode`` is one of:

    * ``"docker"``     — persistent-docker deployment. Cannot self-restart:
      there is no docker socket/CLI inside the container.
    * ``"service"``    — any other persistent (supervised) deployment; can
      self-restart via ``headroom install restart``.
    * ``"foreground"`` — a plain ``headroom proxy`` (or unknown); not
      self-restartable.

    Keys off the ``HEADROOM_DEPLOYMENT_*`` env vars the supervisor injects at
    launch (see :func:`_deployment_env`); a foreground proxy has none set.
    """
    profile = os.environ.get("HEADROOM_DEPLOYMENT_PROFILE")
    preset = os.environ.get("HEADROOM_DEPLOYMENT_PRESET")
    if not profile:
        return None, "foreground"
    manifest = load_manifest(profile)
    runtime = os.environ.get("HEADROOM_DEPLOYMENT_RUNTIME")
    if preset == InstallPreset.PERSISTENT_DOCKER.value or runtime == RuntimeKind.DOCKER.value:
        return manifest, "docker"
    if manifest is None:
        return None, "foreground"
    if manifest.supervisor_kind == SupervisorKind.TASK.value:
        return manifest, "task"
    return manifest, "service"


def _spawn_detached_restart(profile: str) -> None:
    """Spawn a detached ``headroom install restart --profile <p>`` process.

    Detached (``start_new_session`` on POSIX) so it outlives this process being
    torn down by the very restart it triggers.
    """
    command = [*resolve_headroom_command(), "install", "restart", "--profile", profile]
    popen_kwargs: dict[str, Any] = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if _is_windows():
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    else:
        popen_kwargs["start_new_session"] = True
    subprocess.Popen(command, env=python_child_env(), **popen_kwargs)


def restart_current_deployment() -> dict[str, Any]:
    """Restart the current deployment so new settings take effect.

    * service -> spawn a detached restart, return ``{restarted: True, ...}``.
    * docker  -> not restartable in-container; return the host command to run.
    * task    -> not restartable via the CLI (``headroom install`` rejects
      lifecycle ops for task-scheduled deployments); return an instruction.
    * foreground/unknown -> return a manual-restart instruction.
    """
    manifest, mode = detect_current_deployment()
    profile = os.environ.get("HEADROOM_DEPLOYMENT_PROFILE") or (
        manifest.profile if manifest else "default"
    )
    if mode == "service":
        _spawn_detached_restart(profile)
        return {"restarted": True, "mode": "service", "profile": profile}
    if mode == "docker":
        return {
            "restarted": False,
            "mode": "docker",
            "command": f"headroom install restart --profile {profile}",
        }
    if mode == "task":
        return {
            "restarted": False,
            "mode": "task",
            "instruction": (
                "This deployment is managed by an OS task scheduler, not "
                "`headroom install`; stop the running process so it is "
                "relaunched (with the new settings) on its next scheduled "
                "trigger, or restart it via your OS task scheduler."
            ),
        }
    return {
        "restarted": False,
        "mode": "foreground",
        "instruction": "Restart the proxy to apply the new settings.",
    }
