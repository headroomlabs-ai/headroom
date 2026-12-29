from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

FAKE_DOCKER = r"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path


STATE_PATH = Path(os.environ["FAKE_DOCKER_STATE"])
LOG_PATH = Path(os.environ["FAKE_DOCKER_LOG"])


def load_state() -> dict[str, dict[str, dict[str, int]]]:
    if not STATE_PATH.exists():
        return {"containers": {}}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict[str, dict[str, dict[str, int]]]) -> None:
    STATE_PATH.write_text(json.dumps(state), encoding="utf-8")


def cleanup_dead(state: dict[str, dict[str, dict[str, int]]]) -> dict[str, dict[str, dict[str, int]]]:
    save_state(state)
    return state


def host_port_from_publish(value: str) -> int:
    parts = value.split(":")
    if len(parts) == 2:
        return int(parts[0])
    if len(parts) >= 3:
        return int(parts[-2])
    raise ValueError(f"Unsupported publish value: {value}")


def start_server(port: int) -> int:
    code = '''
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, fmt, *args):
        return

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''
    process = subprocess.Popen(
        [sys.executable, "-c", code, str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return process.pid


def stop_container(state: dict[str, dict[str, dict[str, int]]], name: str) -> None:
    data = state["containers"].pop(name, None)
    if not data:
        return
    try:
        os.kill(int(data["pid"]), signal.SIGTERM)
    except OSError:
        pass
    save_state(state)


def main() -> int:
    args = sys.argv[1:]
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(args) + "\n")

    if not args:
        return 0

    state = cleanup_dead(load_state())
    command = args[0]

    # FAKE_DOCKER_FAIL=daemon: the daemon is unreachable. FAKE_DOCKER_FAIL=rm:
    # only `rm` errors, as older Docker does for a container that is gone.
    fail = os.environ.get("FAKE_DOCKER_FAIL", "")
    if fail == "daemon" and command in ("stop", "rm", "ps"):
        print("Cannot connect to the Docker daemon. Is the docker daemon running?", file=sys.stderr)
        return 1
    if fail == "rm" and command == "rm":
        print("Error response from daemon: No such container", file=sys.stderr)
        return 1

    if command == "pull":
        return 0

    if command == "network" and len(args) > 1 and args[1] == "inspect":
        # Match the default bridge gateway used by the native installer when
        # it configures the dashboard metadata allowlist.
        gateway = os.environ.get("FAKE_DOCKER_GATEWAY", "172.17.0.1")
        if gateway == "FAIL":
            return 1
        if "--format" in args and gateway:
            print(gateway)
        return 0

    if command == "run":
        detached = "-d" in args
        if not detached:
            return 0

        name = None
        publish = None
        container_env = {}
        for index, arg in enumerate(args):
            if arg == "--name":
                name = args[index + 1]
            elif arg == "-p":
                publish = args[index + 1]
            elif arg == "--env":
                spec = args[index + 1]
                if "=" in spec:
                    env_name, value = spec.split("=", 1)
                    container_env[env_name] = value
                elif spec in os.environ:
                    container_env[spec] = os.environ[spec]

        if name is None or publish is None:
            raise SystemExit("missing --name or -p in fake docker run")

        port = host_port_from_publish(publish)
        state["containers"][name] = {
            "pid": start_server(port),
            "port": port,
            "env": container_env,
        }
        save_state(state)
        print(name)
        return 0

    if command == "ps":
        # FAKE_DOCKER_EXTRA_NAMES: comma-separated names of unrelated containers.
        extra = [n for n in os.environ.get("FAKE_DOCKER_EXTRA_NAMES", "").split(",") if n]
        names = sorted([*state["containers"], *extra])
        if "--format" in args:
            print("\n".join(names))
        return 0

    if command == "stop":
        for name in args[1:]:
            if not name.startswith("-"):
                stop_container(state, name)
        return 0

    if command == "rm":
        for name in args[1:]:
            if not name.startswith("-"):
                stop_container(state, name)
        return 0

    if command == "logs":
        if len(args) > 1:
            print(f"fake logs for {args[1]}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_fake_docker_shims(tmp_path: Path) -> Path:
    shim_dir = tmp_path / "fake-docker"
    shim_dir.mkdir()

    fake_docker = shim_dir / "fake_docker.py"
    fake_docker.write_text(FAKE_DOCKER, encoding="utf-8")

    docker_sh = shim_dir / "docker"
    docker_sh.write_text(
        f'#!/usr/bin/env bash\nexec "{sys.executable}" "{fake_docker}" "$@"\n',
        encoding="utf-8",
    )
    docker_sh.chmod(0o755)

    docker_cmd = shim_dir / "docker.cmd"
    docker_cmd.write_text(
        f'@echo off\r\n"{sys.executable}" "{fake_docker}" %*\r\n',
        encoding="utf-8",
    )

    openclaw_sh = shim_dir / "openclaw"
    openclaw_sh.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    openclaw_sh.chmod(0o755)

    opencode_sh = shim_dir / "opencode"
    opencode_sh.write_text(
        "#!/usr/bin/env bash\n"
        "{\n"
        "  printf 'CONFIG=%s\\n' \"${OPENCODE_CONFIG_CONTENT-}\"\n"
        "  printf 'ARGS='\n"
        "  printf '%q ' \"$@\"\n"
        "  printf '\\n'\n"
        '} > "${FAKE_OPENCODE_LOG}"\n',
        encoding="utf-8",
    )
    opencode_sh.chmod(0o755)

    openclaw_cmd = shim_dir / "openclaw.cmd"
    openclaw_cmd.write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")

    return shim_dir


def _build_env(home: Path, tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    shim_dir = _write_fake_docker_shims(tmp_path)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    env["FAKE_DOCKER_STATE"] = str(tmp_path / "fake-docker-state.json")
    env["FAKE_DOCKER_LOG"] = str(tmp_path / "fake-docker.log")
    # #2970: the PowerShell installer's Ensure-PathEntry persists to the 'User'
    # PATH scope (HKCU\Environment), which a HOME/USERPROFILE override does not
    # redirect. Keep the PATH update ephemeral (Process scope) so running these
    # tests never leaks the throwaway shim dir into the developer's real PATH.
    env["HEADROOM_INSTALL_PATH_SCOPE"] = "Process"
    # The PowerShell installer's Ensure-ProfileBlock appends a PATH block to
    # $PROFILE, which PowerShell resolves from the Documents known folder (often
    # OneDrive-redirected), not from HOME/USERPROFILE, and `-NoProfile` does not
    # change it. Point it at a throwaway file so these tests never edit the
    # developer's real PowerShell profile.
    env["HEADROOM_INSTALL_PROFILE_PATH"] = str(tmp_path / "profile" / "profile.ps1")
    return env


def _cleanup_fake_docker(env: dict[str, str]) -> None:
    state_path = Path(env["FAKE_DOCKER_STATE"])
    if not state_path.exists():
        return

    state = json.loads(state_path.read_text(encoding="utf-8"))
    for container in state.get("containers", {}).values():
        try:
            os.kill(int(container["pid"]), signal.SIGTERM)
        except OSError:
            pass


def _read_fake_docker_log(env: dict[str, str]) -> list[list[str]]:
    log_path = Path(env["FAKE_DOCKER_LOG"])
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]


def _persistent_run_call(env: dict[str, str], profile: str) -> list[str]:
    container_name = f"headroom-{profile}"
    return next(
        call
        for call in _read_fake_docker_log(env)
        if call[:2] == ["run", "-d"]
        and "--name" in call
        and call[call.index("--name") + 1] == container_name
    )


def _persistent_container_env(env: dict[str, str], profile: str) -> dict[str, str]:
    state = json.loads(Path(env["FAKE_DOCKER_STATE"]).read_text(encoding="utf-8"))
    return state["containers"][f"headroom-{profile}"]["env"]


def _exercise_dashboard_gateway_overrides(wrapper_command: list[str], env: dict[str, str]) -> None:
    trusted_cidrs = "HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS"

    try:
        for profile, configured_value in (("configured", "10.20.0.0/16"), ("empty", "")):
            env[trusted_cidrs] = configured_value
            port = _free_port()
            _run(
                [
                    *wrapper_command,
                    "install",
                    "apply",
                    "--profile",
                    profile,
                    "--port",
                    str(port),
                    "--image",
                    "fake/headroom:test",
                ],
                env=env,
            )

            install_call = _persistent_run_call(env, profile)
            assert install_call[install_call.index("-p") + 1] == f"127.0.0.1:{port}:{port}"
            # Docker's name-only --env form preserves the caller's value,
            # including an explicitly empty value, instead of installing the
            # discovered bridge gateway default.
            assert trusted_cidrs in install_call
            assert not any(arg.startswith(f"{trusted_cidrs}=") for arg in install_call)
            assert _persistent_container_env(env, profile)[trusted_cidrs] == configured_value
            _run([*wrapper_command, "install", "remove", "--profile", profile], env=env)

        env.pop(trusted_cidrs, None)
        env["FAKE_DOCKER_GATEWAY"] = "FAIL"
        port = _free_port()
        result = _run(
            [
                *wrapper_command,
                "install",
                "apply",
                "--profile",
                "no-gateway",
                "--port",
                str(port),
                "--image",
                "fake/headroom:test",
            ],
            env=env,
        )
        install_call = _persistent_run_call(env, "no-gateway")
        assert install_call[install_call.index("-p") + 1] == f"127.0.0.1:{port}:{port}"
        assert not any(
            arg == trusted_cidrs or arg.startswith(f"{trusted_cidrs}=") for arg in install_call
        )
        assert trusted_cidrs not in _persistent_container_env(env, "no-gateway")
        assert "dashboard metadata remains restricted" in (result.stdout + result.stderr)
        _run([*wrapper_command, "install", "remove", "--profile", "no-gateway"], env=env)
    finally:
        env.pop(trusted_cidrs, None)
        env.pop("FAKE_DOCKER_GATEWAY", None)


def _exercise_persistent_removal_failures(
    wrapper_command: list[str], env: dict[str, str], home: Path
) -> None:
    """Issue #5129: a failed container removal must not be reported as done."""
    profile_root = home / ".headroom" / "deploy" / "broken"
    _run(
        [*wrapper_command, "install", "apply", "--profile", "broken", "--port", str(_free_port())],
        env=env,
    )
    assert profile_root.is_dir()

    env["FAKE_DOCKER_FAIL"] = "daemon"
    try:
        for action in ("stop", "remove"):
            failed = _run(
                [*wrapper_command, "install", action, "--profile", "broken"],
                env=env,
                check=False,
            )
            assert failed.returncode != 0, action
            assert "Could not remove container 'headroom-broken'" in failed.stderr, action
            assert "docker-native persistent deployment" not in failed.stdout, action
            # The profile is what a retry reads the container name from.
            assert any(profile_root.iterdir()), action

        # A container that is already gone stays a quiet success: `stop`
        # removes it, so `rm` errors and `ps` confirms it is absent. Names are
        # case-sensitive, so an unrelated 'headroom-Broken' does not count.
        env["FAKE_DOCKER_FAIL"] = "rm"
        env["FAKE_DOCKER_EXTRA_NAMES"] = "headroom-Broken"
        removed = _run([*wrapper_command, "install", "remove", "--profile", "broken"], env=env)
        assert "Removed docker-native persistent deployment 'broken'." in removed.stdout
        assert removed.stderr.strip() == ""
        assert not profile_root.exists()
    finally:
        env.pop("FAKE_DOCKER_FAIL", None)
        env.pop("FAKE_DOCKER_EXTRA_NAMES", None)


def _exercise_failed_name_lookup(
    wrapper_command: list[str], env: dict[str, str], home: Path, shim_dir: Path
) -> None:
    """A name lookup that errors must not be read as "the container is gone"."""
    profile_root = home / ".headroom" / "deploy" / "broken"
    _run(
        [*wrapper_command, "install", "apply", "--profile", "broken", "--port", str(_free_port())],
        env=env,
    )
    shim_dir.mkdir()
    grep_shim = shim_dir / "grep"
    grep_shim.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    grep_shim.chmod(0o755)
    failing_env = {
        **env,
        "PATH": f"{shim_dir}{os.pathsep}{env['PATH']}",
        "FAKE_DOCKER_FAIL": "rm",
        "FAKE_DOCKER_EXTRA_NAMES": "alpha,headroom-broken,zulu",
    }

    results = {
        action: _run(
            [*wrapper_command, "install", action, "--profile", "broken"],
            env=failing_env,
            check=False,
        )
        for action in ("stop", "remove")
    }

    assert {action: r.returncode != 0 for action, r in results.items()} == {
        "stop": True,
        "remove": True,
    }
    for action, result in results.items():
        assert "Could not remove container 'headroom-broken'" in result.stderr, action
    assert (profile_root / "docker-native.env").is_file()


def _run(
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=check,
    )


def _bash_supports_4_3() -> bool:
    """The Docker-native installer requires bash >= 4.3. macOS ships 3.2."""
    bash = shutil.which("bash")
    if not bash:
        return False
    try:
        out = subprocess.run(
            [bash, "-c", 'echo "${BASH_VERSINFO[0]}.${BASH_VERSINFO[1]}"'],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    parts = out.stdout.strip().split(".")
    if len(parts) < 2:
        return False
    try:
        major, minor = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return (major, minor) >= (4, 3)


def _assert_loopback_publication(call: list[str]) -> None:
    publication = call[call.index("-p") + 1].split(":")
    assert len(publication) == 3
    assert publication[0] == "127.0.0.1"
    assert publication[1] == publication[2]


def _assert_generated_proxy_argv(
    call: list[str], expected_port: int, forwarded_tail: list[str] | None = None
) -> None:
    _assert_loopback_publication(call)
    entrypoint = call.index("--entrypoint")
    image = entrypoint + 2
    assert call[entrypoint + 1] == "headroom"
    assert call[image + 1 : image + 6] == [
        "proxy",
        "--host",
        "0.0.0.0",
        "--port",
        str(expected_port),
    ]
    if forwarded_tail is not None:
        assert call[image + 6 :] == forwarded_tail


def test_generated_wrappers_explicitly_override_image_host_for_container_access() -> None:
    bash_source = (REPO_ROOT / "scripts" / "install.sh").read_text(encoding="utf-8")
    powershell_source = (REPO_ROOT / "scripts" / "install.ps1").read_text(encoding="utf-8")

    assert 'args+=("${HEADROOM_IMAGE}" --host 0.0.0.0 --port "${port}" "$@")' in bash_source
    assert "dockerArgs.Add('0.0.0.0')" in powershell_source


def test_wrappers_acknowledge_open_bind_only_with_loopback_publication() -> None:
    """Every container launch that binds 0.0.0.0 inside the container must
    publish on host loopback *and* acknowledge the token-less open bind, and
    the acknowledgement must never appear without that publication.

    The proxy refuses a token-less non-loopback bind unless
    HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1 is set; the wrappers make that
    statement only through one helper that also adds ``-p 127.0.0.1:...``.
    """
    ack = "HEADROOM_ALLOW_UNAUTHENTICATED_BIND=1"
    bash_source = (REPO_ROOT / "scripts" / "install.sh").read_text(encoding="utf-8")
    powershell_source = (REPO_ROOT / "scripts" / "install.ps1").read_text(encoding="utf-8")

    # Bash: the publish flag and the acknowledgement live only in the helper.
    helper = bash_source.split("append_loopback_publish_args() {", 1)[1].split("\n}\n", 1)[0]
    assert '-p "127.0.0.1:${port}:${port}"' in helper and ack in helper
    outside = bash_source.replace(helper, "")
    assert '-p "127.0.0.1:' not in outside
    assert outside.count(ack) == 0
    # Three launch sites, three helper calls.
    assert bash_source.count("--host 0.0.0.0") == 3
    assert bash_source.count("append_loopback_publish_args ") == 3

    # PowerShell: same shape.
    ps_helper = powershell_source.split("function Get-LoopbackPublishArgs {", 1)[1].split(
        "\n}\n", 1
    )[0]
    assert "127.0.0.1`:$Port`:$Port" in ps_helper and ack in ps_helper
    # Without the unary comma PowerShell unrolls the array to object[], and
    # List[string].AddRange rejects it at runtime.
    assert "return ,[string[]]@(" in ps_helper
    ps_outside = powershell_source.replace(ps_helper, "")
    assert "'-p'," not in ps_outside.replace("Get-LoopbackPublishArgs", "")
    assert ps_outside.count(ack) == 0
    assert powershell_source.count("Get-LoopbackPublishArgs -Port") == 3


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None or not _bash_supports_4_3(),
    reason="installer requires bash >= 4.3 (macOS system bash is 3.2)",
)
def test_bash_native_installer_supports_persistent_docker_lifecycle(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run(["bash", str(REPO_ROOT / "scripts" / "install.sh")], env=env, cwd=REPO_ROOT)

        wrapper = home / ".local" / "bin" / "headroom"
        assert wrapper.exists()
        assert "HEADROOM_IMAGE_DEFAULT=headroom:test-image" in wrapper.read_text(encoding="utf-8")

        help_result = _run([str(wrapper), "install", "-?"], env=env)
        assert "persistent-docker preset only" in help_result.stdout
        _run([str(wrapper), "--help"], env=env)
        wrap_help = _run([str(wrapper), "wrap", "--help"], env=env)
        assert "Supported commands:" in wrap_help.stdout
        assert "copilot" not in wrap_help.stdout
        _run([str(wrapper), "proxy", "--help"], env=env)
        unsupported_wrap = _run(
            [str(wrapper), "wrap", "copilot", "--help"],
            env=env,
            check=False,
        )
        assert unsupported_wrap.returncode != 0
        assert "does not support 'wrap copilot'" in unsupported_wrap.stderr

        invalid_profile = _run(
            [str(wrapper), "install", "status", "--profile", ".."],
            env=env,
            check=False,
        )
        assert invalid_profile.returncode != 0
        assert "Invalid profile name '..'" in invalid_profile.stderr
        missing_profile_value = _run(
            [str(wrapper), "install", "apply", "--profile"],
            env=env,
            check=False,
        )
        assert missing_profile_value.returncode != 0
        assert "Option --profile requires a value" in missing_profile_value.stderr
        missing_proxy_port = _run(
            [str(wrapper), "proxy", "--port"],
            env=env,
            check=False,
        )
        assert missing_proxy_port.returncode != 0
        assert "Option --port requires a value" in missing_proxy_port.stderr
        invalid_proxy_port = _run(
            [str(wrapper), "proxy", "--port", "abc"],
            env=env,
            check=False,
        )
        assert invalid_proxy_port.returncode != 0
        assert "Invalid port 'abc'" in invalid_proxy_port.stderr
        missing_wrap_port = _run(
            [str(wrapper), "wrap", "claude", "--port"],
            env=env,
            check=False,
        )
        assert missing_wrap_port.returncode != 0
        assert "Option --port requires a value" in missing_wrap_port.stderr
        invalid_wrap_port = _run(
            [str(wrapper), "wrap", "claude", "--port", "abc"],
            env=env,
            check=False,
        )
        assert invalid_wrap_port.returncode != 0
        assert "Invalid port 'abc'" in invalid_wrap_port.stderr
        missing_openclaw_proxy_port = _run(
            [str(wrapper), "wrap", "openclaw", "--proxy-port"],
            env=env,
            check=False,
        )
        assert missing_openclaw_proxy_port.returncode != 0
        assert "Option --proxy-port requires a value" in missing_openclaw_proxy_port.stderr
        invalid_openclaw_proxy_port = _run(
            [str(wrapper), "wrap", "openclaw", "--proxy-port", "abc"],
            env=env,
            check=False,
        )
        assert invalid_openclaw_proxy_port.returncode != 0
        assert "Invalid port 'abc'" in invalid_openclaw_proxy_port.stderr
        for invalid_port in ("abc", "0", "65536"):
            invalid_port_result = _run(
                [str(wrapper), "install", "apply", "--port", invalid_port],
                env=env,
                check=False,
            )
            assert invalid_port_result.returncode != 0
            assert f"Invalid port '{invalid_port}'" in invalid_port_result.stderr

        port = _free_port()
        _run(
            [
                str(wrapper),
                "install",
                "apply",
                "--profile",
                "smoke",
                "--port",
                str(port),
                "--memory",
                "--no-telemetry",
                "--image",
                "fake/headroom:test",
            ],
            env=env,
        )

        manifest_path = home / ".headroom" / "deploy" / "smoke" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["preset"] == "persistent-docker"
        assert manifest["port"] == port
        assert manifest["memory_enabled"] is True
        assert manifest["memory_db_path"] == "/tmp/headroom-home/.headroom/memory.db"
        assert manifest["telemetry_enabled"] is False

        state_path = home / ".headroom" / "deploy" / "smoke" / "docker-native.env"
        state_text = state_path.read_text(encoding="utf-8")
        assert f"PORT={port!r}" in state_text

        docker_calls = _read_fake_docker_log(env)
        help_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "--rm"] and "--entrypoint" in call and "--help" in call
        )
        assert "-it" not in help_call
        proxy_help_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "--rm"] and "-p" in call and "proxy" in call and "--help" in call
        )
        _assert_generated_proxy_argv(proxy_help_call, 8787)
        explicit_port = _free_port()
        _run(
            [str(wrapper), "proxy", "--port", str(explicit_port), "--host", "192.0.2.1"],
            env=env,
        )
        explicit_call = next(
            call
            for call in reversed(_read_fake_docker_log(env))
            if call[:2] == ["run", "--rm"] and "--entrypoint" in call and "192.0.2.1" in call
        )
        _assert_generated_proxy_argv(
            explicit_call,
            explicit_port,
            ["--port", str(explicit_port), "--host", "192.0.2.1"],
        )
        install_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "-d"]
            and "--name" in call
            and call[call.index("--name") + 1] == "headroom-smoke"
        )
        assert install_call[install_call.index("-p") + 1] == f"127.0.0.1:{port}:{port}"
        assert "/tmp/headroom-home/.headroom/memory.db" in install_call
        # Canonical filesystem contract env vars (issue #175) forwarded into
        # the container so the proxy resolves state/config to the bind mount.
        assert "HEADROOM_WORKSPACE_DIR=/tmp/headroom-home/.headroom" in install_call
        assert "HEADROOM_CONFIG_DIR=/tmp/headroom-home/.headroom/config" in install_call
        assert "HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS=172.17.0.1/32" in install_call
        assert (
            _persistent_container_env(env, "smoke")["HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS"]
            == "172.17.0.1/32"
        )

        _exercise_dashboard_gateway_overrides([str(wrapper)], env)

        status_result = _run(
            [str(wrapper), "install", "status", "--profile", "smoke"],
            env=env,
        )
        assert "Status:     running" in status_result.stdout

        _run([str(wrapper), "install", "stop", "--profile", "smoke"], env=env)
        stopped_result = _run(
            [str(wrapper), "install", "status", "--profile", "smoke"],
            env=env,
        )
        assert "Status:     stopped" in stopped_result.stdout

        _run([str(wrapper), "install", "start", "--profile", "smoke"], env=env)
        restarted_result = _run(
            [str(wrapper), "install", "status", "--profile", "smoke"],
            env=env,
        )
        assert "Status:     running" in restarted_result.stdout

        rejected = _run(
            [str(wrapper), "install", "apply", "--scope", "user"],
            env=env,
            check=False,
        )
        assert rejected.returncode != 0
        assert "does not support provider/user/system mutation flags" in rejected.stderr

        _run([str(wrapper), "install", "restart", "--profile", "smoke"], env=env)
        assert ["pull", "fake/headroom:test"] not in _read_fake_docker_log(env)
        _run([str(wrapper), "install", "restart", "--profile", "smoke", "--pull"], env=env)
        assert ["pull", "fake/headroom:test"] in _read_fake_docker_log(env)
        _run([str(wrapper), "install", "remove", "--profile", "smoke"], env=env)
        assert not manifest_path.parent.exists()
    finally:
        _cleanup_fake_docker(env)


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None or not _bash_supports_4_3(),
    reason="installer requires bash >= 4.3 (macOS system bash is 3.2)",
)
def test_bash_persistent_removal_reports_docker_failures(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run(["bash", str(REPO_ROOT / "scripts" / "install.sh")], env=env, cwd=REPO_ROOT)
        wrapper = home / ".local" / "bin" / "headroom"
        _exercise_persistent_removal_failures([str(wrapper)], env, home)
        _exercise_failed_name_lookup([str(wrapper)], env, home, tmp_path / "grep-shim")
    finally:
        _cleanup_fake_docker(env)


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None or not _bash_supports_4_3(),
    reason="installer requires bash >= 4.3 (macOS system bash is 3.2)",
)
def test_bash_native_wrapper_supports_opencode(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"
    env["FAKE_OPENCODE_LOG"] = str(tmp_path / "opencode.log")

    try:
        _run(["bash", str(REPO_ROOT / "scripts" / "install.sh")], env=env, cwd=REPO_ROOT)
        wrapper = home / ".local" / "bin" / "headroom"

        config_file = home / ".config" / "opencode" / "opencode.json"
        config_file.parent.mkdir(parents=True)
        config_content = (
            '{"provider":{"headroom":{"options":{"baseURL":"http://127.0.0.1:8787/v1"}}}}'
        )
        config_file.write_text(config_content, encoding="utf-8")

        port = _free_port()
        result = _run(
            [str(wrapper), "wrap", "opencode", "--port", str(port), "--", "--help"],
            env=env,
        )
        assert result.stderr == ""

        docker_calls = _read_fake_docker_log(env)
        prepare_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "--rm"] and "--prepare-only" in call and "opencode" in call
        )
        assert f"{home}/.config/opencode:/tmp/headroom-home/.config/opencode" in prepare_call
        assert f"{home}/.config:/tmp/headroom-home/.config" not in prepare_call

        opencode_output = Path(env["FAKE_OPENCODE_LOG"]).read_text(encoding="utf-8")
        assert f"CONFIG={config_content}" in opencode_output
        assert "ARGS=--help" in opencode_output
        docker_state = json.loads(Path(env["FAKE_DOCKER_STATE"]).read_text(encoding="utf-8"))
        assert docker_state["containers"] == {}
    finally:
        _cleanup_fake_docker(env)


def _proxy_env_names(
    wrapper: list[str], env: dict[str, str], extra_env: dict[str, str]
) -> set[str]:
    """Return env var names the wrapper forwarded to the proxy container."""
    scoped = dict(env)
    for name in ("DO_NOT_TRACK",):
        scoped.pop(name, None)
    scoped.update(extra_env)
    _run([*wrapper, "proxy", "--help"], env=scoped)
    call = next(
        call
        for call in reversed(_read_fake_docker_log(scoped))
        if call[:2] == ["run", "--rm"] and "-p" in call and "proxy" in call and "--help" in call
    )
    return {call[i + 1] for i, arg in enumerate(call) if arg == "--env"}


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None or not _bash_supports_4_3(),
    reason="installer requires bash >= 4.3 (macOS system bash is 3.2)",
)
@pytest.mark.parametrize("value", ["1", "true"])
def test_bash_wrapper_forwards_do_not_track(tmp_path: Path, value: str) -> None:
    """#5128: a host that only sets DO_NOT_TRACK must keep the opt-out in the container."""
    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run(["bash", str(REPO_ROOT / "scripts" / "install.sh")], env=env, cwd=REPO_ROOT)
        wrapper = [str(home / ".local" / "bin" / "headroom")]

        with_track = _proxy_env_names(wrapper, env, {"DO_NOT_TRACK": value})
        assert "DO_NOT_TRACK" in with_track

        without_track = _proxy_env_names(wrapper, env, {})
        assert "DO_NOT_TRACK" not in without_track
    finally:
        _cleanup_fake_docker(env)


@pytest.mark.parametrize("value", ["1", "true"])
def test_powershell_wrapper_forwards_do_not_track(tmp_path: Path, value: str) -> None:
    """#5128: a host that only sets DO_NOT_TRACK must keep the opt-out in the container."""
    # Skip before the availability assertion: on Linux without pwsh the assert
    # would fail instead of skipping. A decorator cannot be used because
    # _powershell_executable is defined further down the module.
    powershell = _powershell_executable()
    if os.name != "nt" or powershell is None:
        pytest.skip("Windows PowerShell coverage runs on Windows hosts only")

    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "scripts" / "install.ps1"),
            ],
            env=env,
            cwd=REPO_ROOT,
        )
        wrapper = [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(home / ".local" / "bin" / "headroom.ps1"),
        ]

        with_track = _proxy_env_names(wrapper, env, {"DO_NOT_TRACK": value})
        assert "DO_NOT_TRACK" in with_track

        without_track = _proxy_env_names(wrapper, env, {})
        assert "DO_NOT_TRACK" not in without_track
    finally:
        _cleanup_fake_docker(env)


def _powershell_executable() -> str | None:
    return shutil.which("pwsh") or shutil.which("powershell") or shutil.which("powershell.exe")


def _read_user_path_entry() -> tuple[str, int] | None:
    """Read the raw ``HKCU\\Environment`` PATH value and its registry kind, if it exists.

    Reading the registry directly rather than through
    ``[Environment]::GetEnvironmentVariable('Path','User')`` keeps two things visible that the
    .NET getter hides: the unexpanded value (the getter expands ``%USERPROFILE%``-style
    references) and the value kind, so a ``REG_EXPAND_SZ`` -> ``REG_SZ`` downgrade cannot pass
    unnoticed.
    """
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
        try:
            value, kind = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            return None
    return str(value), int(kind)


def _restore_user_path_entry(previous: tuple[str, int] | None) -> None:
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as key:
        if previous is None:
            try:
                winreg.DeleteValue(key, "Path")
            except FileNotFoundError:
                pass
            return
        value, kind = previous
        winreg.SetValueEx(key, "Path", 0, kind, value)


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_powershell_installer_does_not_leak_into_user_path(tmp_path: Path) -> None:
    """The installer must not mutate the real HKCU User PATH (#2970).

    ``Ensure-PathEntry`` persists to the 'User' scope, which a HOME/USERPROFILE
    override does not redirect, so running the installer against a throwaway home
    used to leak the temp shim dir into the developer's real PATH. ``_build_env``
    now sets ``HEADROOM_INSTALL_PATH_SCOPE=Process`` to keep the update
    ephemeral; the real User PATH must be unchanged across the run.

    The assertion reads ``HKCU\\Environment`` itself instead of counting the entries the .NET
    getter reports, so it verifies the guard rather than trusting the environment variable to
    have taken effect: it catches a count-preserving mutation and a change of the value kind,
    neither of which an entry count can see.
    """
    powershell = _powershell_executable()
    assert powershell is not None

    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    before = _read_user_path_entry()
    try:
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "scripts" / "install.ps1"),
            ],
            env=env,
            cwd=REPO_ROOT,
        )

        after = _read_user_path_entry()
        assert str(home) not in (after[0] if after else ""), (
            f"installer leaked the throwaway install dir into the real User PATH: {home}"
        )
        assert after == before, "installer mutated the real User PATH"
    finally:
        _cleanup_fake_docker(env)
        # A passing run never writes to the registry; this only fires if the guard regresses, so
        # that a failing test cannot leave the developer's PATH polluted.
        if _read_user_path_entry() != before:
            _restore_user_path_entry(before)


def _run_installer_with_profile(
    powershell: str, env: dict[str, str], profile: Path
) -> subprocess.CompletedProcess[str]:
    """Run install.ps1 with ``$PROFILE`` set to a disposable file.

    ``$PROFILE`` is resolved from the Documents known folder, which no HOME/USERPROFILE
    override redirects, so the test sets it in the installer's own process instead. The
    developer's real profile is then never read, written or restored by the test.
    """
    run_env = {
        **env,
        "HEADROOM_TEST_PROFILE": str(profile),
        "HEADROOM_TEST_INSTALLER": str(REPO_ROOT / "scripts" / "install.ps1"),
    }
    return _run(
        [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            "$global:PROFILE = $env:HEADROOM_TEST_PROFILE; & $env:HEADROOM_TEST_INSTALLER",
        ],
        env=run_env,
        cwd=REPO_ROOT,
    )


def _profile_puts_on_path(powershell: str, profile: Path, entry: Path) -> bool:
    """Parse and run ``profile`` in a fresh shell; report whether it adds ``entry`` to PATH."""
    env = {
        **os.environ,
        "HEADROOM_TEST_PROFILE": str(profile),
        "HEADROOM_TEST_ENTRY": str(entry),
    }
    result = _run(
        [
            powershell,
            "-NoProfile",
            "-Command",
            # Parsing the file (not dot-sourcing a path) keeps [ ] in the name literal and
            # turns a quoting bug in the generated block into a parse error, not a pass.
            ". ([scriptblock]::Create((Get-Content -Raw -LiteralPath $env:HEADROOM_TEST_PROFILE)));"
            " ($env:Path -split ';') -contains $env:HEADROOM_TEST_ENTRY",
        ],
        env=env,
    )
    return result.stdout.strip() == "True"


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
@pytest.mark.parametrize("use_override", [True, False], ids=["override", "default-profile"])
def test_powershell_installer_writes_only_the_chosen_profile(
    tmp_path: Path, use_override: bool
) -> None:
    """The PATH block lands in exactly one profile and loads cleanly from it.

    With ``HEADROOM_INSTALL_PROFILE_PATH`` set (as ``_build_env`` does for every installer
    test) the block goes to that file and ``$PROFILE`` stays untouched; without it, the block
    goes to ``$PROFILE``. Both profiles are disposable. The home holds a typographic
    apostrophe and the profile name holds wildcard brackets, so quoting and ``-LiteralPath``
    regressions surface here, and the profile is first created empty (first install).
    """
    powershell = _powershell_executable()
    assert powershell is not None

    home = tmp_path / "O’Connor"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"
    default_profile = tmp_path / "default" / "profile[dev].ps1"
    override_profile = tmp_path / "override" / "profile[dev].ps1"
    if use_override:
        env["HEADROOM_INSTALL_PROFILE_PATH"] = str(override_profile)
        written, untouched = override_profile, default_profile
    else:
        env.pop("HEADROOM_INSTALL_PROFILE_PATH")
        written, untouched = default_profile, override_profile

    try:
        _run_installer_with_profile(powershell, env, default_profile)
    finally:
        _cleanup_fake_docker(env)

    assert not untouched.exists(), f"installer wrote the wrong profile: {untouched}"
    assert written.exists(), f"installer did not write the profile: {written}"
    # Bytes: Windows PowerShell 5.1 writes the profile in the ANSI code page, pwsh in UTF-8.
    assert written.read_bytes().count(b"# >>> headroom docker-native >>>") == 1
    assert _profile_puts_on_path(powershell, written, home / ".local" / "bin")


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_powershell_installer_accepts_bare_filename_profile_override(tmp_path: Path) -> None:
    """A filename-only override (``profile.ps1``) has an empty parent and must still work.

    ``Split-Path -Parent`` returns an empty string for it, which ``New-Item`` rejects; the
    profile belongs in the current directory.
    """
    powershell = _powershell_executable()
    assert powershell is not None

    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    workdir = tmp_path / "work"
    workdir.mkdir()
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"
    env["HEADROOM_INSTALL_PROFILE_PATH"] = "profile.ps1"

    try:
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "scripts" / "install.ps1"),
            ],
            env=env,
            cwd=workdir,
        )
    finally:
        _cleanup_fake_docker(env)

    profile = workdir / "profile.ps1"
    assert profile.exists(), "installer did not write profile.ps1 in the current directory"
    assert profile.read_bytes().count(b"# >>> headroom docker-native >>>") == 1


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_powershell_mcp_wrapper_keeps_stdin_attached_for_redirected_stdio(
    tmp_path: Path,
) -> None:
    """Piped MCP stdio must still pass -i to Docker even when input is redirected."""
    powershell = _powershell_executable()
    assert powershell is not None

    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "scripts" / "install.ps1"),
            ],
            env=env,
            cwd=REPO_ROOT,
        )
        wrapper = home / ".local" / "bin" / "headroom.ps1"
        result = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "mcp",
                "serve",
            ],
            env=env,
            input='{"jsonrpc":"2.0","id":1,"method":"initialize"}\n',
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.returncode == 0
        mcp_call = next(call for call in _read_fake_docker_log(env) if call[:2] == ["run", "--rm"])
        assert "-i" in mcp_call
        assert "-t" not in mcp_call
    finally:
        _cleanup_fake_docker(env)


# AST-extract Ensure-PathEntry from install.ps1 and invoke it in isolation under
# a given HEADROOM_INSTALL_PATH_SCOPE, so the scope allow-list is exercised
# without running the whole installer. Parsing via the PowerShell AST (not a
# regex) keeps this pinned to the real function body. Only 'Process' (ephemeral)
# and the throwing paths are driven — never 'User', which would mutate the real
# HKCU PATH.
_ENSURE_PATH_SCOPE_HARNESS = r"""
param([string]$InstallScript, [string]$ScopeValue)
$ErrorActionPreference = 'Stop'
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $InstallScript, [ref]$null, [ref]$null)
$fn = $ast.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
    $n.Name -eq 'Ensure-PathEntry'
}, $true) | Select-Object -First 1
if (-not $fn) { Write-Output 'NOFUNC'; exit 3 }
Invoke-Expression $fn.Extent.Text
$env:HEADROOM_INSTALL_PATH_SCOPE = $ScopeValue
try {
    Ensure-PathEntry -PathEntry 'C:\headroom-scope-test-marker'
    Write-Output 'OK'
} catch {
    Write-Output ('ERR:' + $_.Exception.Message)
}
"""


def _invoke_scope_harness(scope_value: str, tmp_path: Path) -> str:
    powershell = _powershell_executable()
    assert powershell is not None
    harness = tmp_path / "scope_harness.ps1"
    harness.write_text(_ENSURE_PATH_SCOPE_HARNESS, encoding="utf-8")
    result = _run(
        [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(harness),
            "-InstallScript",
            str(REPO_ROOT / "scripts" / "install.ps1"),
            "-ScopeValue",
            scope_value,
        ],
        env=os.environ.copy(),
        check=False,
    )
    return result.stdout.strip()


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_path_scope_accepts_process_case_insensitively(tmp_path: Path) -> None:
    """'Process' (any case) is a supported ephemeral target: Ensure-PathEntry runs."""
    assert _invoke_scope_harness("process", tmp_path).endswith("OK")
    assert _invoke_scope_harness("Process", tmp_path).endswith("OK")


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_path_scope_rejects_machine_and_invalid_values(tmp_path: Path) -> None:
    """'Machine' (system-wide) and typos must fail early, before any PATH write."""
    for bad in ("Machine", "machine", "system", "bogus"):
        out = _invoke_scope_harness(bad, tmp_path)
        assert out.startswith("ERR:"), f"scope {bad!r} was not rejected: {out!r}"
        assert "User" in out and "Process" in out, out


# AST-extract the two functions Start-PersistentDockerInstall uses to build the
# dashboard allowlist env and run them in the same order: the passthrough
# enumerates Env: before Add-DashboardGatewayEnv checks for an explicit value.
# Both live in the generated wrapper, i.e. inside install.ps1's single-quoted
# here-string template, so that template is parsed in turn. `docker` is stubbed
# so no real daemon is queried. Prints one docker arg per line.
_DASHBOARD_GATEWAY_HARNESS = r"""
param([string]$InstallScript)
$ErrorActionPreference = 'Stop'
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    $InstallScript, [ref]$null, [ref]$null)
$template = $ast.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.StringConstantExpressionAst] -and
    $n.StringConstantType -eq 'SingleQuotedHereString' -and
    $n.Value.Contains('function Add-DashboardGatewayEnv')
}, $true) | Select-Object -First 1
if (-not $template) { Write-Output 'NOTEMPLATE'; exit 3 }
$ast = [System.Management.Automation.Language.Parser]::ParseInput(
    $template.Value, [ref]$null, [ref]$null)
$functions = $ast.FindAll({
    param($n)
    $n -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $true)
foreach ($name in 'Get-PassthroughEnvArgs', 'Add-DashboardGatewayEnv') {
    $fn = $functions | Where-Object { $_.Name -eq $name } | Select-Object -First 1
    if (-not $fn) { Write-Output "NOFUNC:$name"; exit 3 }
    Invoke-Expression $fn.Extent.Text
}
function docker { $global:LASTEXITCODE = 0; '172.17.0.1' }
$dockerArgs = New-Object System.Collections.Generic.List[string]
$dockerArgs.AddRange([string[]](Get-PassthroughEnvArgs))
Add-DashboardGatewayEnv -ArgsList $dockerArgs
$dockerArgs | ForEach-Object { Write-Output $_ }
"""


@pytest.mark.skipif(
    os.name != "nt", reason="Windows PowerShell coverage runs on Windows hosts only"
)
@pytest.mark.parametrize(
    "shell",
    [
        # Windows PowerShell 5.1 ships with every Windows install and is what a
        # plain `powershell` resolves to; pwsh is PowerShell 7+.
        pytest.param("powershell", id="windows-powershell"),
        pytest.param("pwsh", id="pwsh"),
    ],
)
@pytest.mark.parametrize(
    ("configured", "expect_gateway_default"),
    [
        pytest.param(None, True, id="unset"),
        pytest.param("10.20.0.0/16", False, id="configured"),
        pytest.param("", False, id="explicitly-empty"),
    ],
)
def test_powershell_dashboard_gateway_default_respects_explicit_allowlist(
    tmp_path: Path, shell: str, configured: str | None, expect_gateway_default: bool
) -> None:
    """An explicit allowlist, even an empty one, must suppress the gateway default.

    Windows PowerShell 5.1 stops reporting an empty variable through
    ``Test-Path Env:`` once ``Env:`` has been enumerated, so the explicit opt-out
    was forwarded by name *and* overridden by the trusted bridge gateway.
    """
    executable = shutil.which(shell)
    if executable is None:
        pytest.skip(f"{shell} is not installed")

    trusted_cidrs = "HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS"
    env = {key: value for key, value in os.environ.items() if key.upper() != trusted_cidrs}
    if configured is not None:
        env[trusted_cidrs] = configured

    harness = tmp_path / "dashboard_gateway_harness.ps1"
    harness.write_text(_DASHBOARD_GATEWAY_HARNESS, encoding="utf-8")
    result = _run(
        [
            executable,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(harness),
            "-InstallScript",
            str(REPO_ROOT / "scripts" / "install.ps1"),
        ],
        env=env,
    )
    docker_args = result.stdout.splitlines()

    gateway_default = f"{trusted_cidrs}=172.17.0.1/32"
    assert (gateway_default in docker_args) is expect_gateway_default, docker_args
    # Docker's name-only --env form forwards the caller's value unchanged.
    assert (trusted_cidrs in docker_args) is (configured is not None), docker_args


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_powershell_native_installer_supports_persistent_docker_lifecycle(tmp_path: Path) -> None:
    powershell = _powershell_executable()
    assert powershell is not None

    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "scripts" / "install.ps1"),
            ],
            env=env,
            cwd=REPO_ROOT,
        )

        wrapper = home / ".local" / "bin" / "headroom.ps1"
        assert wrapper.exists()
        assert "__HEADROOM_INSTALL_IMAGE__" not in wrapper.read_text(encoding="utf-8")
        assert "headroom:test-image" in wrapper.read_text(encoding="utf-8")
        cmd_wrapper = home / ".local" / "bin" / "headroom.cmd"
        assert cmd_wrapper.exists()

        help_result = _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "-?",
            ],
            env=env,
        )
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "proxy",
                "--help",
            ],
            env=env,
        )
        assert "persistent-docker preset only" in help_result.stdout
        cmd_help_result = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "install", "-?"],
            env=env,
        )
        assert "persistent-docker preset only" in cmd_help_result.stdout
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "--help",
            ],
            env=env,
        )
        wrap_help = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "wrap", "--help"],
            env=env,
        )
        assert "Supported commands:" in wrap_help.stdout
        assert "copilot" not in wrap_help.stdout
        unsupported_wrap = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "wrap", "copilot", "--help"],
            env=env,
            check=False,
        )
        assert unsupported_wrap.returncode != 0
        assert "does not support 'wrap copilot'" in unsupported_wrap.stderr
        invalid_profile = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "install", "status", "--profile", ".."],
            env=env,
            check=False,
        )
        assert invalid_profile.returncode != 0
        assert "Invalid profile name '..'" in invalid_profile.stderr
        missing_profile_value = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "install", "apply", "--profile"],
            env=env,
            check=False,
        )
        assert missing_profile_value.returncode != 0
        assert "Option --profile requires a value" in missing_profile_value.stderr
        missing_proxy_port = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "proxy", "--port"],
            env=env,
            check=False,
        )
        assert missing_proxy_port.returncode != 0
        assert "Option --port requires a value" in missing_proxy_port.stderr
        invalid_proxy_port = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "proxy", "--port", "abc"],
            env=env,
            check=False,
        )
        assert invalid_proxy_port.returncode != 0
        assert "Invalid port 'abc'" in invalid_proxy_port.stderr
        missing_wrap_port = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "wrap", "claude", "--port"],
            env=env,
            check=False,
        )
        assert missing_wrap_port.returncode != 0
        assert "Option --port requires a value" in missing_wrap_port.stderr
        invalid_wrap_port = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "wrap", "claude", "--port", "abc"],
            env=env,
            check=False,
        )
        assert invalid_wrap_port.returncode != 0
        assert "Invalid port 'abc'" in invalid_wrap_port.stderr
        missing_openclaw_proxy_port = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "wrap", "openclaw", "--proxy-port"],
            env=env,
            check=False,
        )
        assert missing_openclaw_proxy_port.returncode != 0
        assert "Option --proxy-port requires a value" in missing_openclaw_proxy_port.stderr
        invalid_openclaw_proxy_port = _run(
            ["cmd.exe", "/c", str(cmd_wrapper), "wrap", "openclaw", "--proxy-port", "abc"],
            env=env,
            check=False,
        )
        assert invalid_openclaw_proxy_port.returncode != 0
        assert "Invalid port 'abc'" in invalid_openclaw_proxy_port.stderr
        for invalid_port in ("abc", "0", "65536"):
            invalid_port_result = _run(
                ["cmd.exe", "/c", str(cmd_wrapper), "install", "apply", "--port", invalid_port],
                env=env,
                check=False,
            )
            assert invalid_port_result.returncode != 0
            assert f"Invalid port '{invalid_port}'" in invalid_port_result.stderr

        port = _free_port()
        _run(
            [
                "cmd.exe",
                "/c",
                str(cmd_wrapper),
                "install",
                "apply",
                "--profile",
                "smoke",
                "--port",
                str(port),
                "--memory",
                "--no-telemetry",
                "--image",
                "fake/headroom:test",
            ],
            env=env,
        )

        manifest_path = home / ".headroom" / "deploy" / "smoke" / "manifest.json"
        state_path = home / ".headroom" / "deploy" / "smoke" / "docker-native.json"
        manifest_bytes = manifest_path.read_bytes()
        state_bytes = state_path.read_bytes()
        assert not manifest_bytes.startswith(b"\xef\xbb\xbf")
        assert not state_bytes.startswith(b"\xef\xbb\xbf")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        state = json.loads(state_bytes.decode("utf-8"))
        assert manifest["preset"] == "persistent-docker"
        assert manifest["port"] == port
        assert manifest["memory_enabled"] is True
        assert manifest["memory_db_path"] == "/tmp/headroom-home/.headroom/memory.db"
        assert manifest["telemetry_enabled"] is False
        assert state["container_name"] == "headroom-smoke"

        docker_calls = _read_fake_docker_log(env)
        help_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "--rm"] and "--entrypoint" in call and "--help" in call
        )
        assert "-it" not in help_call
        proxy_help_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "--rm"] and "-p" in call and "proxy" in call and "--help" in call
        )
        assert "-it" not in proxy_help_call
        _assert_generated_proxy_argv(proxy_help_call, 8787)
        explicit_port = _free_port()
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "proxy",
                "--port",
                str(explicit_port),
                "--host",
                "192.0.2.1",
            ],
            env=env,
        )
        explicit_call = next(
            call
            for call in reversed(_read_fake_docker_log(env))
            if call[:2] == ["run", "--rm"] and "--entrypoint" in call and "192.0.2.1" in call
        )
        _assert_generated_proxy_argv(
            explicit_call,
            explicit_port,
            ["--port", str(explicit_port), "--host", "192.0.2.1"],
        )
        install_call = next(
            call
            for call in docker_calls
            if call[:2] == ["run", "-d"]
            and "--name" in call
            and call[call.index("--name") + 1] == "headroom-smoke"
        )
        assert install_call[install_call.index("-p") + 1] == f"127.0.0.1:{port}:{port}"
        assert "/tmp/headroom-home/.headroom/memory.db" in install_call
        # Canonical filesystem contract env vars (issue #175).
        assert "HEADROOM_WORKSPACE_DIR=/tmp/headroom-home/.headroom" in install_call
        assert "HEADROOM_CONFIG_DIR=/tmp/headroom-home/.headroom/config" in install_call
        assert "HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS=172.17.0.1/32" in install_call
        assert (
            _persistent_container_env(env, "smoke")["HEADROOM_PROXY_TRUSTED_DASHBOARD_CLIENT_CIDRS"]
            == "172.17.0.1/32"
        )

        _exercise_dashboard_gateway_overrides(
            [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)],
            env,
        )

        status_result = _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "status",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        assert "Status:     running" in status_result.stdout

        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "stop",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        stopped_result = _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "status",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        assert "Status:     stopped" in stopped_result.stdout

        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "start",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        started_result = _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "status",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        assert "Status:     running" in started_result.stdout

        rejected = _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "apply",
                "--scope",
                "user",
            ],
            env=env,
            check=False,
        )
        assert rejected.returncode != 0
        assert "does not support provider/user/system mutation flags" in rejected.stderr

        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "restart",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        _run(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(wrapper),
                "install",
                "remove",
                "--profile",
                "smoke",
            ],
            env=env,
        )
        assert not manifest_path.parent.exists()
    finally:
        _cleanup_fake_docker(env)


@pytest.mark.skipif(
    os.name != "nt" or _powershell_executable() is None,
    reason="Windows PowerShell coverage runs on Windows hosts only",
)
def test_powershell_persistent_removal_reports_docker_failures(tmp_path: Path) -> None:
    powershell = _powershell_executable()
    assert powershell is not None
    run_file = [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]

    home = tmp_path / "home"
    (home / ".local").mkdir(parents=True)
    env = _build_env(home, tmp_path)
    env["HEADROOM_DOCKER_IMAGE"] = "headroom:test-image"

    try:
        _run([*run_file, str(REPO_ROOT / "scripts" / "install.ps1")], env=env, cwd=REPO_ROOT)
        wrapper = home / ".local" / "bin" / "headroom.ps1"
        _exercise_persistent_removal_failures([*run_file, str(wrapper)], env, home)
    finally:
        _cleanup_fake_docker(env)
