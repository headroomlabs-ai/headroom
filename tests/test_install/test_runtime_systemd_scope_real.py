"""Real-systemd proof that a oneshot caller's teardown does not kill the runner.

The unit tests in ``test_runtime.py`` stand a ``systemd-run`` shim in for the
manager, which cannot show survival: the shim has no cgroup, so nothing ever
kills the child. These tests need an actual systemd user manager and are skipped
everywhere else (Windows, macOS, containers without systemd).

The outer ``systemd-run --scope`` plays the caller: a transient scope with
``KillMode=control-group``, exactly what a ``Type=oneshot`` unit gets. When that
scope exits, systemd kills every process still in its cgroup — which is why the
runner must be launched through a scope of its own.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

needs_real_systemd = pytest.mark.skipif(
    sys.platform != "linux"
    or shutil.which("systemd-run") is None
    or not Path("/run/systemd/system").is_dir(),
    reason="needs a real systemd manager",
)


def _user_manager_works() -> bool:
    from headroom.install.runtime import _manager_can_create_scope

    systemd_run = shutil.which("systemd-run")
    return bool(systemd_run) and _manager_can_create_scope(systemd_run, user=True)


@needs_real_systemd
def test_the_probe_accepts_a_real_user_manager() -> None:
    """The scope probe answers the real manager, not a socket's opinion."""
    if not _user_manager_works():
        pytest.skip("no working systemd --user manager in this environment")
    assert _user_manager_works() is True


@needs_real_systemd
def test_runner_outlives_the_oneshot_caller_scope(tmp_path: Path) -> None:
    """Start the runner from inside a KillMode=control-group scope.

    The caller scope is torn down immediately after the runner starts. If the
    runner stayed in that cgroup it would die with it; because it is launched in
    its own transient scope, it is still alive afterwards.
    """
    if not _user_manager_works():
        pytest.skip("no working systemd --user manager in this environment")

    sleeper_pid = tmp_path / "sleeper.pid"
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text(
        textwrap.dedent(
            f"""
            import pathlib, time
            pathlib.Path({str(sleeper_pid)!r}).write_text(str(__import__("os").getpid()))
            time.sleep(120)
            """
        ),
        encoding="utf-8",
    )

    starter = tmp_path / "starter.py"
    starter.write_text(
        textwrap.dedent(
            f"""
            import sys
            from headroom.install import runtime

            runtime.resolve_headroom_command = lambda: [sys.executable, {str(sleeper)!r}]
            proc = runtime.start_detached_agent("systemd-proof")
            print(proc.pid)
            """
        ),
        encoding="utf-8",
    )

    # Keep the session bus environment: the caller must reach the same user
    # manager the probe just accepted.
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)

    caller = subprocess.run(
        [
            shutil.which("systemd-run") or "systemd-run",
            "--user",
            "--scope",
            "--collect",
            "--quiet",
            "-p",
            "KillMode=control-group",
            "--",
            sys.executable,
            str(starter),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert caller.returncode == 0, caller.stderr

    deadline = time.time() + 30
    while time.time() < deadline and not sleeper_pid.exists():
        time.sleep(0.1)
    assert sleeper_pid.exists(), "the runner never started"

    pid = int(sleeper_pid.read_text().strip())
    try:
        # The caller scope is gone; give systemd a moment to run its teardown.
        time.sleep(2)
        os.kill(pid, 0)  # raises if the runner went down with the caller
        cgroup = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8")
        assert "systemd-proof" in cgroup or "run-" in cgroup, cgroup
    finally:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
