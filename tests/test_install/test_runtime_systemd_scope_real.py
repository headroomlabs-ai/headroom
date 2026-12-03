"""Real-systemd proof that a oneshot caller's teardown does not kill the runner.

The unit tests in ``test_runtime.py`` stand a ``systemd-run`` shim in for the
manager, which cannot show survival: the shim has no cgroup, so nothing ever
kills the child. These tests need an actual systemd user manager and are skipped
everywhere else (Windows, macOS, containers without systemd).

The caller is a *named* transient oneshot service with
``KillMode=control-group`` — the same shape ``headroom init hook ensure`` gets
from a user timer. When that unit finishes, systemd kills every process still in
its cgroup, which is why the runner must be launched through a scope of its own.
The assertion is on the cgroup relationship, not on a name substring: an outer
``systemd-run --scope`` caller would itself live in a ``run-*.scope``, so ``run-``
alone proves nothing.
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


def _cgroup_path(pid: int) -> str:
    """Unified-hierarchy cgroup path for ``pid`` (``0::/…`` line of /proc)."""
    for line in Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8").splitlines():
        if line.startswith("0::"):
            return line[3:]
    raise AssertionError(f"no unified cgroup entry for pid {pid}")


def _unit_active_state(unit: str) -> str:
    result = subprocess.run(
        ["systemctl", "--user", "show", "--property=ActiveState", "--value", unit],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    return result.stdout.strip()


@needs_real_systemd
def test_the_probe_accepts_a_real_user_manager() -> None:
    """The scope probe answers the real manager, not a socket's opinion."""
    if not _user_manager_works():
        pytest.skip("no working systemd --user manager in this environment")
    assert _user_manager_works() is True


@needs_real_systemd
def test_runner_outlives_the_oneshot_caller_scope(tmp_path: Path) -> None:
    """Start the runner from inside a named transient oneshot service.

    The caller unit is allowed to finish and be torn down; then the runner must
    still be alive and in a cgroup that is neither the caller's nor nested under
    it. That distinguishes "escaped into its own scope" from "still in the
    caller's cgroup, which has not been collected yet".
    """
    if not _user_manager_works():
        pytest.skip("no working systemd --user manager in this environment")

    unit = f"headroom-scope-proof-{os.getpid()}-{time.time_ns()}"
    sleeper_pid = tmp_path / "sleeper.pid"
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text(
        textwrap.dedent(
            f"""
            import os, pathlib, time
            pathlib.Path({str(sleeper_pid)!r}).write_text(str(os.getpid()))
            time.sleep(120)
            """
        ),
        encoding="utf-8",
    )

    caller_cgroup_file = tmp_path / "caller.cgroup"
    starter = tmp_path / "starter.py"
    starter.write_text(
        textwrap.dedent(
            f"""
            import pathlib, sys
            from headroom.install import runtime

            lines = pathlib.Path("/proc/self/cgroup").read_text().splitlines()
            pathlib.Path({str(caller_cgroup_file)!r}).write_text(
                next(line[3:] for line in lines if line.startswith("0::"))
            )
            runtime.resolve_headroom_command = lambda: [sys.executable, {str(sleeper)!r}]
            runtime.start_detached_agent("systemd-proof")
            """
        ),
        encoding="utf-8",
    )

    # Keep the session bus environment: the caller must reach the same user
    # manager the probe just accepted.
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)

    try:
        caller = subprocess.run(
            [
                shutil.which("systemd-run") or "systemd-run",
                "--user",
                f"--unit={unit}",
                "--property=Type=oneshot",
                "--property=KillMode=control-group",
                "--wait",
                "--quiet",
                "--",
                sys.executable,
                str(starter),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert caller.returncode == 0, caller.stderr

        # The starter really ran inside the named oneshot unit, and that unit is
        # now done: nothing is holding the caller's cgroup open for it.
        caller_cgroup = caller_cgroup_file.read_text(encoding="utf-8").strip()
        assert unit in caller_cgroup, caller_cgroup
        assert _unit_active_state(unit) in {"inactive", "failed", ""}

        deadline = time.time() + 30
        while time.time() < deadline and not sleeper_pid.exists():
            time.sleep(0.1)
        assert sleeper_pid.exists(), "the runner never started"

        pid = int(sleeper_pid.read_text().strip())
    finally:
        subprocess.run(
            ["systemctl", "--user", "reset-failed", unit],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    try:
        runner_cgroup = _cgroup_path(pid)
        assert runner_cgroup != caller_cgroup, f"runner stayed in the caller: {runner_cgroup}"
        assert not runner_cgroup.startswith(caller_cgroup.rstrip("/") + "/"), (
            f"runner is nested under the caller ({runner_cgroup} in {caller_cgroup})"
        )
        assert unit not in runner_cgroup, runner_cgroup
        assert "run-" in runner_cgroup, f"runner is not in a transient scope: {runner_cgroup}"
        # Alive after the caller's teardown, not merely reparented to init.
        os.kill(pid, 0)
    finally:
        try:
            os.kill(pid, 9)
        except OSError:
            pass
