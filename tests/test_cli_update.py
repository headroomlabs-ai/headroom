"""Tests for the `headroom update` command + install-method detection."""

from __future__ import annotations

import os
import subprocess
import sys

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
