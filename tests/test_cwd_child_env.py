"""Regression tests: Headroom Python children sanitize PYTHONPATH."""

from __future__ import annotations

import os
import sys

from headroom._subprocess import python_child_env


def test_python_child_env_drops_relative_and_keeps_absolute():
    env = python_child_env(
        {"PATH": "/bin", "PYTHONPATH": os.pathsep.join([".", "src", "", "/opt/worktree"])}
    )
    assert env["PYTHONPATH"] == "/opt/worktree"
    assert env["PATH"] == "/bin"


def test_python_child_env_omits_pythonpath_when_all_relative():
    env = python_child_env({"PYTHONPATH": os.pathsep.join([".", "src", ""])})
    assert "PYTHONPATH" not in env


def test_python_child_env_strict_drops_absolute():
    env = python_child_env({"PYTHONPATH": "/opt/worktree", "KEEP": "1"}, strict_pythonpath=True)
    assert "PYTHONPATH" not in env
    assert env["KEEP"] == "1"


def test_python_child_env_default_reads_os_environ(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([".", "/opt/plugin"]))
    assert python_child_env()["PYTHONPATH"] == "/opt/plugin"


def test_suite_runner_proxy_env_sanitizes_pythonpath(monkeypatch):
    import headroom.evals.suite_runner as suite_runner

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([".", "/opt/worktree"]))
    captured: dict[str, object] = {}

    class _Proc:
        def poll(self):
            return None

        def kill(self):
            pass

    def fake_popen(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["env"] = kwargs["env"]
        return _Proc()

    monkeypatch.setattr(suite_runner.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(suite_runner, "_check_proxy", lambda port: True)

    proc = suite_runner._start_proxy(8787)

    assert proc is not None
    assert captured["argv"][:4] == [sys.executable, "-P", "-m", "headroom.proxy.server"]
    assert captured["env"]["PYTHONPATH"] == "/opt/worktree"
