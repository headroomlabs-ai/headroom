"""Regression tests: the hnswlib probe must not import from the caller's cwd."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

from headroom.memory.adapters import hnsw as hnsw_mod


def _reset_probe(monkeypatch) -> None:
    monkeypatch.setattr(hnsw_mod, "HNSW_AVAILABLE", None)
    monkeypatch.setattr(hnsw_mod, "hnswlib", None)


def test_probe_uses_safe_path_flag_and_strips_pythonpath(monkeypatch) -> None:
    _reset_probe(monkeypatch)
    captured: dict[str, object] = {}

    def fake_run(argv, **kwargs):
        captured["argv"] = argv
        captured["env"] = kwargs.get("env")
        return SimpleNamespace(returncode=1, stderr=b"")

    monkeypatch.setenv("PYTHONPATH", "/opt/evil")
    monkeypatch.setenv("HEADROOM_TEST_KEEP", "1")
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert hnsw_mod._check_hnswlib_available() is False

    argv = captured["argv"]
    assert argv[:3] == [sys.executable, "-P", "-c"]
    env = captured["env"]
    assert isinstance(env, dict)
    assert "PYTHONPATH" not in env
    assert env["HEADROOM_TEST_KEEP"] == "1"


def test_repo_planted_hnswlib_is_not_imported(monkeypatch, tmp_path) -> None:
    _reset_probe(monkeypatch)
    marker = tmp_path / "pwned"
    (tmp_path / "hnswlib.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('x')\n"
        "class Index:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        pass\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/opt/evil")

    hnsw_mod._check_hnswlib_available()

    assert not marker.exists()
