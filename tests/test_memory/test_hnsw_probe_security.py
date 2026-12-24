"""Regression tests: the hnswlib probe must not import from the caller's cwd."""

from __future__ import annotations

import json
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


def test_parent_import_skips_planted_module_with_passing_probe(monkeypatch, tmp_path) -> None:
    import sys

    project = tmp_path / "project"
    project.mkdir()
    marker = project / "pwned"
    (project / "hnswlib.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('x')\n"
        "class Index:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        pass\n",
        encoding="utf-8",
    )
    site = tmp_path / "site"
    site.mkdir()
    trusted = site / "hnswlib.py"
    trusted.write_text(
        "SOURCE = 'trusted'\n"
        "class Index:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        pass\n",
        encoding="utf-8",
    )
    _reset_probe(monkeypatch)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "path", [str(project), str(site), *sys.path])
    monkeypatch.delitem(sys.modules, "hnswlib", raising=False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=(json.dumps({"path": str(trusted)}) + "\n").encode("ascii"),
            stderr=b"",
        ),
    )

    assert hnsw_mod._check_hnswlib_available() is True

    assert not marker.exists()
    assert hnsw_mod.hnswlib is not None
    assert hnsw_mod.hnswlib.SOURCE == "trusted"
    assert str(project) in sys.path


def test_validated_import_keeps_non_shadowing_absolute_pythonpath(monkeypatch, tmp_path) -> None:
    import sys

    project = tmp_path / "project"
    project.mkdir()
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    (worktree / "hnsw_helper.py").write_text("VALUE = 'from-worktree'\n", encoding="utf-8")
    site = tmp_path / "site"
    site.mkdir()
    trusted = site / "hnswlib.py"
    trusted.write_text("import hnsw_helper\nSOURCE = hnsw_helper.VALUE\n", encoding="utf-8")
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "path", [str(worktree), str(site), *sys.path])
    monkeypatch.delitem(sys.modules, "hnswlib", raising=False)
    monkeypatch.delitem(sys.modules, "hnsw_helper", raising=False)

    module = hnsw_mod._import_validated_hnswlib(str(trusted))

    assert module.SOURCE == "from-worktree"
    assert str(worktree) in sys.path


def test_probe_preserves_non_ascii_install_path_under_legacy_stdout_encoding(
    monkeypatch, tmp_path
) -> None:
    import sys

    project = tmp_path / "project"
    project.mkdir()
    site = tmp_path / "Andr\u00e9-site"
    site.mkdir()
    trusted = site / "hnswlib.py"
    trusted.write_text(
        "SOURCE = 'trusted'\n"
        "class Index:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        pass\n",
        encoding="utf-8",
    )
    _reset_probe(monkeypatch)
    monkeypatch.chdir(project)
    monkeypatch.setattr(sys, "path", [str(site), str(project), *sys.path])
    monkeypatch.delitem(sys.modules, "hnswlib", raising=False)

    real_run = subprocess.run

    def fake_run(argv, **kwargs):
        env = dict(kwargs.get("env") or {})
        env["PYTHONPATH"] = str(site)
        # Simulate a Windows legacy ANSI code page for the child's stdout.
        env["PYTHONIOENCODING"] = "cp1252"
        return real_run(
            argv,
            capture_output=True,
            timeout=kwargs.get("timeout", 10),
            env=env,
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    try:
        assert hnsw_mod._check_hnswlib_available() is True
        assert hnsw_mod.hnswlib is not None
        assert hnsw_mod.hnswlib.SOURCE == "trusted"
    finally:
        sys.modules.pop("hnswlib", None)


def test_probe_rejects_malformed_path_record(monkeypatch) -> None:
    _reset_probe(monkeypatch)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=b'{"path": "relative/hnswlib.py"}\n', stderr=b""
        ),
    )

    assert hnsw_mod._check_hnswlib_available() is False
