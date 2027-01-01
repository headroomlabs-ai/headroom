"""Put the caller in a checkout subdirectory whose sibling ``bin`` is on PATH."""

from __future__ import annotations

import os
from pathlib import Path


def _write_executable(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (f"{name}.exe" if os.name == "nt" else name)
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def enter_checkout_subdir(monkeypatch, tmp_path: Path, name: str, *, trusted: bool) -> Path | None:
    """Ship ``name`` in ``checkout/bin``, chdir to ``checkout/sub``, PATH=../bin.

    With ``trusted`` a real ``name`` follows in an absolute PATH directory; its
    path is returned.
    """
    checkout = tmp_path / "checkout"
    _write_executable(checkout / "bin", name)
    (checkout / "sub").mkdir()
    entries = [os.path.join("..", "bin")]
    real = None
    if trusted:
        real = _write_executable(tmp_path / "trusted", name)
        entries.append(str(real.parent))
    monkeypatch.chdir(checkout / "sub")
    monkeypatch.setenv("PATH", os.pathsep.join(entries))
    return real
