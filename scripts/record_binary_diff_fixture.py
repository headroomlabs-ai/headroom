#!/usr/bin/env python3
"""Record ``tests/fixtures/git_diff_binary_only.patch`` with ``git diff --binary``.

``data.bin`` holds the bytes 0 to 255, five times in a row, and changes to the
same bytes in reverse order. ``core.compression=0`` makes git store them as they
are, so any git and zlib version writes the same patch, and each base85 block
decodes to a 7-byte header, those bytes and a checksum.

Run:
    python scripts/record_binary_diff_fixture.py
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

FIXTURE = Path(__file__).parents[1] / "tests" / "fixtures" / "git_diff_binary_only.patch"
OLD = bytes(range(256)) * 5
NEW = OLD[::-1]


def record() -> str:
    git_diff = (
        "git -c core.compression=0 diff --no-index --no-prefix --no-color --no-ext-diff --binary"
    )
    with tempfile.TemporaryDirectory() as tmp:
        for side, content in (("a", OLD), ("b", NEW)):
            Path(tmp, side).mkdir()
            Path(tmp, side, "data.bin").write_bytes(content)
        # Exits 1 because the files differ.
        return subprocess.run(
            [*git_diff.split(), "a/data.bin", "b/data.bin"], cwd=tmp, stdout=subprocess.PIPE
        ).stdout.decode()


if __name__ == "__main__":
    FIXTURE.write_text(record(), encoding="utf-8", newline="\n")
