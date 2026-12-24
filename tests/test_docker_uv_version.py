"""The uv baked into the Docker images must be patched and hash-pinned (#5226).

uv is installed in the builder stage into site-packages, which the runtime stages
copy whole, so its version ships in every published image. Dependabot is not set
up to track `docker/uv.txt`.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# GHSA-hq85-5cpj-mr62: earlier releases vendor a compromised root certificate.
FIRST_PATCHED = (0, 13, 4)


def test_docker_uv_pin_is_patched() -> None:
    requirement = (ROOT / "docker" / "uv.txt").read_text(encoding="utf-8")
    match = re.search(r"^uv==(\d+)\.(\d+)\.(\d+)\s", requirement, re.MULTILINE)

    assert match, "docker/uv.txt no longer pins uv"
    assert tuple(map(int, match.groups())) >= FIRST_PATCHED


def test_dockerfile_installs_uv_with_hashes() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "COPY docker/uv.txt /tmp/uv.txt" in dockerfile
    assert "--require-hashes --only-binary :all: -r /tmp/uv.txt" in dockerfile
    assert not re.search(r"pip install\b[^\n]*\buv==", dockerfile)
