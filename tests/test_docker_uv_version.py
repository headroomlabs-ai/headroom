"""The uv baked into the Docker images must not carry a known advisory (#5226).

uv is installed in the builder stage into site-packages, which the runtime stages
copy whole, so its version ships in every published image. Dependabot does not
track the `UV_VERSION` build arg.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# GHSA-hq85-5cpj-mr62: earlier releases vendor a compromised root certificate.
FIRST_PATCHED = (0, 13, 4)


def test_dockerfile_uv_version_is_patched() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    match = re.search(r"^ARG UV_VERSION=(\d+)\.(\d+)\.(\d+)\s*$", dockerfile, re.MULTILINE)

    assert match, "Dockerfile no longer declares a default UV_VERSION"
    assert tuple(map(int, match.groups())) >= FIRST_PATCHED
