"""Guards for temporary Dependabot ignores tied to npm audit exceptions."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
# Each directory keeps its own hard cutoff: the 2027-03-07 extension is E2E-only.
TAR_IGNORE_CUTOFFS = {"/plugins/opencode": "2026-12-15", "/e2e/wrap/tools": "2027-03-07"}


def _directories(update: dict) -> list[str]:
    if "directory" in update:
        return [update["directory"]]
    return list(update.get("directories", []))


def _tar_ignore_directories() -> list[str]:
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
    found: list[str] = []
    for update in config["updates"]:
        for rule in update.get("ignore", []):
            if rule.get("dependency-name") == "tar":
                assert update["package-ecosystem"] == "npm"
                assert rule.get("versions") == [">=8.0.0"]
                found.extend(_directories(update))
    return found


def test_tar_ignore_only_covers_approved_tooling_directories() -> None:
    found = _tar_ignore_directories()
    assert sorted(found) == sorted(TAR_IGNORE_CUTOFFS)


def test_tar_ignore_is_backed_by_time_boxed_audit_exception() -> None:
    for directory, cutoff in TAR_IGNORE_CUTOFFS.items():
        exceptions = json.loads(
            (ROOT / directory.lstrip("/") / "npm-audit-exceptions.json").read_text()
        )
        assert exceptions["expires"] <= cutoff
        tooling = exceptions["tooling_tar"]
        assert tooling["version"] == "7.5.22"
        assert tooling["nodes"]
