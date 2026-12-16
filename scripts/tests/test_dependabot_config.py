"""Guards for temporary Dependabot ignores tied to npm audit exceptions."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
TAR_IGNORE_DIRECTORIES = {"/e2e/wrap/tools"}
# The CEO-accepted 2027-03-07 extension covers only the private wrap E2E harness.
TAR_IGNORE_CUTOFF = "2027-03-07"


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
    assert sorted(found) == sorted(TAR_IGNORE_DIRECTORIES)


def test_tar_ignore_is_backed_by_time_boxed_audit_exception() -> None:
    for directory in TAR_IGNORE_DIRECTORIES:
        exceptions = json.loads(
            (ROOT / directory.lstrip("/") / "npm-audit-exceptions.json").read_text()
        )
        assert exceptions["expires"] <= TAR_IGNORE_CUTOFF
        tooling = exceptions["tooling_tar"]
        assert tooling["version"] == "7.5.22"
        assert tooling["nodes"]
