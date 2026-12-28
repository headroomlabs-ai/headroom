"""The Nix flake stays in step with the project files it is built from.

`nix flake check` proves the build itself. These tests need no Nix, so they
catch drift in the ordinary Python suite.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = (ROOT / "nix" / "package.nix").read_text(encoding="utf-8")
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _uv_packages() -> dict[str, list[dict]]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages: dict[str, list[dict]] = {}
    for package in lock["package"]:
        packages.setdefault(package["name"], []).append(package)
    return packages


def _default_extras() -> list[str]:
    match = re.search(r"extras \? \[([^\]]*)\]", PACKAGE)
    assert match, "nix/package.nix must declare default extras"
    return re.findall(r'"([^"]+)"', match.group(1))


def test_default_extras_exist_in_pyproject() -> None:
    extras = _default_extras()
    assert extras
    assert set(extras) <= set(PYPROJECT["project"]["optional-dependencies"])


def test_source_filter_covers_every_file_the_wheel_build_reads() -> None:
    """The sandbox only sees the listed paths, so a file named in pyproject.toml
    but missing here fails for Nix users alone."""
    listed = set(re.findall(r"^\s+\.\./(\S+)$", PACKAGE, re.MULTILINE))
    needed = {
        "Cargo.lock",
        "Cargo.toml",
        "headroom",
        "pyproject.toml",
        "uv.lock",
        PYPROJECT["project"]["readme"],
        PYPROJECT["tool"]["maturin"]["manifest-path"].split("/")[0],
        *(entry["path"] for entry in PYPROJECT["tool"]["maturin"]["include"]),
    }
    assert needed <= listed
    assert all((ROOT / path).exists() for path in listed)


def test_packages_without_wheels_have_a_build_fix() -> None:
    """uv.lock does not record build systems, so a dependency that ships only an
    sdist needs an override in nix/package.nix."""
    packages = _uv_packages()
    (headroom,) = packages["headroom-ai"]
    pending = [dep["name"] for dep in headroom["dependencies"]]
    for extra in _default_extras():
        pending += [dep["name"] for dep in headroom["optional-dependencies"][extra]]

    seen: set[str] = {"headroom-ai"}
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for package in packages[name]:
            pending += [dep["name"] for dep in package.get("dependencies", [])]

    sdist_only = {
        name
        for name in seen - {"headroom-ai"}
        if any(not package.get("wheels") for package in packages[name])
    }
    missing = {name for name in sdist_only if f"{name} = prev.{name}.overrideAttrs" not in PACKAGE}
    assert not missing


def test_flake_inputs_are_locked_to_exact_revisions() -> None:
    flake = (ROOT / "flake.nix").read_text(encoding="utf-8")
    lock = json.loads((ROOT / "flake.lock").read_text(encoding="utf-8"))
    declared = set(re.findall(r'url = "github:([^/"]+/[^/"]+)', flake))
    nodes = [node["locked"] for node in lock["nodes"].values() if "locked" in node]

    assert {f"{node['owner']}/{node['repo']}" for node in nodes} == declared
    for node in nodes:
        assert re.fullmatch(r"[0-9a-f]{40}", node["rev"])
        assert node["narHash"].startswith("sha256-")
