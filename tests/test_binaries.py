"""Unit tests for headroom.binaries — the lazy fetcher for bundled CLI tools.

No network access. A fake urlopen serves bytes from an in-memory fixture.
"""

from __future__ import annotations

import hashlib
import io
import ntpath
import os
import ssl
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from headroom import binaries

# -------- Fixtures -------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _clear_caches(monkeypatch, tmp_path):
    """Isolate every test from global state: cache dir, platform lru_cache, env."""
    binaries.detect_platform.cache_clear()
    binaries._registry.cache_clear()
    # Null the shipped SHA-256 pins so mechanics tests can serve small mock
    # archives (whose digests won't match production pins); the verification
    # tests below set their own pin explicitly.
    for _tool in binaries._registry().get("tools", {}).values():
        for _asset in _tool.get("assets", {}).values():
            _asset["sha256"] = None
    monkeypatch.setenv("HEADROOM_BINARIES_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HEADROOM_BINARIES_MIRROR", raising=False)
    monkeypatch.delenv("HEADROOM_BINARIES_OFFLINE", raising=False)
    # Verification fails closed on a nulled (unpinned) asset, so mechanics
    # tests opt into the escape hatch via the `allow_unverified` fixture; a
    # developer's exported value must not leak in and mask the guard.
    monkeypatch.delenv("HEADROOM_BINARIES_ALLOW_UNVERIFIED", raising=False)
    yield
    binaries.detect_platform.cache_clear()
    binaries._registry.cache_clear()


def _set_platform(monkeypatch, *, sys_plat: str, machine: str, musl: bool = False):
    monkeypatch.setattr(sys, "platform", sys_plat)
    monkeypatch.setattr("platform.machine", lambda: machine)
    monkeypatch.setattr(binaries, "_is_musl", lambda: musl)
    binaries.detect_platform.cache_clear()


def _make_tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _make_zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, data: bytes):
        self._data = data
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n: int = -1) -> bytes:
        if n < 0 or n >= len(self._data):
            chunk, self._data = self._data, b""
            return chunk
        chunk, self._data = self._data[:n], self._data[n:]
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def allow_unverified(monkeypatch):
    """Opt out of SHA-256 verification for tests about fetch/extract mechanics.

    The autouse fixture nulls the shipped pins so these tests can serve small
    mock archives; without the escape hatch every such fetch is refused as
    unpinned, which is the point of `test_unpinned_*` below.
    """
    monkeypatch.setenv("HEADROOM_BINARIES_ALLOW_UNVERIFIED", "1")


@pytest.fixture
def fake_urlopen(monkeypatch):
    """Install a fake urllib.request.urlopen that serves registered URLs."""
    served: dict[str, bytes] = {}

    def fake(req, timeout=None, context=None):  # noqa: ARG001
        url = req.full_url if hasattr(req, "full_url") else req
        if url not in served:
            raise AssertionError(f"unexpected fetch for {url}")
        return _FakeResponse(served[url])

    monkeypatch.setattr(binaries.urllib.request, "urlopen", fake)
    return served


# -------- Platform detection --------------------------------------------- #


def test_detect_platform_linux_gnu(monkeypatch):
    _set_platform(monkeypatch, sys_plat="linux", machine="x86_64", musl=False)
    p = binaries.detect_platform()
    assert p == binaries.PlatformKey("linux", "x86_64", "gnu")
    assert p.key() == "linux-x86_64-gnu"


def test_detect_platform_linux_musl(monkeypatch):
    _set_platform(monkeypatch, sys_plat="linux", machine="aarch64", musl=True)
    assert binaries.detect_platform().key() == "linux-aarch64-musl"


def test_detect_platform_darwin_arm64(monkeypatch):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    assert binaries.detect_platform().key() == "darwin-aarch64"


def test_detect_platform_windows_amd64(monkeypatch):
    _set_platform(monkeypatch, sys_plat="win32", machine="AMD64")
    assert binaries.detect_platform().key() == "windows-x86_64"


# -------- Cache dir ------------------------------------------------------ #


def test_cache_dir_respects_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("HEADROOM_BINARIES_CACHE", str(tmp_path / "custom"))
    assert binaries.cache_dir() == (tmp_path / "custom").resolve()


# -------- Registry / asset resolution ------------------------------------ #


def test_unsupported_platform_raises(monkeypatch):
    _set_platform(monkeypatch, sys_plat="linux", machine="riscv64")
    with pytest.raises(binaries.PlatformNotSupported):
        binaries._asset_for_platform("difft", binaries.detect_platform())


def test_pypi_only_tool_raises_with_helpful_message(monkeypatch):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    with pytest.raises(binaries.PlatformNotSupported) as exc:
        binaries._asset_for_platform("ast-grep", binaries.detect_platform())
    assert "pip install headroom-ai" in str(exc.value)


def test_unknown_tool_raises_key_error():
    with pytest.raises(KeyError):
        binaries._tool_entry("not-a-real-tool")


# -------- which / resolve with PATH hits --------------------------------- #


def test_which_finds_on_path(monkeypatch, tmp_path):
    fake_bin = tmp_path / "difft"
    fake_bin.write_text("#!/bin/sh\necho ok\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(
        binaries.shutil, "which", lambda name: str(fake_bin) if name == "difft" else None
    )
    # Because the tool is on PATH, which() returns its path without fetching.
    assert binaries.which("difft") == fake_bin


def test_which_returns_none_when_not_cached(monkeypatch):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    assert binaries.which("difft") is None


def test_resolve_honors_path(monkeypatch, tmp_path):
    fake_bin = tmp_path / "scc"
    fake_bin.write_text("")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(
        binaries.shutil, "which", lambda name: str(fake_bin) if name == "scc" else None
    )
    assert binaries.resolve("scc") == fake_bin


def _plant_in_cwd(monkeypatch, tmp_path, name: str) -> None:
    """Put an executable `name` in a fresh cwd and make PATH resolve it there."""
    project = tmp_path / "project"
    project.mkdir()
    planted = project / name
    planted.write_text("#!/bin/sh\n")
    planted.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", ".")
    monkeypatch.setattr(binaries.sys, "prefix", str(tmp_path / "venv"))


def test_which_ignores_a_tool_in_the_current_directory(monkeypatch, tmp_path):
    _plant_in_cwd(monkeypatch, tmp_path, "difft")
    assert binaries.which("difft") is None


def test_resolve_ignores_a_tool_in_the_current_directory(monkeypatch, tmp_path):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    _plant_in_cwd(monkeypatch, tmp_path, "difft")
    monkeypatch.setenv("HEADROOM_BINARIES_OFFLINE", "1")
    with pytest.raises(binaries.OfflineError):
        binaries.resolve("difft")


def test_status_does_not_report_a_cwd_tool_as_on_path(monkeypatch, tmp_path):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    _plant_in_cwd(monkeypatch, tmp_path, "difft")
    row = next(r for r in binaries.status() if r["tool"] == "difft")
    assert row["state"] == "missing"
    assert row["path"] is None


def test_which_accepts_explicit_absolute_path_inside_project_venv(monkeypatch, tmp_path):
    project = tmp_path / "project"
    venv_bin = project / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    tool = venv_bin / "aider"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(venv_bin))

    found = binaries.which_outside_cwd("aider")
    assert found is not None
    assert found.samefile(tool)


def test_which_accepts_explicit_absolute_path_from_root_cwd(monkeypatch, tmp_path):
    bin_dir = tmp_path / "system-bin"
    bin_dir.mkdir()
    tool = bin_dir / "headroom-tool"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.chdir(Path("/"))
    monkeypatch.setenv("PATH", str(bin_dir))

    found = binaries.which_outside_cwd("headroom-tool")
    assert found is not None
    assert found.samefile(tool)


def test_which_rejects_absolute_path_entry_equal_to_cwd(monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    tool = project / "difft"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(project))

    assert binaries.which_outside_cwd("difft") is None


def test_which_skips_relative_path_entry_inside_cwd(monkeypatch, tmp_path):
    project = tmp_path / "project"
    bindir = project / "bin"
    bindir.mkdir(parents=True)
    tool = bindir / "difft"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", "bin")

    assert binaries.which_outside_cwd("difft") is None


@pytest.mark.parametrize("trusted_on_path", [True, False])
@pytest.mark.parametrize(
    "relative", [os.path.join("..", "bin"), os.path.join("..", "sub", "..", "bin")]
)
def test_which_skips_relative_path_entry_above_cwd(
    monkeypatch, tmp_path, relative, trusted_on_path
):
    """From a checkout's subdirectory, ``../bin`` is still the checkout's code."""
    checkout = tmp_path / "checkout"
    sub = checkout / "sub"
    sub.mkdir(parents=True)
    trusted_dir = tmp_path / "trusted"
    for directory in (checkout / "bin", trusted_dir):
        directory.mkdir()
        tool = directory / "claude"
        tool.write_text("#!/bin/sh\n")
        tool.chmod(0o755)
    monkeypatch.chdir(sub)
    entries = [relative, "", *([str(trusted_dir)] if trusted_on_path else [])]
    monkeypatch.setenv("PATH", os.pathsep.join(entries))

    expected = trusted_dir / "claude" if trusted_on_path else None
    assert binaries.which_outside_cwd("claude") == expected


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("", False),
        (".", False),
        ("..\\bin", False),
        ("C:bin", False),
        ("\\bin", False),
        ("C:\\bin", True),
        ("\\\\server\\share\\bin", True),
    ],
)
def test_windows_path_entry_needs_a_drive_and_a_root(monkeypatch, entry, expected):
    monkeypatch.setattr(binaries, "os", SimpleNamespace(name="nt", path=ntpath))
    assert binaries._is_absolute_dir(entry) is expected


def test_which_uses_defpath_when_path_unset_after_cwd_hit(monkeypatch, tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    tool = bindir / "difft"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.delenv("PATH", raising=False)
    monkeypatch.setattr(binaries.os, "defpath", str(bindir))
    monkeypatch.setattr(binaries.shutil, "which", lambda name: "./difft")

    found = binaries.which_outside_cwd("difft")
    assert found is not None
    assert found.samefile(tool)


def test_which_rejects_cwd_path_entry_on_samefile_error(monkeypatch, tmp_path):
    _plant_in_cwd(monkeypatch, tmp_path, "difft")
    monkeypatch.setenv("PATH", str(tmp_path / "project"))

    def _samefile_error(a, b):
        raise OSError("transient stat failure")

    monkeypatch.setattr(binaries.os.path, "samefile", _samefile_error)

    assert binaries.which_outside_cwd("difft") is None


def test_which_skips_a_cwd_hit_and_finds_the_next_path_entry(monkeypatch, tmp_path):
    _plant_in_cwd(monkeypatch, tmp_path, "difft")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tool = bin_dir / "difft"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(bin_dir)]))
    assert binaries.which("difft") == tool
    row = next(r for r in binaries.status() if r["tool"] == "difft")
    assert (row["state"], row["path"]) == ("on-path", str(tool))


def test_which_skips_a_cwd_hit_with_windows_lookup_rules(monkeypatch, tmp_path):
    """On Windows shutil.which() checks the cwd before every PATH it is given."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "difft.exe").write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    installed = bin_dir / "difft.exe"
    installed.write_text("")
    installed.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setattr(binaries.sys, "platform", "win32")
    monkeypatch.setattr(binaries.sys, "prefix", str(tmp_path / "venv"))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("PATHEXT", ".exe")
    monkeypatch.setattr(
        binaries.shutil, "which", lambda name, path=None: os.path.join(".", f"{name}.exe")
    )
    assert binaries.which_outside_cwd("difft") == installed


def test_status_reports_a_tool_in_the_interpreter_scripts_dir(monkeypatch, tmp_path):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setenv("PATH", "/no-such-bin")
    scripts = tmp_path / "venv" / "bin"
    scripts.mkdir(parents=True)
    (scripts / "difft").write_text("#!/bin/sh\n")
    (scripts / "difft").chmod(0o755)
    monkeypatch.setattr(binaries.sys, "prefix", str(tmp_path / "venv"))
    row = next(r for r in binaries.status() if r["tool"] == "difft")
    assert (row["state"], row["path"]) == ("on-path", str(scripts / "difft"))


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX execute bit")
def test_status_ignores_a_non_executable_file_in_the_scripts_dir(monkeypatch, tmp_path):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setenv("PATH", "/no-such-bin")
    scripts = tmp_path / "venv" / "bin"
    scripts.mkdir(parents=True)
    (scripts / "difft").write_text("not a program\n")
    (scripts / "difft").chmod(0o644)
    monkeypatch.setattr(binaries.sys, "prefix", str(tmp_path / "venv"))
    assert binaries.which("difft") is None
    row = next(r for r in binaries.status() if r["tool"] == "difft")
    assert (row["state"], row["path"]) == ("missing", None)


def test_which_keeps_a_tool_on_path_outside_the_current_directory(monkeypatch, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tool = bin_dir / "difft"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert binaries.which("difft") == tool


# -------- Offline / mirror / fetch behavior ------------------------------ #


def test_offline_error_when_fetch_required(monkeypatch):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    monkeypatch.setenv("HEADROOM_BINARIES_OFFLINE", "1")
    with pytest.raises(binaries.OfflineError):
        binaries.resolve("difft")


def test_mirror_substitution(monkeypatch):
    monkeypatch.setenv("HEADROOM_BINARIES_MIRROR", "https://mirror.example.com/gh")
    out = binaries._mirror_url(
        "https://github.com/Wilfred/difftastic/releases/download/0.64.0/x.tar.gz"
    )
    assert (
        out == "https://mirror.example.com/gh/Wilfred/difftastic/releases/download/0.64.0/x.tar.gz"
    )
    # Non-matching URLs are left alone.
    assert binaries._mirror_url("https://example.com/x") == "https://example.com/x"


def test_download_wraps_tls_context_error_and_preserves_cause(monkeypatch, tmp_path):
    error = ssl.SSLError("invalid configured certificate bundle")
    monkeypatch.setattr(
        binaries,
        "_ssl_context",
        lambda: (_ for _ in ()).throw(error),
    )

    with pytest.raises(binaries.BinaryFetchError, match="failed to configure TLS trust") as exc:
        binaries._download("https://example.invalid/tool.tar.gz", tmp_path / "tool.tar.gz")

    assert exc.value.__cause__ is error


def test_mirror_url_with_query_params_strips_them_from_download_filename(
    monkeypatch, fake_urlopen, allow_unverified
):
    """Mirror URLs with `?token=...` must not leak into the download filename.

    Regression test for the case where `Path(url).name` gave
    `difft.tar.gz?token=abc`, which broke `.endswith(".tar.gz")` detection
    and resulted in a raw archive being copied as an "executable."
    """
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    archive = _make_tar_gz({"difft": b"ok"})
    tokened_url = (
        "https://github.com/Wilfred/difftastic/releases/download/0.64.0/"
        "difft-aarch64-apple-darwin.tar.gz?token=abc&sig=xyz"
    )
    # Override the registry URL for this test.
    reg = binaries._registry()
    asset = reg["tools"]["difft"]["assets"]["darwin-aarch64"]
    original_url = asset["url"]
    asset["url"] = tokened_url
    fake_urlopen[tokened_url] = archive
    try:
        path = binaries.resolve("difft")
        assert path.exists()
        assert path.read_bytes() == b"ok"
    finally:
        asset["url"] = original_url


def test_fetch_extract_and_cache_tar_gz(monkeypatch, fake_urlopen, tmp_path, allow_unverified):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)

    payload = b"#!/bin/sh\necho fake-difft\n"
    archive = _make_tar_gz({"difft-0.64.0/difft": payload})
    url = "https://github.com/Wilfred/difftastic/releases/download/0.64.0/difft-aarch64-apple-darwin.tar.gz"
    fake_urlopen[url] = archive

    path = binaries.resolve("difft")
    assert path.exists()
    assert path.read_bytes() == payload
    # Second call should use cache (no further fetch).
    fake_urlopen.pop(url)  # remove so a refetch would error
    path2 = binaries.resolve("difft")
    assert path2 == path


def test_fetch_extract_zip(monkeypatch, fake_urlopen, allow_unverified):
    _set_platform(monkeypatch, sys_plat="win32", machine="AMD64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    payload = b"MZfake"
    archive = _make_zip({"scc.exe": payload})
    url = "https://github.com/boyter/scc/releases/download/v3.5.0/scc_Windows_x86_64.zip"
    fake_urlopen[url] = archive

    path = binaries.resolve("scc")
    assert path.exists()
    assert path.name.endswith("scc.exe")
    assert path.read_bytes() == payload


def test_download_retries_transient_network_failure(monkeypatch, tmp_path):
    attempts = 0
    sleeps: list[float] = []

    def flaky_urlopen(req, timeout=None, context=None):  # noqa: ARG001
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            import urllib.error

            raise urllib.error.URLError("temporary GitHub release failure")
        return _FakeResponse(b"binary")

    monkeypatch.setattr(binaries.urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(binaries.time, "sleep", sleeps.append)

    destination = tmp_path / "download"
    binaries._download("https://github.com/example/tool", destination, progress=False)

    assert attempts == 3
    assert sleeps == [0.25, 0.5]
    assert destination.read_bytes() == b"binary"


def test_sha256_mismatch_raises_and_deletes(monkeypatch, fake_urlopen, tmp_path):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)

    # Override the registry entry for difft to include a bogus sha256.
    reg = binaries._registry()
    asset = reg["tools"]["difft"]["assets"]["darwin-aarch64"]
    asset["sha256"] = "deadbeef" * 8  # wrong
    archive = _make_tar_gz({"difft": b"hi"})
    fake_urlopen[asset["url"]] = archive

    try:
        with pytest.raises(binaries.Sha256Mismatch):
            binaries.resolve("difft")
    finally:
        asset["sha256"] = None  # restore


def test_sha256_match_passes(monkeypatch, fake_urlopen):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    archive = _make_tar_gz({"difft": b"hello"})
    good = hashlib.sha256(archive).hexdigest()
    reg = binaries._registry()
    asset = reg["tools"]["difft"]["assets"]["darwin-aarch64"]
    asset["sha256"] = good
    fake_urlopen[asset["url"]] = archive
    try:
        path = binaries.resolve("difft")
        assert path.read_bytes() == b"hello"
    finally:
        asset["sha256"] = None


# -------- Unpinned downloads fail closed (A-7) --------------------------- #


def test_unpinned_asset_is_refused_and_partial_deleted(monkeypatch, fake_urlopen):
    """An asset with no registry pin must raise, not fall back to HTTPS trust.

    The autouse fixture has already nulled every shipped pin, which is exactly
    the shape of an off-registry version override.
    """
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    asset = binaries._registry()["tools"]["difft"]["assets"]["darwin-aarch64"]
    assert asset["sha256"] is None
    fake_urlopen[asset["url"]] = _make_tar_gz({"difft": b"untrusted"})

    # Caught as BinaryError so the assertion is about behaviour, not the name
    # of the subclass; the type is pinned on the next line.
    with pytest.raises(binaries.BinaryError) as exc:
        binaries.resolve("difft")
    assert type(exc.value) is binaries.UnpinnedDownload
    assert "HEADROOM_BINARIES_ALLOW_UNVERIFIED" in str(exc.value)
    # Nothing unverified is left in the cache for a later call to pick up.
    # Version read from the registry, not hardcoded: a hardcoded one silently
    # starts asserting about a path that never existed after a version bump.
    version = binaries._registry()["tools"]["difft"]["version"]
    assert not binaries._cached_path("difft", version, binaries.detect_platform()).exists()


def test_unpinned_asset_allowed_by_escape_hatch_warns_on_stderr(
    monkeypatch, fake_urlopen, capsys, allow_unverified
):
    """The escape hatch still installs, but says so where an operator sees it."""
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    asset = binaries._registry()["tools"]["difft"]["assets"]["darwin-aarch64"]
    fake_urlopen[asset["url"]] = _make_tar_gz({"difft": b"untrusted"})

    path = binaries.resolve("difft")
    assert path.read_bytes() == b"untrusted"
    err = capsys.readouterr().err
    assert "WITHOUT sha256 verification" in err
    assert "HEADROOM_BINARIES_ALLOW_UNVERIFIED" in err


def test_verify_download_bytes_refuses_unpinned_url():
    with pytest.raises(binaries.BinaryError) as exc:
        binaries.verify_download_bytes(
            b"payload", url="https://example.test/off-registry.tar.gz", name="some-tool"
        )
    assert type(exc.value) is binaries.UnpinnedDownload
    assert "off-registry.tar.gz" in str(exc.value)


def test_verify_download_bytes_escape_hatch_warns_on_stderr(capsys, allow_unverified):
    binaries.verify_download_bytes(
        b"payload", url="https://example.test/off-registry.tar.gz", name="some-tool"
    )
    assert "WITHOUT sha256 verification" in capsys.readouterr().err


def test_verify_download_bytes_checks_a_pinned_url():
    payload = b"payload"
    asset = binaries._registry()["tools"]["difft"]["assets"]["darwin-aarch64"]
    asset["sha256"] = hashlib.sha256(payload).hexdigest()
    try:
        binaries.verify_download_bytes(payload, url=asset["url"], name="difft")
        with pytest.raises(binaries.Sha256Mismatch):
            binaries.verify_download_bytes(b"tampered", url=asset["url"], name="difft")
    finally:
        asset["sha256"] = None


def test_every_shipped_asset_is_pinned():
    """The fail-closed guard is only safe because the registry pins everything.

    Enforced against the published assets by the tools-hash-refresh workflow;
    checked here so a new unpinned entry fails fast in unit tests too. Reads
    the registry from disk because the autouse fixture nulls the live pins.
    """
    import json

    registry = json.loads(binaries._REGISTRY_PATH.read_text(encoding="utf-8"))
    unpinned = [
        f"{tool}/{key}"
        for tool, entry in registry.get("tools", {}).items()
        for key, asset in entry.get("assets", {}).items()
        if not asset.get("sha256")
    ]
    assert unpinned == []


# -------- status() ------------------------------------------------------- #


def test_ensure_tools_survives_readonly_cache_dir(monkeypatch, tmp_path):
    """Containerized / read-only home dirs must not crash proxy startup.

    Regression test for PermissionError not being caught in ensure_tools().
    """
    _set_platform(monkeypatch, sys_plat="linux", machine="x86_64", musl=False)
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)

    # Point the cache at a path we can't create under (readonly parent).
    readonly_parent = tmp_path / "readonly"
    readonly_parent.mkdir()
    readonly_parent.chmod(0o500)  # r-x: can't create children
    monkeypatch.setenv("HEADROOM_BINARIES_CACHE", str(readonly_parent / "cache"))

    try:
        # Must return a dict, not raise.
        result = binaries.ensure_tools(quiet=True)
        # Fetched tools couldn't write to cache → None. ast-grep is PyPI-only
        # so its entry depends on PATH, which is not what this test exercises.
        assert result.get("difft") is None
        assert result.get("scc") is None
    finally:
        readonly_parent.chmod(0o700)  # so pytest tmp cleanup succeeds


def test_ensure_tools_partial_failure_proxy_still_starts(monkeypatch, allow_unverified):
    """If one tool fails to fetch, others still install and ensure_tools returns."""
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)

    scc_asset = binaries._registry()["tools"]["scc"]["assets"]["darwin-aarch64"]
    scc_tar = _make_tar_gz({"scc": b"ok"})

    def selective_urlopen(req, timeout=None, context=None):  # noqa: ARG001
        url = req.full_url if hasattr(req, "full_url") else req
        if url == scc_asset["url"]:
            return _FakeResponse(scc_tar)
        # difft fails with a real network-style error.
        import urllib.error

        raise urllib.error.URLError("simulated network failure")

    monkeypatch.setattr(binaries.urllib.request, "urlopen", selective_urlopen)

    result = binaries.ensure_tools(quiet=True)
    # scc succeeded; difft failed but ensure_tools() did not crash.
    assert result["scc"] is not None
    assert result["difft"] is None


def test_status_reports_every_registered_tool(monkeypatch):
    _set_platform(monkeypatch, sys_plat="darwin", machine="arm64")
    monkeypatch.setattr(binaries.shutil, "which", lambda _name: None)
    rows = binaries.status()
    names = {r["tool"] for r in rows}
    assert {"difft", "scc", "ast-grep"} <= names
    for r in rows:
        assert r["state"] in ("on-path", "cached", "missing", "unsupported-platform")


# -------- HEADROOM_BINARIES_ALLOW_UNVERIFIED (security: fail closed) ------- #


def _write(tmp_path, data: bytes):
    p = tmp_path / "asset.bin"
    p.write_bytes(data)
    return p


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "", "  "])
def test_allow_unverified_non_affirmative_still_verifies(monkeypatch, tmp_path, value):
    # A security bypass must fail CLOSED: only an explicit affirmative disables
    # verification. Setting the var to "0"/"false" (the natural way to say "keep
    # verifying") previously passed a bare presence check and silently skipped
    # sha256 verification of the downloaded binary.
    monkeypatch.setenv("HEADROOM_BINARIES_ALLOW_UNVERIFIED", value)
    path = _write(tmp_path, b"payload")
    with pytest.raises(binaries.Sha256Mismatch):
        binaries._verify_sha256(path, "deadbeef" * 8)  # wrong pin


def test_allow_unverified_unset_still_verifies(monkeypatch, tmp_path):
    monkeypatch.delenv("HEADROOM_BINARIES_ALLOW_UNVERIFIED", raising=False)
    path = _write(tmp_path, b"payload")
    with pytest.raises(binaries.Sha256Mismatch):
        binaries._verify_sha256(path, "deadbeef" * 8)


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
def test_allow_unverified_affirmative_skips_verification(monkeypatch, tmp_path, value):
    monkeypatch.setenv("HEADROOM_BINARIES_ALLOW_UNVERIFIED", value)
    path = _write(tmp_path, b"payload")
    # Wrong pin, but an explicit affirmative bypass returns without raising.
    binaries._verify_sha256(path, "deadbeef" * 8)


def test_verify_download_bytes_zero_still_verifies(monkeypatch):
    # Same fail-closed contract on the in-memory installer path.
    monkeypatch.setenv("HEADROOM_BINARIES_ALLOW_UNVERIFIED", "0")
    monkeypatch.setattr(binaries, "sha256_for_url", lambda _url: "deadbeef" * 8)
    with pytest.raises(binaries.Sha256Mismatch):
        binaries.verify_download_bytes(b"payload", url="https://x/y", name="y")


# -------- Registry key hygiene ------------------------------------------- #


def _all_platform_keys() -> set[str]:
    """Every key `PlatformKey.key()` can emit — the only keys a lookup can hit."""
    keys = set()
    for os_ in ("linux", "darwin", "windows"):
        for arch in ("x86_64", "aarch64"):
            libcs = ("gnu", "musl") if os_ == "linux" else ("n/a",)
            for libc in libcs:
                keys.add(binaries.PlatformKey(os_, arch, libc).key())
    return keys


def test_every_registry_asset_key_is_reachable():
    """Guard against assets filed under a key no platform can produce.

    `_asset_for_platform` does a plain dict lookup on `PlatformKey.key()`, so an
    asset keyed in some upstream project's own naming (`darwin-arm64` rather than
    `darwin-aarch64`) is dead weight: the tool ships a binary and reports
    `unsupported-platform` anyway, on every machine.
    """
    valid = _all_platform_keys()
    for tool, entry in binaries._registry()["tools"].items():
        for key in entry.get("assets", {}):
            assert key in valid, (
                f"{tool}: asset key {key!r} is unreachable; expected one of {sorted(valid)}"
            )


def test_asset_lookup_matches_declared_platforms():
    """For every real platform, a tool resolves iff it declares that platform.

    Builds the PlatformKey from the platform axes rather than by parsing the
    registry key, so a mis-keyed asset cannot make this pass by round-tripping.
    """
    for tool, entry in binaries._registry()["tools"].items():
        if binaries._is_pypi_tool(tool):
            continue
        assets = entry.get("assets", {})
        for os_ in ("linux", "darwin", "windows"):
            for arch in ("x86_64", "aarch64"):
                for libc in ("gnu", "musl") if os_ == "linux" else ("n/a",):
                    plat = binaries.PlatformKey(os_, arch, libc)
                    declared = assets.get(plat.key())
                    if declared is None:
                        with pytest.raises(binaries.PlatformNotSupported):
                            binaries._asset_for_platform(tool, plat)
                    else:
                        assert binaries._asset_for_platform(tool, plat) is declared
