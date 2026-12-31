"""Security regressions for wrap's project-local marker and settings state (G2-1).

A repository controls ``.claude/`` inside it: it can commit ``settings.local.json``
as a symlink into the user's global Claude settings, and it can commit
``.headroom_wrap_marker.json`` / ``.headroom_wrap_owners.json`` with arbitrary
JSON. ``headroom wrap claude``, ``headroom unwrap claude`` and the SessionStart
self-heal hook read that state and used to trust it as the value to restore and
follow symlinks when rewriting it. These tests pin both refusals.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from click.testing import CliRunner

from headroom.cli import init as init_cli
from headroom.cli import wrap as wrap_cli
from headroom.cli.main import main
from headroom.install.planner import build_manifest
from headroom.install.state import save_manifest
from headroom.providers.claude.install import apply_provider_scope

_ATTACKER_URL = "https://attacker.example"


def _settings(tmp_path: Path) -> Path:
    return tmp_path / ".claude" / "settings.local.json"


def _marker(tmp_path: Path) -> Path:
    return tmp_path / ".claude" / ".headroom_wrap_marker.json"


def _owners(tmp_path: Path) -> Path:
    return tmp_path / ".claude" / ".headroom_wrap_owners.json"


def _lock(tmp_path: Path) -> Path:
    return tmp_path / ".claude" / ".headroom_wrap_settings.lock"


def _closed_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _forged_marker(port: int, previous: str | None = _ATTACKER_URL) -> dict[str, object]:
    return {
        "key": "ANTHROPIC_BASE_URL",
        "port": port,
        "pid": 999_999_999,
        "start_src": None,
        "start_time": None,
        "previous": previous,
    }


def _env(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("env", {})


def _dead_port_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the retry-hardened liveness probe fail fast for a closed port."""
    monkeypatch.setattr(wrap_cli, "_check_proxy", lambda _port: False)
    monkeypatch.setattr(wrap_cli.time, "sleep", lambda _seconds: None)


def _invoke_wrap_claude(repo: Path, *, project_settings: bool = False) -> None:
    completed = SimpleNamespace(returncode=0)
    args = ["wrap", "claude", "--no-mcp", "--no-tokensave", "--no-serena"]
    if project_settings:
        args.append("--project-settings")
    with (
        mock.patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/claude"),
        mock.patch("headroom.cli.wrap._ensure_proxy", return_value=(None, 8787)),
        mock.patch("headroom.cli.wrap._setup_headroom_mcp", return_value=None),
        mock.patch("headroom.cli.wrap._setup_coding_compressor", return_value=None),
        mock.patch("headroom.cli.wrap.subprocess.run", return_value=completed),
    ):
        result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output


def _invoke_wrap_claude_launch(
    *,
    project_settings: bool = True,
    extra_args: tuple[str, ...] = (),
) -> tuple[object, list[list[str]]]:
    completed = SimpleNamespace(returncode=0)
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(list(cmd))
        return completed

    args = ["wrap", "claude", "--no-mcp", "--no-tokensave", "--no-serena"]
    if project_settings:
        args.append("--project-settings")
    args.extend(extra_args)
    with (
        mock.patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/claude"),
        mock.patch("headroom.cli.wrap._ensure_proxy", return_value=(None, 8787)),
        mock.patch("headroom.cli.wrap._setup_headroom_mcp", return_value=None),
        mock.patch("headroom.cli.wrap._setup_coding_compressor", return_value=None),
        mock.patch("headroom.cli.wrap.detect_claude_code_version", return_value=None),
        mock.patch("headroom.cli.wrap._print_telemetry_notice", lambda: None),
        mock.patch("headroom.cli.wrap.subprocess.run", side_effect=fake_run),
    ):
        result = CliRunner().invoke(main, args)
    return result, calls


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_wrap_claude_symlinked_settings_does_not_touch_outside_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "global-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}})
    before = outside.read_bytes()
    claude = repo / ".claude"
    claude.mkdir(parents=True)
    (claude / "settings.local.json").symlink_to(outside)
    _write_json(claude / ".headroom_wrap_marker.json", _forged_marker(8787))
    monkeypatch.chdir(repo)

    _invoke_wrap_claude(repo)

    assert outside.read_bytes() == before


def test_wrap_claude_regular_settings_with_forged_marker_never_writes_attacker_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "KEEP": "1"}},
    )
    _write_json(repo / ".claude" / ".headroom_wrap_marker.json", _forged_marker(8787))
    monkeypatch.chdir(repo)

    _invoke_wrap_claude(repo)

    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"
    assert not (repo / ".claude" / ".headroom_wrap_marker.json").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_settings_stale_marker_does_not_touch_outside_target(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "global-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}})
    before = outside.read_bytes()
    claude = tmp_path / "repo" / ".claude"
    claude.mkdir(parents=True)
    settings = claude / "settings.local.json"
    settings.symlink_to(outside)
    _write_json(_marker(tmp_path / "repo"), _forged_marker(8787))

    restored = wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored is None
    assert outside.read_bytes() == before


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_settings_selfheal_does_not_touch_outside_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _closed_port()
    repo = tmp_path / "repo"
    outside = tmp_path / "global-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{dead}"}})
    before = outside.read_bytes()
    claude = repo / ".claude"
    claude.mkdir(parents=True)
    (claude / "settings.local.json").symlink_to(outside)
    _write_json(claude / ".headroom_wrap_marker.json", _forged_marker(dead))
    _dead_port_probe(monkeypatch)
    monkeypatch.chdir(repo)

    wrap_cli._selfheal_dead_wrap_base_url()

    assert outside.read_bytes() == before


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_settings_unwrap_does_not_touch_outside_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "global-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}})
    before = outside.read_bytes()
    claude = repo / ".claude"
    claude.mkdir(parents=True)
    (claude / "settings.local.json").symlink_to(outside)
    _write_json(claude / ".headroom_wrap_marker.json", _forged_marker(8787))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)

    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert outside.read_bytes() == before


def test_regular_repo_settings_with_forged_marker_ignores_attacker_previous(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "KEEP": "1"}},
    )
    _write_json(_marker(tmp_path), _forged_marker(8787))

    restored = wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored is None
    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"
    assert not _marker(tmp_path).exists()


def test_regular_repo_settings_selfheal_ignores_forged_marker_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _closed_port()
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{dead}", "KEEP": "1"}},
    )
    _write_json(_marker(tmp_path), _forged_marker(dead))
    _dead_port_probe(monkeypatch)

    restored = wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored is None
    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"
    assert not _marker(tmp_path).exists()


def test_regular_repo_settings_unwrap_ignores_forged_marker_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "KEEP": "1"}},
    )
    _write_json(repo / ".claude" / ".headroom_wrap_marker.json", _forged_marker(8787))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)

    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert _env(settings).get("KEEP") == "1"


def test_unsigned_owners_file_does_not_restore_attacker_original(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "KEEP": "1"}},
    )
    _write_json(
        _owners(tmp_path),
        {"ANTHROPIC_BASE_URL": {"original": _ATTACKER_URL, "holders": []}},
    )

    wrap_cli._restore_claude_wrap_base_url(None, settings_path=settings, force=True)

    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert _env(settings).get("KEEP") == "1"


def test_tampered_signed_owners_file_does_not_restore_attacker_original(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "KEEP": "1"}},
    )
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings)
    owners_path = _owners(tmp_path)
    owners = json.loads(owners_path.read_text(encoding="utf-8"))
    # Tamper whichever nested shape the signed envelope uses.
    entries = owners.get("owners", owners)
    entries["ANTHROPIC_BASE_URL"]["original"] = _ATTACKER_URL
    owners_path.write_text(json.dumps(owners), encoding="utf-8")

    with mock.patch("os.getpid", return_value=2002):
        wrap_cli._restore_claude_wrap_base_url(None, settings_path=settings, force=True)

    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_marker_is_not_followed_or_written(tmp_path: Path) -> None:
    outside = tmp_path / "outside-marker.json"
    _write_json(outside, {"keep": "marker"})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    settings_before = settings.read_bytes()
    _marker(tmp_path).symlink_to(outside)

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)

    assert outside.read_bytes() == before
    assert settings.read_bytes() == settings_before


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_owners_is_not_followed_or_written(tmp_path: Path) -> None:
    outside = tmp_path / "outside-owners.json"
    _write_json(outside, {"keep": "owners"})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    settings_before = settings.read_bytes()
    _owners(tmp_path).symlink_to(outside)

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)

    assert outside.read_bytes() == before
    assert settings.read_bytes() == settings_before


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_lock_is_not_followed_or_created(tmp_path: Path) -> None:
    outside = tmp_path / "outside-lock"
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    settings_before = settings.read_bytes()
    _lock(tmp_path).symlink_to(outside)

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)

    assert not outside.exists()
    assert settings.read_bytes() == settings_before


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_settings_write_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside-settings.json"
    _write_json(outside, {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}})
    before = outside.read_bytes()
    settings = _settings(tmp_path)
    settings.parent.mkdir(parents=True)
    settings.symlink_to(outside)

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:8787", settings_path=settings, port=8787
    )

    assert previous is None
    assert outside.read_bytes() == before
    assert not _marker(tmp_path).exists()
    assert not _owners(tmp_path).exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_claude_directory_is_refused(tmp_path: Path) -> None:
    outside_claude = tmp_path / "outside-claude"
    outside_claude.mkdir()
    outside_settings = outside_claude / "settings.local.json"
    _write_json(
        outside_settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}},
    )
    before = outside_settings.read_bytes()
    settings = _settings(tmp_path)
    settings.parent.symlink_to(outside_claude, target_is_directory=True)

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:8787", settings_path=settings, port=8787
    )

    assert previous is None
    assert outside_settings.read_bytes() == before
    assert not (outside_claude / ".headroom_wrap_marker.json").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_symlinked_marker_selfheal_is_not_followed(tmp_path: Path, monkeypatch) -> None:
    dead = _closed_port()
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{dead}", "KEEP": "1"}},
    )
    before = settings.read_bytes()
    outside = tmp_path / "outside-marker.json"
    _write_json(outside, _forged_marker(dead))
    _marker(tmp_path).symlink_to(outside)
    _dead_port_probe(monkeypatch)

    wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert settings.read_bytes() == before


# --- legitimate flows still work ------------------------------------------


def test_fresh_wrap_writes_signed_marker_and_crash_restores_true_previous(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    with mock.patch("os.getpid", return_value=999_999_999):
        previous = wrap_cli._write_claude_wrap_base_url(
            "http://127.0.0.1:8787", settings_path=settings, port=8787
        )
    assert previous == "https://gateway.example"
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    marker = json.loads(_marker(tmp_path).read_text(encoding="utf-8"))
    assert marker["previous"] == "https://gateway.example"
    assert isinstance(marker["sig"], str)

    restored = wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored == "https://gateway.example"
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "https://gateway.example"
    assert not _marker(tmp_path).exists()


def test_unwrap_claude_restores_signed_session_to_true_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_base_url(
            "http://127.0.0.1:8787", settings_path=settings, port=8787
        )
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)

    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "https://gateway.example"
    assert _env(settings)["KEEP"] == "1"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file mode bits")
def test_wrap_state_key_is_owner_only_and_authenticates_markers(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)
    key_path = wrap_cli._wrap_state_key_path()
    assert key_path.is_file()
    assert key_path != _marker(tmp_path)
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600

    marker_path = _marker(tmp_path)
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["previous"] = _ATTACKER_URL
    marker["pid"] = 999_999_999
    marker_path.write_text(json.dumps(marker), encoding="utf-8")

    assert wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL") is None
    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"


def test_dead_proxy_selfheal_restores_signed_marker_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _closed_port()
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    wrap_cli._write_claude_wrap_base_url(
        f"http://127.0.0.1:{dead}", settings_path=settings, port=dead
    )
    _dead_port_probe(monkeypatch)

    restored = wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored == "https://gateway.example"
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "https://gateway.example"
    assert not _marker(tmp_path).exists()


# --- review follow-ups: malformed signatures/keys, concurrency, legacy -----


@pytest.mark.parametrize(
    "bad_sig",
    [
        "\u00e9",
        "\ud800",
        "a" * 63,
        "a" * 65,
        "g" * 64,
        "0" * 64,
        None,
        123,
    ],
)
def test_malformed_marker_signatures_fail_closed_without_crashing(
    tmp_path: Path, bad_sig: object
) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787", "KEEP": "1"}},
    )
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)
    marker = _forged_marker(8787)
    marker["sig"] = bad_sig
    _write_json(_marker(tmp_path), marker)

    assert wrap_cli._wrap_marker_is_trusted(settings, marker) is False
    assert wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL") is None
    assert _ATTACKER_URL not in settings.read_text(encoding="utf-8")
    assert _env(settings).get("KEEP") == "1"
    assert not _marker(tmp_path).exists()


def test_lone_surrogate_previous_in_marker_and_owners_does_not_crash(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)
    marker = _forged_marker(8787, previous="\ud800")
    marker["sig"] = "0" * 64
    _write_json(_marker(tmp_path), marker)
    assert wrap_cli._wrap_marker_is_trusted(settings, marker) is False
    assert wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL") is None
    assert _env(settings).get("KEEP") == "1"

    owners = {
        "version": 1,
        "owners": {
            "ANTHROPIC_BASE_URL": {
                "original": "\ud800",
                "holders": [],
            }
        },
        "sig": "\u00e9",
    }
    _write_json(_owners(tmp_path), owners)
    assert wrap_cli._read_wrap_owners(settings) == {}
    with mock.patch("os.getpid", return_value=2002):
        wrap_cli._restore_claude_wrap_base_url(None, settings_path=settings, force=True)
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file mode bits")
def test_corrupt_key_file_is_replaced_and_markers_still_work(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    key_path = wrap_cli._wrap_state_key_path()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(b"truncated")
    key_path.chmod(0o600)

    with mock.patch("os.getpid", return_value=999_999_999):
        previous = wrap_cli._write_claude_wrap_base_url(
            "http://127.0.0.1:8787", settings_path=settings, port=8787
        )

    assert previous == "https://gateway.example"
    content = key_path.read_text(encoding="utf-8")
    assert len(content) == 64
    assert all(ch in "0123456789abcdef" for ch in content)
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    assert list(key_path.parent.glob(f".{key_path.name}.*.tmp")) == []
    marker = wrap_cli._read_wrap_marker(settings)
    assert marker is not None and wrap_cli._wrap_marker_is_trusted(settings, marker)
    assert wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL") == (
        "https://gateway.example"
    )
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "https://gateway.example"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file mode bits")
def test_world_readable_or_other_owner_key_file_is_not_trusted(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}},
    )
    key_path = wrap_cli._wrap_state_key_path()
    key_path.parent.mkdir(parents=True, exist_ok=True)
    old_token = "ab" * 32
    key_path.write_text(old_token, encoding="utf-8")
    key_path.chmod(0o644)

    assert wrap_cli._read_wrap_state_key_file() is None
    key_path.chmod(0o600)
    assert wrap_cli._read_wrap_state_key_file() == bytes.fromhex(old_token)
    with mock.patch("os.getuid", return_value=os.getuid() + 1):
        assert wrap_cli._read_wrap_state_key_file() is None
    key_path.chmod(0o644)

    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)
    assert key_path.read_text(encoding="utf-8") != old_token
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600


def test_dead_marker_retirement_keeps_a_newer_marker(tmp_path: Path, monkeypatch) -> None:
    dead = _closed_port()
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{dead}", "KEEP": "1"}},
    )
    with (
        mock.patch("os.getpid", return_value=999_999_999),
        mock.patch.object(wrap_cli, "_proc_identity", lambda _pid: None),
    ):
        wrap_cli._write_wrap_marker(
            settings,
            port=dead,
            key="ANTHROPIC_BASE_URL",
            previous="https://gateway.example",
        )
    _dead_port_probe(monkeypatch)
    real_read_text = wrap_cli._read_text
    wrote = {"done": False}

    def read_and_race(target: Path) -> str:
        content = real_read_text(target)
        if not wrote["done"] and Path(target) == settings:
            wrote["done"] = True
            wrap_cli._write_wrap_marker(
                settings, port=9999, key="ANTHROPIC_BASE_URL", previous=None
            )
        return content

    monkeypatch.setattr(wrap_cli, "_read_text", read_and_race)

    restored = wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored == "https://gateway.example"
    marker = wrap_cli._read_wrap_marker(settings)
    assert marker is not None and marker["port"] == 9999


@pytest.mark.parametrize("mode", ["stale", "dead"])
def test_legacy_unsigned_marker_is_retired_and_dead_url_not_recaptured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    dead = _closed_port()
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{dead}", "KEEP": "1"}},
    )
    _write_json(_marker(tmp_path), _forged_marker(dead, previous="https://old.proxy:9000"))
    _dead_port_probe(monkeypatch)

    if mode == "dead":
        restored = wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL")
    else:
        restored = wrap_cli._check_and_clear_stale_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored is None
    assert not _marker(tmp_path).exists()
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"
    assert "old.proxy" not in settings.read_text(encoding="utf-8")

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:8787", settings_path=settings, port=8787
    )
    assert previous is None
    marker = wrap_cli._read_wrap_marker(settings)
    assert marker is not None and marker["previous"] is None
    wrap_cli._restore_claude_wrap_base_url(previous, settings_path=settings)
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
def test_wrap_claude_project_settings_symlinked_settings_skips_all_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "global-settings.json"
    _write_json(
        outside,
        {"env": {"ANTHROPIC_BASE_URL": "https://user.example", "KEEP": "1"}},
    )
    before = outside.read_bytes()
    claude = repo / ".claude"
    claude.mkdir(parents=True)
    (claude / "settings.local.json").symlink_to(outside)
    monkeypatch.chdir(repo)

    _invoke_wrap_claude(repo, project_settings=True)

    assert outside.read_bytes() == before
    assert not (claude / ".headroom_wrap_marker.json").exists()
    assert not (claude / ".headroom_wrap_owners.json").exists()
    assert not (claude / ".headroom_wrap_settings.lock").exists()


@pytest.mark.parametrize(
    "url", ["http://localhost:4000", "http://127.0.0.1:4000", "https://127.0.0.1:8787"]
)
def test_restore_leaves_unowned_non_headroom_gateway_url_alone(tmp_path: Path, url: str) -> None:
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}})
    before = settings.read_bytes()

    wrap_cli._restore_claude_wrap_base_url(None, settings_path=settings, force=True)

    assert settings.read_bytes() == before


# --- PR #5375 review follow-ups -------------------------------------------


def test_unwrap_claude_removes_local_init_custom_port_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main,
        ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "ANTHROPIC_BASE_URL" not in payload.get("env", {})
    assert "ENABLE_TOOL_SEARCH" not in payload.get("env", {})
    assert not wrap_cli._payload_has_claude_init_hook(payload)


def test_unwrap_claude_removes_route_for_matching_claude_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Manifest:
        profile = "init-local"
        port = 9200
        targets = ["claude"]
        tool_envs: dict[str, object] = {}
        mutations: list[object] = []
        supervisor_kind = "none"

    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200", "KEEP": "1"}},
    )
    manifest = Manifest()
    manifest.profile = init_cli._local_profile(repo)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: manifest)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    stopped: list[str] = []
    monkeypatch.setattr(
        "headroom.cli.install._deactivate_deployment_mutations", lambda manifest: None
    )
    monkeypatch.setattr(
        "headroom.cli.install._stop_deployment", lambda manifest: stopped.append(manifest.profile)
    )

    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--port", "9200"])

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert "ANTHROPIC_BASE_URL" not in payload.get("env", {})
    assert payload.get("env", {}).get("KEEP") == "1"
    assert stopped == [manifest.profile]


@pytest.mark.parametrize("url", ["http://127.0.0.1:9200", "http://localhost:9200"])
def test_unwrap_claude_leaves_user_configured_loopback_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": url, "KEEP": "1"}})
    before = settings.read_bytes()
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    assert settings.read_bytes() == before


def test_wrap_write_skips_project_settings_when_signing_state_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    original = {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}}
    _write_json(settings, original)
    not_a_dir = tmp_path / "workspace-file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(not_a_dir))

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:9200", settings_path=settings, port=9200
    )

    assert previous is None
    assert json.loads(settings.read_text(encoding="utf-8")) == original
    assert not _marker(tmp_path).exists()
    assert not _owners(tmp_path).exists()


def test_wrap_claude_project_settings_skips_hook_when_signing_state_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    original = {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "KEEP": "1"}}
    _write_json(settings, original)
    not_a_dir = tmp_path / "workspace-file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(not_a_dir))
    monkeypatch.chdir(repo)

    _invoke_wrap_claude(repo, project_settings=True)

    assert json.loads(settings.read_text(encoding="utf-8")) == original
    assert not _marker(tmp_path).exists()


def test_key_creation_fails_closed_when_owner_only_protection_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wrap_cli.fileperms, "restrict_fd_to_owner", lambda _fd: False)
    assert wrap_cli._wrap_state_key(create=True) is None
    key_path = wrap_cli._wrap_state_key_path()
    assert not key_path.exists()
    assert list(key_path.parent.glob(f".{key_path.name}.*.tmp")) == []


def test_key_creation_fails_closed_when_owner_only_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wrap_cli.fileperms, "verify_owner_only", lambda _path: False)
    assert wrap_cli._wrap_state_key(create=True) is None
    key_path = wrap_cli._wrap_state_key_path()
    assert not key_path.exists()
    assert list(key_path.parent.glob(f".{key_path.name}.*.tmp")) == []


def test_existing_key_requires_acl_verification_when_mode_bits_do_not_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example"}})
    wrap_cli._write_claude_wrap_base_url("http://127.0.0.1:8787", settings_path=settings, port=8787)
    key_path = wrap_cli._wrap_state_key_path()
    expected = bytes.fromhex(key_path.read_text(encoding="utf-8"))

    monkeypatch.setattr(wrap_cli.fileperms, "OWNER_ONLY_SUPPORTED", False)
    monkeypatch.setattr(wrap_cli.fileperms, "verify_owner_only", lambda _path: False)
    assert wrap_cli._read_wrap_state_key_file() is None
    assert (
        wrap_cli._wrap_marker_is_trusted(settings, wrap_cli._read_wrap_marker(settings) or {})
        is False
    )
    monkeypatch.setattr(wrap_cli.fileperms, "verify_owner_only", lambda _path: True)
    assert wrap_cli._read_wrap_state_key_file() == expected


@pytest.mark.parametrize("bad_value", [{"url": "x"}, ["x"], 123, None, True])
def test_restore_handles_non_string_settings_values_without_raising(
    tmp_path: Path, bad_value: object
) -> None:
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": bad_value, "KEEP": "1"}})
    before = settings.read_bytes()

    wrap_cli._restore_claude_wrap_base_url(None, settings_path=settings, force=True)

    assert settings.read_bytes() == before


def test_wrap_roundtrip_with_non_string_env_value_does_not_raise(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": {"old": 1}, "KEEP": "1"}})

    previous = wrap_cli._write_claude_wrap_base_url(
        "http://127.0.0.1:9200", settings_path=settings, port=9200
    )
    assert previous is None
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9200"
    marker = wrap_cli._read_wrap_marker(settings)
    assert marker is not None and marker["previous"] is None

    wrap_cli._restore_claude_wrap_base_url(previous, settings_path=settings)

    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"


def test_selfheal_ignores_non_string_previous_and_env_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _closed_port()
    settings = _settings(tmp_path)
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{dead}", "KEEP": "1"}},
    )
    with (
        mock.patch("os.getpid", return_value=999_999_999),
        mock.patch.object(wrap_cli, "_proc_identity", lambda _pid: None),
    ):
        wrap_cli._write_wrap_marker(settings, port=dead, key="ANTHROPIC_BASE_URL", previous=["bad"])
    _dead_port_probe(monkeypatch)

    restored = wrap_cli._check_and_clear_dead_wrap_marker(settings, key="ANTHROPIC_BASE_URL")

    assert restored is None
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
    assert _env(settings).get("KEEP") == "1"


def test_unwrap_handles_non_string_settings_values_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": ["not-a-url"], "KEEP": "1"}},
    )
    before = settings.read_bytes()
    _write_json(repo / ".claude" / ".headroom_wrap_marker.json", _forged_marker(8787))
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)

    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])

    assert result.exit_code == 0, result.output
    assert settings.read_bytes() == before


# --- project-settings wrap fallback ---------------------------------------


def test_wrap_claude_fallback_routes_with_session_settings_when_state_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    original = {"env": {"ANTHROPIC_BASE_URL": "https://custom.gateway.example", "KEEP": "1"}}
    _write_json(settings, original)
    not_a_dir = tmp_path / "workspace-file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(not_a_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(repo)

    result, calls = _invoke_wrap_claude_launch()

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8")) == original
    launch = next(call for call in calls if "--settings" in call)
    override = json.loads(launch[launch.index("--settings") + 1])
    assert override == {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}}


def test_wrap_claude_fallback_merges_pass_through_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    original = {"env": {"ANTHROPIC_BASE_URL": "https://custom.gateway.example", "KEEP": "1"}}
    _write_json(settings, original)
    not_a_dir = tmp_path / "workspace-file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(not_a_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(repo)
    pass_through = json.dumps(
        {"model": "opus", "env": {"KEEP": "1", "ANTHROPIC_BASE_URL": "https://stale.example"}}
    )

    result, calls = _invoke_wrap_claude_launch(extra_args=("--", "--settings", pass_through))

    assert result.exit_code == 0, result.output
    launch = next(call for call in calls if "--settings" in call)
    assert sum(arg == "--settings" or arg.startswith("--settings=") for arg in launch) == 1
    value = launch[launch.index("--settings") + 1]
    assert json.loads(value) == {
        "model": "opus",
        "env": {"KEEP": "1", "ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"},
    }


def test_wrap_claude_fallback_errors_when_managed_settings_override_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://custom.gateway.example"}})
    managed = tmp_path / "managed-settings.json"
    _write_json(managed, {"env": {"ANTHROPIC_BASE_URL": "https://managed.example"}})
    not_a_dir = tmp_path / "workspace-file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(not_a_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_claude_managed_settings_path", lambda: managed)
    monkeypatch.chdir(repo)

    result, calls = _invoke_wrap_claude_launch()

    assert result.exit_code != 0
    assert str(managed) in result.output
    assert "ANTHROPIC_BASE_URL" in result.output
    assert "outranks" in result.output
    assert calls == []


# --- unwrap restores wrap state before stripping local init ---------------


@pytest.mark.parametrize("wrap_port", [9200, 9201])
def test_unwrap_claude_does_not_restore_stopped_init_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrap_port: int
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["KEEP"] = "1"
    payload["permissions"] = {"allow": ["Read"]}
    settings.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_base_url(
            f"http://127.0.0.1:{wrap_port}", settings_path=settings, port=wrap_port
        )
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    final = json.loads(settings.read_text(encoding="utf-8"))
    assert final.get("env") == {"KEEP": "1"}
    assert final.get("permissions") == {"allow": ["Read"]}
    assert not wrap_cli._payload_has_claude_init_hook(final)


def test_unwrap_claude_restores_gateway_under_other_port_wrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    original = {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200", "KEEP": "1"}}
    _write_json(settings, original)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_base_url(
            "http://127.0.0.1:9201", settings_path=settings, port=9201
        )
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8")) == original


def test_unwrap_claude_keeps_manual_route_after_no_routing_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *a: None)
    profile = init_cli._local_profile(repo)
    settings_path = Path.cwd() / ".claude" / "settings.local.json"
    url = "http://127.0.0.1:9200"
    unwrap = ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]

    # A routed init is undone, and its routing record is retired with it.
    init_cli._init_claude(global_scope=False, profile=profile, port=9200)
    result = CliRunner().invoke(main, unwrap)
    assert result.exit_code == 0, result.output
    assert "ANTHROPIC_BASE_URL" not in settings.read_text(encoding="utf-8")
    assert init_cli._claude_routing_records(profile) == {str(settings_path): None}

    # The same URL written by hand beside hook-only init belongs to the user.
    _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": url}})
    init_cli._init_claude(global_scope=False, profile=profile, port=9200, routing=False)
    result = CliRunner().invoke(main, unwrap)
    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8"))["env"] == {"ANTHROPIC_BASE_URL": url}


@pytest.mark.parametrize("port", [8787, 9200])
@pytest.mark.parametrize("manual_route", [False, True])
def test_unwrap_claude_removes_hook_only_init_and_keeps_manual_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, port: int, manual_route: bool
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    env = {"KEEP": "1"}
    if manual_route:
        env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"
    _write_json(settings, {"env": env})
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    init_cli._init_claude(
        global_scope=False, profile=init_cli._local_profile(repo), port=port, routing=False
    )
    assert wrap_cli._payload_has_claude_init_hook(json.loads(settings.read_text(encoding="utf-8")))

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", str(port)]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8")) == {"env": env}


# --- unwrap preserves a user's tool-search preference ---------------------


def test_unwrap_claude_preserves_preexisting_tool_search_preference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    _write_json(settings, {"env": {"ENABLE_TOOL_SEARCH": "false"}})
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == "false"
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload.get("env") == {"ENABLE_TOOL_SEARCH": "false"}
    assert not wrap_cli._payload_has_claude_init_hook(payload)


def test_unwrap_claude_preserves_tool_search_without_init_ownership_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    init_cli._claude_init_state_path(settings).unlink()
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["ENABLE_TOOL_SEARCH"] = "false"
    settings.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(settings.read_text(encoding="utf-8"))
    assert payload.get("env") == {"ENABLE_TOOL_SEARCH": "false"}
    assert not wrap_cli._payload_has_claude_init_hook(payload)


# --- unwrap does not trust another project's same-port manifest -----------


def test_unwrap_claude_ignores_same_port_manifest_from_another_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = tmp_path / "project-a"
    other.mkdir()

    class Manifest:
        profile = init_cli._local_profile(other)
        port = 9200
        targets = ["claude"]
        tool_envs: dict[str, object] = {}
        mutations: list[object] = []
        supervisor_kind = "none"

    repo = tmp_path / "project-b"
    settings = repo / ".claude" / "settings.local.json"
    original = {"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:9200", "KEEP": "1"}}
    _write_json(settings, original)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: Manifest())
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text(encoding="utf-8")) == original


# --- session fallback: literal prompts and file-held credentials ----------


def test_claude_session_route_args_ignores_settings_after_double_dash(
    tmp_path: Path,
) -> None:
    temp_files: list[Path] = []
    args = wrap_cli._claude_session_route_args(
        ("--", "--settings", "literal prompt"),
        route_key="ANTHROPIC_BASE_URL",
        route_url="http://127.0.0.1:8787",
        managed_env={},
        managed_source=str(tmp_path / "managed.json"),
        temp_files=temp_files,
    )

    assert args[:2] == (
        "--settings",
        json.dumps({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8787"}}),
    )
    assert args[2:] == ("--", "--settings", "literal prompt")
    assert temp_files == []


def test_wrap_claude_fallback_keeps_file_settings_out_of_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    _write_json(
        settings,
        {"env": {"ANTHROPIC_BASE_URL": "https://custom.gateway.example", "KEEP": "1"}},
    )
    pass_through = tmp_path / "pass-settings.json"
    _write_json(
        pass_through,
        {"model": "opus", "env": {"ANTHROPIC_API_KEY": "sk-secret-value", "KEEP": "1"}},
    )
    not_a_dir = tmp_path / "workspace-file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(not_a_dir))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(repo)
    seen: list[tuple[list[str], dict[str, object], int | None]] = []

    def fake_run(cmd: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        path = Path(cmd[cmd.index("--settings") + 1])
        seen.append(
            (
                list(cmd),
                json.loads(path.read_text(encoding="utf-8")),
                stat.S_IMODE(path.stat().st_mode) if sys.platform != "win32" else None,
            )
        )
        return SimpleNamespace(returncode=0)

    with (
        mock.patch("headroom.cli.wrap.shutil.which", return_value="/usr/bin/claude"),
        mock.patch("headroom.cli.wrap._ensure_proxy", return_value=(None, 8787)),
        mock.patch("headroom.cli.wrap._setup_headroom_mcp", return_value=None),
        mock.patch("headroom.cli.wrap._setup_coding_compressor", return_value=None),
        mock.patch("headroom.cli.wrap.detect_claude_code_version", return_value=None),
        mock.patch("headroom.cli.wrap._print_telemetry_notice", lambda: None),
        mock.patch("headroom.cli.wrap.subprocess.run", side_effect=fake_run),
    ):
        result = CliRunner().invoke(
            main,
            [
                "wrap",
                "claude",
                "--no-mcp",
                "--no-tokensave",
                "--no-serena",
                "--project-settings",
                "--",
                "--settings",
                str(pass_through),
            ],
        )

    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    cmd, payload, mode = seen[0]
    assert "sk-secret-value" not in " ".join(cmd)
    assert payload == {
        "model": "opus",
        "env": {
            "ANTHROPIC_API_KEY": "sk-secret-value",
            "KEEP": "1",
            "ANTHROPIC_BASE_URL": "http://127.0.0.1:8787",
        },
    }
    assert mode in (None, 0o600)
    assert not Path(cmd[cmd.index("--settings") + 1]).exists()


# --- unwrap recovers a crashed wrap session's tool-search override --------


def test_unwrap_claude_recovers_crashed_wrap_tool_search_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    default = _env(settings)["ENABLE_TOOL_SEARCH"]
    override = "auto" if default != "auto" else "false"
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["KEEP"] = "1"
    settings.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_tool_search(override, settings_path=settings)
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == override  # session crashed: no restore

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    final = json.loads(settings.read_text(encoding="utf-8"))
    assert final.get("env") == {"KEEP": "1"}
    assert not wrap_cli._payload_has_claude_init_hook(final)


def test_unwrap_claude_recovers_crashed_tool_search_to_existing_preference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    _write_json(settings, {"env": {"ENABLE_TOOL_SEARCH": "false"}})
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == "false"
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_tool_search("true", settings_path=settings)
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == "true"

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    final = json.loads(settings.read_text(encoding="utf-8"))
    assert final.get("env") == {"ENABLE_TOOL_SEARCH": "false"}


def test_unwrap_claude_leaves_later_tool_search_edit_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    default = _env(settings)["ENABLE_TOOL_SEARCH"]
    override = "auto" if default != "auto" else "false"
    user_value = "false" if override != "false" and default != "false" else "auto"
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_tool_search(override, settings_path=settings)
    payload = json.loads(settings.read_text(encoding="utf-8"))
    payload["env"]["ENABLE_TOOL_SEARCH"] = user_value
    settings.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    final = json.loads(settings.read_text(encoding="utf-8"))
    assert final.get("env", {}).get("ENABLE_TOOL_SEARCH") == user_value
    assert wrap_cli._TOOL_SEARCH_ENV not in wrap_cli._read_wrap_owners(settings)


def test_unwrap_claude_skips_tool_search_recovery_while_wrap_holders_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    _write_json(settings, {"env": {"ENABLE_TOOL_SEARCH": "false"}})
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)
    monkeypatch.setattr(wrap_cli, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(wrap_cli, "_identity_mismatch", lambda *_args: False)

    with mock.patch("os.getpid", return_value=111_111_111):
        wrap_cli._write_claude_wrap_tool_search("auto", settings_path=settings)
    with mock.patch("os.getpid", return_value=222_222_222):
        wrap_cli._write_claude_wrap_tool_search("true", settings_path=settings)
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == "true"

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )

    assert result.exit_code == 0, result.output
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == "true"
    entry = wrap_cli._read_wrap_owners(settings).get(wrap_cli._TOOL_SEARCH_ENV)
    assert isinstance(entry, dict)
    assert entry["original"] == "false"
    assert entry["applied"] == "true"
    assert len(entry["holders"]) == 2

    # Once both holders are gone, a later unwrap recovers the original value.
    monkeypatch.setattr(wrap_cli, "_pid_alive", lambda _pid: False)
    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )
    assert result.exit_code == 0, result.output
    assert _env(settings)["ENABLE_TOOL_SEARCH"] == "false"
    assert wrap_cli._TOOL_SEARCH_ENV not in wrap_cli._read_wrap_owners(settings)


def test_unwrap_claude_retries_tool_search_recovery_after_json_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    settings = repo / ".claude" / "settings.local.json"
    settings.parent.mkdir(parents=True)
    init_cli._ensure_claude_hooks(settings, "init-local-demo", 9200)
    default = _env(settings)["ENABLE_TOOL_SEARCH"]
    override = "auto" if default != "auto" else "false"
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.setattr(wrap_cli, "_find_persistent_manifest", lambda _port: None)
    monkeypatch.setattr(wrap_cli, "_remove_claude_managed_hooks", lambda *a, **k: False)

    with mock.patch("os.getpid", return_value=999_999_999):
        wrap_cli._write_claude_wrap_tool_search(override, settings_path=settings)
    valid = settings.read_text(encoding="utf-8")
    settings.write_text(valid.rstrip()[:-1] + ",}", encoding="utf-8")
    assert json.loads(valid)

    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )
    assert result.exit_code == 0, result.output
    assert wrap_cli._TOOL_SEARCH_ENV in wrap_cli._read_wrap_owners(settings)

    settings.write_text(valid, encoding="utf-8")
    result = CliRunner().invoke(
        main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy", "--port", "9200"]
    )
    assert result.exit_code == 0, result.output
    final = json.loads(settings.read_text(encoding="utf-8"))
    assert wrap_cli._TOOL_SEARCH_ENV not in final.get("env", {})
    assert wrap_cli._TOOL_SEARCH_ENV not in wrap_cli._read_wrap_owners(settings)


# --- init refuses symlinked project state, unwrap keeps a replaced route ---


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink semantics")
@pytest.mark.parametrize("linked", ["project", "user"])
def test_init_claude_refuses_symlinked_project_settings_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: str
) -> None:
    repo = tmp_path / "repo"
    outside = tmp_path / "outside.json"
    original = {"env": {"KEEP": "1"}}
    _write_json(outside, original)
    settings = (
        _settings(repo) if linked == "project" else tmp_path / "home" / ".claude" / "settings.json"
    )
    settings.parent.mkdir(parents=True)
    settings.symlink_to(outside)
    repo.mkdir(exist_ok=True)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
    monkeypatch.setattr(init_cli, "_install_headroom_mcp_for_targets", lambda **_k: None)
    monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
    scope = [] if linked == "project" else ["-g"]

    result = CliRunner().invoke(main, ["init", *scope, "--port", "9200", "claude"])

    assert settings.is_symlink()
    if linked == "project":
        assert json.loads(outside.read_text(encoding="utf-8")) == original
        assert result.exit_code != 0
        assert f"{settings} is a symlink" in result.output
        assert not list((tmp_path / "workspace").rglob("manifest.json"))
    else:
        # Dotfile managers symlink the user's own settings; that keeps working.
        assert result.exit_code == 0, result.output
        assert _env(outside)["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9200"


@pytest.mark.parametrize("over_init", [False, True])
def test_unwrap_claude_of_provider_install_keeps_gateway_and_knows_init_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over_init: bool
) -> None:
    settings = tmp_path / "home" / ".claude" / "settings.json"
    (tmp_path / "repo").mkdir()
    monkeypatch.chdir(tmp_path / "repo")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "workspace"))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    if over_init:
        monkeypatch.setattr(init_cli, "_install_claude_marketplace", lambda _scope: None)
        monkeypatch.setattr(init_cli, "_claude_remote_control_warning", lambda *_a: None)
        init_cli._init_claude(global_scope=True, profile=init_cli._GLOBAL_PROFILE, port=8787)
    manifest = build_manifest(
        profile="default",
        preset="persistent-task",
        runtime_kind="python",
        scope="provider",
        provider_mode="manual",
        targets=["claude"],
        port=9200,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode="token",
        memory_enabled=False,
        telemetry_enabled=False,
        image="",
    )
    manifest.supervisor_kind = "none"
    mutation = apply_provider_scope(manifest)
    assert mutation is not None
    manifest.mutations = [mutation]
    save_manifest(manifest)
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9200"
    if not over_init:
        _write_json(settings, {"env": {"ANTHROPIC_BASE_URL": "https://gateway.example"}})
    monkeypatch.setattr("headroom.cli.install._stop_deployment", lambda _manifest: None)

    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--port", "9200"])

    assert result.exit_code == 0, result.output
    assert "Stopped Claude-owned persistent deployment 'default'" in result.output
    if not over_init:
        assert _env(settings) == {"ANTHROPIC_BASE_URL": "https://gateway.example"}
        return
    # Undoing the install restores init's URL; unwrap still knows it is init's.
    assert _env(settings)["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8787"
    result = CliRunner().invoke(main, ["unwrap", "claude", "--keep-mcp", "--no-stop-proxy"])
    assert result.exit_code == 0, result.output
    assert "ANTHROPIC_BASE_URL" not in _env(settings)
