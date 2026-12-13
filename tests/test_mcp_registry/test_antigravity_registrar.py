"""Tests for the Antigravity IDE MCP registrar."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from headroom import fsutil
from headroom.mcp_registry.antigravity import AntigravityRegistrar
from headroom.mcp_registry.base import MCPUnregisterError, RegisterStatus, ServerSpec
from headroom.mcp_registry.install import get_all_registrars, install_everywhere


def _make_registrar(tmp_path: Path) -> AntigravityRegistrar:
    return AntigravityRegistrar(home_dir=tmp_path)


def _spec() -> ServerSpec:
    return ServerSpec(
        name="headroom",
        command="/usr/bin/headroom",
        args=("mcp", "serve"),
        env={"HEADROOM_PROXY_URL": "http://127.0.0.1:8787"},
    )


def _config_path(tmp_path: Path) -> Path:
    return tmp_path / ".gemini" / "config" / "mcp_config.json"


def _legacy_config_path(tmp_path: Path) -> Path:
    return tmp_path / ".gemini" / "antigravity" / "mcp_config.json"


def test_detect_true_when_antigravity_dir_exists(tmp_path: Path) -> None:
    (tmp_path / ".gemini" / "antigravity").mkdir(parents=True)
    assert _make_registrar(tmp_path).detect() is True


def test_detect_true_when_config_dir_exists(tmp_path: Path) -> None:
    # The current Desktop config lives directly under ~/.gemini/config; an
    # install that has not created its MCP file yet still counts.
    (tmp_path / ".gemini" / "config").mkdir(parents=True)
    assert _make_registrar(tmp_path).detect() is True


def test_detect_true_when_only_config_file_exists(tmp_path: Path) -> None:
    config = _config_path(tmp_path)
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({"mcpServers": {}}))
    assert _make_registrar(tmp_path).detect() is True


def test_detect_false_when_nothing_exists(tmp_path: Path) -> None:
    assert _make_registrar(tmp_path).detect() is False


def test_register_creates_config_with_mcp_servers(tmp_path: Path) -> None:
    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    config = _config_path(tmp_path)
    assert config.exists()
    payload = json.loads(config.read_text())
    entry = payload["mcpServers"]["headroom"]
    assert entry["command"] == "/usr/bin/headroom"
    assert entry["args"] == ["mcp", "serve"]
    assert entry["env"] == {"HEADROOM_PROXY_URL": "http://127.0.0.1:8787"}


def test_register_uses_legacy_location_when_current_missing(tmp_path: Path) -> None:
    legacy = _legacy_config_path(tmp_path)
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mcpServers": {}}))

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    assert json.loads(legacy.read_text())["mcpServers"]["headroom"]["command"] == (
        "/usr/bin/headroom"
    )
    # The current location is left alone when the legacy one already exists.
    assert not _config_path(tmp_path).exists()


def test_register_prefers_current_location_when_both_exist(tmp_path: Path) -> None:
    current = _config_path(tmp_path)
    current.parent.mkdir(parents=True)
    current.write_text(json.dumps({"mcpServers": {}}))
    legacy = _legacy_config_path(tmp_path)
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mcpServers": {}}))

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    assert "headroom" in json.loads(current.read_text())["mcpServers"]
    # The stale legacy file is not touched: the IDE reads the current one.
    assert "headroom" not in json.loads(legacy.read_text())["mcpServers"]


def test_get_server_reads_current_location_when_both_exist(tmp_path: Path) -> None:
    current = _config_path(tmp_path)
    current.parent.mkdir(parents=True)
    current.write_text(json.dumps({"mcpServers": {"headroom": {"command": "/current/headroom"}}}))
    legacy = _legacy_config_path(tmp_path)
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mcpServers": {"headroom": {"command": "/stale/headroom"}}}))

    server = _make_registrar(tmp_path).get_server("headroom")

    assert server is not None
    assert server.command == "/current/headroom"


def test_register_is_idempotent(tmp_path: Path) -> None:
    registrar = _make_registrar(tmp_path)
    assert registrar.register_server(_spec()).status == RegisterStatus.REGISTERED
    second = registrar.register_server(_spec())
    assert second.status == RegisterStatus.ALREADY


def test_register_mismatch_without_force_leaves_file_alone(tmp_path: Path) -> None:
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())

    other = ServerSpec(name="headroom", command="/other/headroom", args=("mcp", "serve"))
    result = registrar.register_server(other)

    assert result.status == RegisterStatus.MISMATCH
    assert registrar.get_server("headroom") is not None
    assert registrar.get_server("headroom").command == "/usr/bin/headroom"  # type: ignore[union-attr]


def test_register_force_overwrites_mismatch(tmp_path: Path) -> None:
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())

    other = ServerSpec(name="headroom", command="/other/headroom", args=("mcp", "serve"))
    result = registrar.register_server(other, force=True)

    assert result.status == RegisterStatus.REGISTERED
    assert registrar.get_server("headroom") is not None
    assert registrar.get_server("headroom").command == "/other/headroom"  # type: ignore[union-attr]


def test_register_preserves_other_servers(tmp_path: Path) -> None:
    config = _config_path(tmp_path)
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps({"mcpServers": {"other": {"command": "other-server", "args": []}}})
    )

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    payload = json.loads(config.read_text())
    assert payload["mcpServers"]["other"] == {"command": "other-server", "args": []}
    assert payload["mcpServers"]["headroom"]["command"] == "/usr/bin/headroom"


def test_register_refuses_to_overwrite_unparseable_config(tmp_path: Path) -> None:
    config = _config_path(tmp_path)
    config.parent.mkdir(parents=True)
    config.write_text("{ not valid json")

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.FAILED
    assert "not valid JSON" in (result.detail or "")
    assert config.read_text() == "{ not valid json"


def test_get_server_returns_none_when_absent(tmp_path: Path) -> None:
    assert _make_registrar(tmp_path).get_server("headroom") is None


def test_get_server_reads_existing_entry(tmp_path: Path) -> None:
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())

    server = registrar.get_server("headroom")

    assert server is not None
    assert server.name == "headroom"
    assert server.command == "/usr/bin/headroom"
    assert tuple(server.args) == ("mcp", "serve")
    assert dict(server.env) == {"HEADROOM_PROXY_URL": "http://127.0.0.1:8787"}


def test_unregister_removes_entry_and_cache_dirs(tmp_path: Path) -> None:
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())
    cache_dir = tmp_path / ".gemini" / "antigravity-ide" / "mcp" / "headroom"
    cache_dir.mkdir(parents=True)

    assert registrar.unregister_server("headroom") is True

    assert registrar.get_server("headroom") is None
    assert not cache_dir.exists()


def test_unregister_returns_false_when_absent(tmp_path: Path) -> None:
    assert _make_registrar(tmp_path).unregister_server("headroom") is False


def test_unregister_removes_entry_from_all_locations(tmp_path: Path) -> None:
    registrar = _make_registrar(tmp_path)
    for path in (_config_path(tmp_path), _legacy_config_path(tmp_path)):
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "headroom": {"command": "/usr/bin/headroom"},
                        "other": {"command": "other-server"},
                    }
                }
            )
        )

    assert registrar.unregister_server("headroom") is True

    for path in (_config_path(tmp_path), _legacy_config_path(tmp_path)):
        payload = json.loads(path.read_text())
        assert "headroom" not in payload["mcpServers"]
        # Unrelated entries are preserved in both files.
        assert payload["mcpServers"]["other"] == {"command": "other-server"}


def test_unregister_reports_failure_when_a_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registrar = _make_registrar(tmp_path)
    current, legacy = _config_path(tmp_path), _legacy_config_path(tmp_path)
    for path in (current, legacy):
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"mcpServers": {"headroom": {"command": "headroom"}}}))

    real_write = fsutil.write_text

    def fail_current(path: Path, content: str) -> None:
        if path == current:
            raise OSError("read-only filesystem")
        return real_write(path, content)

    monkeypatch.setattr(fsutil, "write_text", fail_current)

    # The legacy config was cleaned up, but the failed one still registers the
    # server — so this must not report success.
    assert registrar.unregister_server("headroom") is False
    assert "headroom" in json.loads(current.read_text())["mcpServers"]
    assert "headroom" not in json.loads(legacy.read_text())["mcpServers"]


def test_unregister_raises_when_a_cache_dir_cannot_be_deleted_and_retry_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #5129: the failed deletion used to be swallowed and reported as a
    # removal, and no later call would touch the cache again.
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())
    cache_dir = tmp_path / ".gemini" / "antigravity-ide" / "mcp" / "headroom"
    cache_dir.mkdir(parents=True)

    def deny(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(path)
        raise PermissionError(13, "Permission denied", str(path))

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "rmtree", deny)
        with pytest.raises(MCPUnregisterError, match="could not delete the MCP cache") as raised:
            registrar.unregister_server("headroom")

    assert str(cache_dir) in str(raised.value)
    assert registrar.get_server("headroom") is None
    assert cache_dir.exists()

    # The config entry is already gone; the retry still clears the cache.
    assert registrar.unregister_server("headroom") is True
    assert not cache_dir.exists()
    assert registrar.unregister_server("headroom") is False


def _cache_with_child(tmp_path: Path) -> tuple[Path, Path]:
    cache_dir = tmp_path / ".gemini" / "antigravity-ide" / "mcp" / "headroom"
    cache_dir.mkdir(parents=True)
    child = cache_dir / "server.json"
    child.write_text("{}")
    return cache_dir, child


def test_unregister_finishes_when_a_cache_entry_vanishes_mid_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A descendant that disappears between scandir and unlink makes rmtree
    # stop with FileNotFoundError on Python 3.11/3.12 while the cache root is
    # still there. That must not be read as "the cache was already gone".
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())
    cache_dir, child = _cache_with_child(tmp_path)
    (cache_dir / "tools.json").write_text("{}")
    real_unlink = os.unlink
    raced: list[str] = []

    def unlink_after_a_race(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if not raced and os.path.basename(path) == child.name:
            raced.append(path)
            real_unlink(path, *args, **kwargs)  # another process got there first
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink_after_a_race)

    assert registrar.unregister_server("headroom") is True
    assert raced
    assert not cache_dir.exists()


def test_unregister_raises_when_the_cache_root_survives_file_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())
    cache_dir, child = _cache_with_child(tmp_path)
    real_unlink = os.unlink

    def never_unlinks(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if os.path.basename(path) == child.name:
            raise FileNotFoundError(2, "No such file or directory", str(path))
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "unlink", never_unlinks)
        with pytest.raises(MCPUnregisterError, match="could not delete the MCP cache") as raised:
            registrar.unregister_server("headroom")

    assert str(cache_dir) in str(raised.value)
    assert cache_dir.exists()


def test_unregister_treats_a_file_in_place_of_the_cache_parent_as_no_cache(tmp_path: Path) -> None:
    # ENOTDIR proves the cache directory cannot exist, so there is nothing to
    # delete and nothing to retry.
    registrar = _make_registrar(tmp_path)
    registrar.register_server(_spec())
    surface = tmp_path / ".gemini" / "antigravity-ide"
    surface.mkdir(parents=True)
    (surface / "mcp").write_text("not a directory")

    assert registrar.unregister_server("headroom") is True
    assert (surface / "mcp").read_text() == "not a directory"


def test_registrar_name_and_display_name() -> None:
    registrar = AntigravityRegistrar(home_dir=Path("/nonexistent"))
    assert registrar.name == "antigravity"
    assert registrar.display_name == "Antigravity IDE"


def test_get_all_registrars_includes_antigravity() -> None:
    names = [registrar.name for registrar in get_all_registrars()]
    assert "antigravity" in names


def test_install_everywhere_installs_into_detected_antigravity(tmp_path: Path) -> None:
    (tmp_path / ".gemini" / "antigravity").mkdir(parents=True)
    registrar = AntigravityRegistrar(home_dir=tmp_path)

    results = install_everywhere(registrars=[registrar], agents=["antigravity"])

    assert set(results) == {"antigravity"}
    assert results["antigravity"].status == RegisterStatus.REGISTERED
    assert registrar.get_server("headroom") is not None


def test_install_everywhere_registers_with_only_config_dir(tmp_path: Path) -> None:
    # First-time setup: only the current Desktop config directory exists, no
    # MCP file yet. An explicit install must attempt registration instead of
    # bailing out as NOT_DETECTED.
    (tmp_path / ".gemini" / "config").mkdir(parents=True)
    registrar = AntigravityRegistrar(home_dir=tmp_path)

    results = install_everywhere(registrars=[registrar], agents=["antigravity"])

    assert set(results) == {"antigravity"}
    assert results["antigravity"].status == RegisterStatus.REGISTERED
    assert registrar.get_server("headroom") is not None
    assert (tmp_path / ".gemini" / "config" / "mcp_config.json").exists()


def test_register_prefers_current_location_when_config_dir_exists(
    tmp_path: Path,
) -> None:
    """Registration must land in the active Desktop config, not a stale legacy file.

    With ``~/.gemini/config/`` present (the current Desktop install marker)
    and a legacy ``~/.gemini/antigravity/mcp_config.json`` also on disk, the
    registration goes to ``~/.gemini/config/mcp_config.json`` — the location
    the running IDE actually reads.
    """
    legacy = _legacy_config_path(tmp_path)
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mcpServers": {"other": {"command": "other-cmd"}}}))
    (tmp_path / ".gemini" / "config").mkdir(parents=True)

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    current = _config_path(tmp_path)
    servers = json.loads(current.read_text())["mcpServers"]
    assert servers["headroom"]["command"] == "/usr/bin/headroom"
    # The legacy file is left alone.
    assert "headroom" not in json.loads(legacy.read_text())["mcpServers"]


def test_register_uses_legacy_location_when_no_config_dir(tmp_path: Path) -> None:
    """A legacy-only install still registers into its existing config file."""
    legacy = _legacy_config_path(tmp_path)
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps({"mcpServers": {}}))

    result = _make_registrar(tmp_path).register_server(_spec())

    assert result.status == RegisterStatus.REGISTERED
    assert "headroom" in json.loads(legacy.read_text())["mcpServers"]
    assert not _config_path(tmp_path).exists()
