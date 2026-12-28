from __future__ import annotations

import json
from pathlib import Path

import pytest

from headroom.providers.mcode.hooks import (
    HOOK_TIMEOUT_SECONDS,
    KEEP_ALIVE_COMMAND,
    MCodeHooksError,
    hooks_enabled,
    install_headroom_hooks,
    render_headroom_hooks,
    uninstall_headroom_hooks,
)


def _existing() -> str:
    return json.dumps(
        {
            "enabled": True,
            "hooks": {
                "Stop": [
                    {
                        "matcher": "",
                        "hooks": [{"type": "command", "command": "echo hi"}],
                    }
                ]
            },
        }
    )


def test_render_headroom_hooks_shape() -> None:
    hooks = render_headroom_hooks()
    assert set(hooks) == {"SessionStart", "PreToolUse"}
    for groups in hooks.values():
        handler = groups[0]["hooks"][0]
        assert handler["type"] == "command"
        assert handler["timeout"] <= HOOK_TIMEOUT_SECONDS
        assert "headroom" in handler["command"]


def test_render_headroom_hooks_uses_native_tool_names() -> None:
    hooks = render_headroom_hooks()
    assert hooks["PreToolUse"][0]["matcher"] == "bash"
    assert hooks["SessionStart"][0]["matcher"] == "startup|resume"


def test_install_creates_valid_file(tmp_path: Path) -> None:
    path = install_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["enabled"] is True
    assert "SessionStart" in data["hooks"]
    assert "PreToolUse" in data["hooks"]


def test_install_preserves_existing_entries(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(_existing(), encoding="utf-8")
    install_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "Stop" in data["hooks"]
    assert "SessionStart" in data["hooks"]


def test_install_is_idempotent(tmp_path: Path) -> None:
    install_headroom_hooks(data_dir=tmp_path)
    first = (tmp_path / "hooks.json").read_text(encoding="utf-8")
    install_headroom_hooks(data_dir=tmp_path)
    assert (tmp_path / "hooks.json").read_text(encoding="utf-8") == first


def test_install_sets_file_permissions(tmp_path: Path) -> None:
    path = install_headroom_hooks(data_dir=tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600


def test_uninstall_removes_only_headroom_entries(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(_existing(), encoding="utf-8")
    install_headroom_hooks(data_dir=tmp_path)
    uninstall_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "Stop" in data["hooks"]
    assert "SessionStart" not in data["hooks"]
    assert "PreToolUse" not in data["hooks"]


def test_uninstall_on_missing_file_is_a_noop(tmp_path: Path) -> None:
    path = uninstall_headroom_hooks(data_dir=tmp_path)
    assert not path.exists()


def _disabled() -> str:
    return json.dumps(
        {
            "enabled": False,
            "hooks": {
                "Stop": [
                    {
                        "matcher": "",
                        "hooks": [{"type": "command", "command": "echo hi"}],
                    }
                ]
            },
        }
    )


def test_install_keeps_a_disabled_hooks_file(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(_disabled(), encoding="utf-8")
    install_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    # The user turned hooks off on purpose: that stays off.
    assert data["enabled"] is False
    assert "SessionStart" in data["hooks"]
    assert "Stop" in data["hooks"]


def test_uninstall_keeps_the_disabled_setting(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(_disabled(), encoding="utf-8")
    install_headroom_hooks(data_dir=tmp_path)
    uninstall_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["enabled"] is False
    assert "SessionStart" not in data["hooks"]
    assert "Stop" in data["hooks"]


def test_install_fails_on_a_malformed_hooks_file(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(MCodeHooksError):
        install_headroom_hooks(data_dir=tmp_path)
    assert path.read_text(encoding="utf-8") == "{broken"


def test_uninstall_fails_on_a_malformed_hooks_file(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(MCodeHooksError):
        uninstall_headroom_hooks(data_dir=tmp_path)
    assert path.read_text(encoding="utf-8") == "{broken"


def test_uninstall_keeps_a_command_that_only_mentions_headroom(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(
        json.dumps(
            {
                "enabled": True,
                "hooks": {
                    "Stop": [
                        {
                            "matcher": "",
                            "hooks": [{"type": "command", "command": "echo headroom"}],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    install_headroom_hooks(data_dir=tmp_path)
    uninstall_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "Stop" in data["hooks"]
    assert data["hooks"]["Stop"][0]["hooks"][0]["command"] == "echo headroom"


def test_uninstall_removes_only_the_headroom_handler(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(
        json.dumps(
            {
                "enabled": True,
                "hooks": {
                    "Stop": [
                        {
                            "matcher": "",
                            "hooks": [
                                {"type": "command", "command": "echo hi"},
                                {"type": "command", "command": KEEP_ALIVE_COMMAND},
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    uninstall_headroom_hooks(data_dir=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    handlers = data["hooks"]["Stop"][0]["hooks"]
    assert [handler["command"] for handler in handlers] == ["echo hi"]


def test_hooks_enabled_reflects_the_file(tmp_path: Path) -> None:
    path = tmp_path / "hooks.json"
    path.write_text(_disabled(), encoding="utf-8")
    assert hooks_enabled(tmp_path) is False
    path.write_text(json.dumps({"enabled": True, "hooks": {}}), encoding="utf-8")
    assert hooks_enabled(tmp_path) is True
