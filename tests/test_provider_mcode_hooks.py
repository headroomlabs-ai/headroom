from __future__ import annotations

import json
from pathlib import Path

from headroom.providers.mcode.hooks import (
    HOOK_TIMEOUT_SECONDS,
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
