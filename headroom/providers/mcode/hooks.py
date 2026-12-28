"""MCode hook helpers.

MCode runs a shell command when an agent lifecycle event happens. The
configuration lives in ``<data dir>/hooks.json``::

    {
      "enabled": true,
      "hooks": {
        "SessionStart": [
          {
            "matcher": "startup|resume",
            "hooks": [
              {
                "type": "command",
                "name": "Headroom proxy keep-alive",
                "command": "headroom init hook ensure --agent mcode",
                "timeout": 10
              }
            ]
          }
        ]
      }
    }

The hook keeps the local proxy alive. `headroom wrap mcode` records the
proxy it pointed the MCode provider at, and the hook starts that proxy
again when it is gone -- so a session that begins after the proxy died
still has a working upstream. The hook is best-effort: it never fails
the session start.

Compression happens inside the proxy, before the provider call, so
nothing in the agent's context has to change.

MCode caps a hook timeout at 10 seconds and names tools with their native
lowercase names (``bash``, ``read``, ``write``, ``edit``, ``task``), which
is why the Claude Code plugin's ``hooks.json`` cannot be reused as is.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from headroom.providers.mcode.config import BACKUP_SUFFIX, mcode_data_dir

# Marker used to recognise (and remove) the hooks Headroom owns.
HOOK_MARKER = "headroom"

# MCode rejects hook timeouts above 10 seconds.
HOOK_TIMEOUT_SECONDS = 10

# Command that makes sure the recorded MCode proxy is alive.
KEEP_ALIVE_COMMAND = "headroom init hook ensure --agent mcode"


def mcode_hooks_path(data_dir: Path | None = None) -> Path:
    """Path of the MCode hooks file."""
    return mcode_data_dir(data_dir) / "hooks.json"


def _handler() -> dict[str, Any]:
    return {
        "type": "command",
        "name": "Headroom proxy keep-alive",
        "command": KEEP_ALIVE_COMMAND,
        "timeout": HOOK_TIMEOUT_SECONDS,
    }


def render_headroom_hooks() -> dict[str, list[dict[str, Any]]]:
    """Return the hook groups Headroom owns.

    ``SessionStart`` makes sure the proxy is up before the first model
    call; ``PreToolUse`` re-checks it before shell commands, which is when
    a user is most likely to notice a dead proxy.
    """
    return {
        "SessionStart": [
            {
                "matcher": "startup|resume",
                "hooks": [_handler()],
            }
        ],
        "PreToolUse": [
            {
                "matcher": "bash",
                "hooks": [_handler()],
            }
        ],
    }


def _is_headroom_group(group: Any) -> bool:
    """True when a hook group belongs to Headroom."""
    if not isinstance(group, dict):
        return False
    for handler in group.get("hooks") or []:
        if not isinstance(handler, dict):
            continue
        command = handler.get("command")
        if isinstance(command, str) and HOOK_MARKER in command:
            return True
    return False


def _read_hooks(path: Path) -> dict[str, Any]:
    """Read the existing hooks file, tolerating a missing or broken file."""
    if not path.exists():
        return {"enabled": True, "hooks": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"enabled": True, "hooks": {}}
    if not isinstance(payload, dict):
        return {"enabled": True, "hooks": {}}
    hooks = payload.get("hooks")
    if not isinstance(hooks, dict):
        payload["hooks"] = {}
    return payload


def _write_hooks(path: Path, payload: dict[str, Any]) -> None:
    """Write the hooks file with the permissions MCode expects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)


def install_headroom_hooks(data_dir: Path | None = None) -> Path:
    """Add the Headroom hooks to the MCode hooks file.

    Existing entries are preserved: only groups whose command mentions
    Headroom are replaced, so installing twice does not duplicate them and
    uninstalling leaves the user's own hooks alone.
    """
    path = mcode_hooks_path(data_dir)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)
    payload = _read_hooks(path)
    payload["enabled"] = True
    hooks: dict[str, Any] = payload.get("hooks") or {}
    for event, groups in render_headroom_hooks().items():
        existing = hooks.get(event)
        kept = [group for group in (existing or []) if not _is_headroom_group(group)]
        hooks[event] = kept + groups
    payload["hooks"] = hooks
    _write_hooks(path, payload)
    return path


def uninstall_headroom_hooks(data_dir: Path | None = None) -> Path:
    """Remove the Headroom hooks, leaving the user's own entries intact."""
    path = mcode_hooks_path(data_dir)
    if not path.exists():
        return path
    payload = _read_hooks(path)
    hooks: dict[str, Any] = payload.get("hooks") or {}
    for event, groups in list(hooks.items()):
        kept = [group for group in (groups or []) if not _is_headroom_group(group)]
        if kept:
            hooks[event] = kept
        else:
            hooks.pop(event, None)
    payload["hooks"] = hooks
    _write_hooks(path, payload)
    return path
