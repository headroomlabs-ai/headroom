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

The hook keeps the local proxy alive. ``headroom wrap mcode`` records the
proxy it pointed the MCode provider at, and the hook starts that proxy
again when it is gone -- so a session that begins after the proxy died
still has a working upstream. The hook is best-effort: it never fails
the session start.

Compression happens inside the proxy, before the provider call, so
nothing in the agent's context has to change.

MCode caps a hook timeout at 10 seconds and names tools with their native
lowercase names (``bash``, ``read``, ``write``, ``edit``, ``task``), which
is why the Claude Code plugin's ``hooks.json`` cannot be reused as is.

The file belongs to the user, so three rules hold:

* The user's own ``enabled`` setting is kept. Turning hooks off on purpose
  stays off after the install and after the uninstall.
* A file that cannot be read or parsed is never overwritten. The install
  and the uninstall fail instead, so a broken file can be repaired by
  hand.
* Only the handlers Headroom installed are removed. A command that
  merely mentions Headroom -- ``echo headroom`` -- is the user's own.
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

# Every command Headroom has installed for this hook. The earlier command
# is kept so an upgrade can still remove the hook it installed before.
INSTALLED_COMMANDS = (
    KEEP_ALIVE_COMMAND,
    "headroom init hook ensure",
)


class MCodeHooksError(RuntimeError):
    """Raised when the MCode hooks file cannot be read, parsed or patched."""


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


def _is_headroom_handler(handler: Any) -> bool:
    """True when the handler is one Headroom installed.

    The command has to match exactly: a command that only mentions
    Headroom, like ``echo headroom``, belongs to the user.
    """
    if not isinstance(handler, dict):
        return False
    command = handler.get("command")
    if not isinstance(command, str):
        return False
    return command.strip() in INSTALLED_COMMANDS


def _is_headroom_group(group: Any) -> bool:
    """True when a hook group contains a handler Headroom installed."""
    if not isinstance(group, dict):
        return False
    for handler in group.get("hooks") or []:
        if _is_headroom_handler(handler):
            return True
    return False


def _without_headroom_handlers(groups: Any) -> list[Any]:
    """Drop the handlers Headroom installed, keeping the user's own.

    A group that mixes Headroom's handler with the user's keeps the user's
    handler; a group that only holds Headroom's handler is dropped.
    """
    kept: list[Any] = []
    for group in groups or []:
        if not isinstance(group, dict):
            kept.append(group)
            continue
        handlers = group.get("hooks")
        if not isinstance(handlers, list):
            kept.append(group)
            continue
        remaining = [handler for handler in handlers if not _is_headroom_handler(handler)]
        if len(remaining) == len(handlers):
            kept.append(group)
            continue
        if not remaining:
            continue
        trimmed = dict(group)
        trimmed["hooks"] = remaining
        kept.append(trimmed)
    return kept


def _read_hooks(path: Path) -> tuple[dict[str, Any], bool]:
    """Read the hooks file.

    Returns the payload and whether the file is new. A file that exists
    but cannot be read or parsed raises :class:`MCodeHooksError`: the
    user has to repair it, because overwriting it would throw their
    settings away.
    """
    if not path.exists():
        return {"enabled": True, "hooks": {}}, True
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MCodeHooksError(f"could not read the MCode hooks file: {path}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise MCodeHooksError(f"the MCode hooks file is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise MCodeHooksError(f"the MCode hooks file is not a JSON object: {path}")
    hooks = payload.get("hooks")
    if not isinstance(hooks, dict):
        payload["hooks"] = {}
    return payload, False


def _write_hooks(path: Path, payload: dict[str, Any]) -> None:
    """Write the hooks file with the permissions MCode expects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o600)


def validate_headroom_hooks(data_dir: Path | None = None) -> None:
    """Raise when the MCode hooks file exists but cannot be read or parsed.

    The uninstall checks this before it changes anything: a broken file
    belongs to the user, and overwriting it would throw their settings
    away.
    """
    path = mcode_hooks_path(data_dir)
    if not path.exists():
        return
    _read_hooks(path)


def install_headroom_hooks(data_dir: Path | None = None) -> Path:
    """Add the Headroom hooks to the MCode hooks file.

    Existing entries are preserved: only the handlers Headroom installed
    are replaced, so installing twice does not duplicate them and
    uninstalling leaves the user's own hooks alone. The user's own
    ``enabled`` setting is kept as well.
    """
    path = mcode_hooks_path(data_dir)
    payload, is_new = _read_hooks(path)
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)
    if is_new:
        payload["enabled"] = True
    hooks: dict[str, Any] = payload.get("hooks") or {}
    for event, groups in render_headroom_hooks().items():
        existing = hooks.get(event)
        hooks[event] = _without_headroom_handlers(existing) + groups
    payload["hooks"] = hooks
    _write_hooks(path, payload)
    return path


def uninstall_headroom_hooks(data_dir: Path | None = None) -> Path:
    """Remove the Headroom hooks, leaving the user's own entries intact."""
    path = mcode_hooks_path(data_dir)
    if not path.exists():
        return path
    payload, _is_new = _read_hooks(path)
    hooks: dict[str, Any] = payload.get("hooks") or {}
    for event, groups in list(hooks.items()):
        kept = _without_headroom_handlers(groups)
        if kept:
            hooks[event] = kept
        else:
            hooks.pop(event, None)
    payload["hooks"] = hooks
    _write_hooks(path, payload)
    return path


def hooks_enabled(data_dir: Path | None = None) -> bool:
    """Whether the MCode hooks file is enabled.

    A file without an ``enabled`` key counts as enabled, which is MCode's
    own default. A file that cannot be read counts as enabled too: the
    caller already reports the read failure.
    """
    path = mcode_hooks_path(data_dir)
    try:
        payload, _is_new = _read_hooks(path)
    except MCodeHooksError:
        return True
    return payload.get("enabled") is not False
