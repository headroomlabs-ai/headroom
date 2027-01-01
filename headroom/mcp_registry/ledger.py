"""Headroom-owned MCP install ledger.

The ledger tracks MCP servers that Headroom registered on the user's behalf
when the target agent config cannot carry Headroom-specific ownership markers.
It lets unwrap remove only entries still matching the spec Headroom installed,
preserving user-managed MCP servers with the same name.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from headroom import fsutil, paths

from .base import ServerSpec

_LEDGER_FILE = "mcp_installs.json"


class LedgerMutationError(ValueError):
    """Raised when a ledger cannot be safely updated."""


def ledger_path() -> Path:
    """Return the Headroom MCP install ledger path."""
    return paths.workspace_dir() / _LEDGER_FILE


def _fingerprint_unsupported(value: Any) -> Any:
    """Encode option values JSON cannot (TOML dates and times) without raising.

    A recorded spec never carried such a value, so any entry that has one
    fingerprints differently and is treated as user-managed, not adopted.
    Values JSON already supports are unaffected, so earlier fingerprints hold.
    """
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        return {"$toml": type(value).__name__, "value": iso()}
    return {"$unsupported": type(value).__name__}


def spec_fingerprint(spec: ServerSpec) -> str:
    """Stable fingerprint for a registered MCP server spec."""
    payload: dict[str, Any] = {
        "name": spec.name,
        "command": spec.command,
        "args": list(spec.args),
        "env": dict(sorted(spec.env.items())),
    }
    # Preserve fingerprints recorded before enable/disable state was tracked.
    if not spec.enabled:
        payload["enabled"] = False
    if spec.extra:
        payload["extra"] = spec.extra
    raw = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=_fingerprint_unsupported
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def record_install(
    agent: str,
    spec: ServerSpec,
    *,
    path: Path | None = None,
    ownership_key: str | None = None,
) -> None:
    """Record that Headroom installed ``spec`` for ``agent``."""
    ledger_file = path or ledger_path()
    # Automatic installs must recover from a stale or damaged ledger. The
    # explicit reconcile route performs strict validation before config writes.
    data = _read_ledger(ledger_file)
    agents = data.get("agents")
    if not isinstance(agents, dict):
        agents = {}
        data["agents"] = agents
    agent_entry = agents.get(agent)
    if not isinstance(agent_entry, dict):
        agent_entry = {}
        agents[agent] = agent_entry
    agent_entry[ownership_key or spec.name] = {
        "fingerprint": spec_fingerprint(spec),
        "installed_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_ledger(ledger_file, data)


def clear_install(
    agent: str,
    server_name: str,
    *,
    path: Path | None = None,
    ownership_key: str | None = None,
) -> None:
    """Remove one ledger entry if present."""
    ledger_file = path or ledger_path()
    data = _read_ledger(ledger_file)
    agents = data.get("agents")
    if not isinstance(agents, dict):
        return
    agent_entry = agents.get(agent)
    key = ownership_key or server_name
    if not isinstance(agent_entry, dict) or key not in agent_entry:
        return
    del agent_entry[key]
    if not agent_entry:
        del agents[agent]
    if not agents:
        data.pop("agents", None)
    _write_ledger(ledger_file, data)


def headroom_installed_matching(
    agent: str,
    current_spec: ServerSpec | None,
    *,
    path: Path | None = None,
    ownership_key: str | None = None,
) -> bool:
    """Return True when the ledger says Headroom installed ``current_spec``."""
    if current_spec is None:
        return False
    ledger_file = path or ledger_path()
    data = _read_ledger(ledger_file)
    try:
        entry = data["agents"][agent][ownership_key or current_spec.name]
    except (KeyError, TypeError):
        return False
    if not isinstance(entry, dict):
        return False
    return entry.get("fingerprint") == spec_fingerprint(current_spec)


def validate_ledger_for_mutation(path: Path | None = None) -> None:
    """Reject malformed ledger structure before a config mutation."""
    _read_ledger(path or ledger_path(), for_mutation=True)


def _read_ledger(path: Path, *, for_mutation: bool = False) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        if for_mutation:
            raise LedgerMutationError(f"MCP install ledger is unreadable: {path}") from exc
        return {}
    except UnicodeDecodeError as exc:
        if for_mutation:
            raise LedgerMutationError(f"MCP install ledger is not valid UTF-8: {path}") from exc
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        if for_mutation:
            raise LedgerMutationError(f"MCP install ledger is invalid JSON: {path}") from exc
        return {}
    if not isinstance(data, dict):
        if for_mutation:
            raise LedgerMutationError(f"MCP install ledger must contain a JSON object: {path}")
        return {}
    if for_mutation:
        for section in ("agents",):
            # An *absent* section is a valid empty ledger, not a malformed one.
            # ``clear_install`` pops ``agents`` once its last entry is removed, so
            # a fully-unwrapped ledger is exactly ``{}`` — and ``record_install``
            # likewise treats a missing ``agents`` as empty. Rejecting it here made
            # the very next mutation (e.g. ``headroom mcp adopt``) fail with a
            # bogus "malformed" error after an ordinary unwrap. A section that is
            # *present* but not a dict (e.g. ``{"agents": null}``) is still
            # malformed — so key-absence, not a ``None`` value, is what is skipped.
            if section not in data:
                continue
            section_data = data.get(section)
            if not isinstance(section_data, dict) or any(
                not isinstance(agent_entry, dict)
                or any(
                    not isinstance(server_entry, dict)
                    or not isinstance(server_entry.get("fingerprint"), str)
                    or not isinstance(server_entry.get("installed_at"), str)
                    for server_entry in agent_entry.values()
                )
                for agent_entry in section_data.values()
            ):
                raise LedgerMutationError(f"MCP install ledger section {section!r} is malformed")
    return data


def _write_ledger(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fsutil.write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")
