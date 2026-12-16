"""OpenCode MCP registrar.

OpenCode stores MCP server configuration under ``~/.config/opencode/opencode.json``
(or ``opencode.jsonc``, if present) under the top-level ``mcp`` key. This registrar
edits that JSON file directly.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

from headroom import fsutil
from headroom.install.paths import opencode_config_path

from .base import (
    MCPRegistrar,
    RegisterResult,
    RegisterStatus,
    ServerSpec,
    _diff_specs,
    _specs_equivalent,
)

logger = logging.getLogger(__name__)


def _parse_json_loose(raw: str) -> dict[str, Any] | None:
    """Parse JSON or JSONC text, returning ``None`` if it can't be parsed as an object.

    Standard JSON is tried first so URLs containing ``//`` are never touched.
    The JSONC fallback reuses the OpenCode provider's string-aware stripping
    of ``//`` and ``/* */`` comments and trailing commas, so this accepts the
    same files ``headroom wrap``/``install`` already edit.
    """
    raw = raw.lstrip("\ufeff")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Imported here: headroom.providers.opencode imports this package.
        from headroom.providers.opencode.config import (
            _strip_jsonc_comments,
            _strip_jsonc_trailing_commas,
        )

        # The stripper treats an unterminated ``/*`` as running to EOF. That is
        # malformed input, and accepting what precedes it would let the write
        # path drop the rest of the file. A ``*/`` appended after a newline
        # survives stripping unless it closes such a comment.
        if not _strip_jsonc_comments(raw + "\n*/").endswith("*/"):
            return None
        cleaned = _strip_jsonc_trailing_commas(_strip_jsonc_comments(raw))
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON/JSONC file, returning empty dict if absent or unparseable.

    Safe for READ-ONLY callers only. Do NOT use before a full-file rewrite:
    an unparseable existing file returns ``{}`` here, and writing that back
    would destroy the user's other config. Use :func:`_read_json_for_write`
    on the write path instead.
    """
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    return _parse_json_loose(raw) or {}


class _MalformedConfigError(Exception):
    """The target config file exists but is not a parseable JSON object.

    Raised on the write path so we refuse to clobber a config we can't safely
    merge into, rather than silently overwriting the user's other settings.
    """


def _read_json_for_write(path: Path) -> dict[str, Any]:
    """Read a JSON/JSONC object for a subsequent full-file rewrite.

    Returns ``{}`` only when the file is absent or empty (safe to start fresh).
    JSONC comments and trailing commas are stripped before parsing, matching
    the loose JSONC handling used by the OpenCode provider-block writer — note the rewritten
    file loses any comments it had. If the file exists with content but still
    does not parse as a JSON object, raise :class:`_MalformedConfigError` so
    the caller aborts instead of overwriting unrelated user config — the
    OpenCode config file holds ``theme``/``model``/``provider``/other MCP
    servers alongside the ``mcp`` block.
    """
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")  # OSError propagates to the caller
    except UnicodeDecodeError as exc:
        raise _MalformedConfigError(f"not valid UTF-8: {exc}") from exc
    if not raw.strip():
        return {}
    data = _parse_json_loose(raw)
    if data is None:
        raise _MalformedConfigError("not valid JSON/JSONC")
    return data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fsutil.write_text(path, json.dumps(data, indent=2) + "\n")


def _entry_to_spec(name: str, entry: dict[str, Any]) -> ServerSpec:
    command_value = entry.get("command")
    if isinstance(command_value, list):
        args = tuple(str(x) for x in command_value[1:])
        command = str(command_value[0])
    else:
        command = str(command_value) if command_value else ""
        args = ()
    env_value = entry.get("environment", entry.get("env", {}))
    env: dict[str, str] = {}
    if isinstance(env_value, dict):
        env = {str(k): str(v) for k, v in env_value.items()}
    extra = {
        key: value
        for key, value in entry.items()
        if key not in {"type", "command", "environment", "env", "enabled"}
    }
    return ServerSpec(
        name=name,
        command=command,
        args=args,
        env=env,
        enabled=entry.get("enabled") is not False,
        extra=extra,
    )


def _spec_to_entry(spec: ServerSpec) -> dict[str, Any]:
    entry: dict[str, Any] = {
        **spec.extra,
        "type": "local",
        "command": [spec.command, *spec.args],
        "enabled": spec.enabled,
    }
    if spec.env:
        entry["environment"] = dict(spec.env)
    return entry


def _valid_timeout(value: Any) -> bool:
    """Match OpenCode's positive, JSON-safe integer timeout constraint."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value <= 2**53 - 1
        and (isinstance(value, int) or value.is_integer())
    )


class OpencodeRegistrar(MCPRegistrar):
    """Register MCP servers with OpenCode."""

    name = "opencode"
    display_name = "OpenCode"

    def __init__(self, *, config_path: Path | None = None) -> None:
        self._config_path = config_path or opencode_config_path()

    def detect(self) -> bool:
        if shutil.which("opencode"):
            return True
        return self._config_path.parent.is_dir()

    def get_server(self, server_name: str) -> ServerSpec | None:
        data = _read_json(self._config_path)
        mcp = data.get("mcp", {})
        if not isinstance(mcp, dict):
            return None
        entry = mcp.get(server_name)
        if not isinstance(entry, dict):
            return None
        return _entry_to_spec(server_name, entry)

    def register_server(self, spec: ServerSpec, *, force: bool = False) -> RegisterResult:
        if "timeout" in spec.extra and not _valid_timeout(spec.extra["timeout"]):
            return RegisterResult(
                RegisterStatus.FAILED,
                "timeout must be a positive integer no greater than 9007199254740991",
            )
        existing = self.get_server(spec.name)

        # An unspecified timeout does not change how the requested server is
        # launched. Accept it without writing or adopting the user's options;
        # the complete spec still participates in ownership fingerprints.
        comparable = existing
        if (
            existing is not None
            and "timeout" not in spec.extra
            and _valid_timeout(existing.extra.get("timeout"))
        ):
            comparable = replace(
                existing, extra={k: v for k, v in existing.extra.items() if k != "timeout"}
            )
        if comparable is not None and _specs_equivalent(comparable, spec):
            return RegisterResult(RegisterStatus.ALREADY, "matches current configuration")

        if existing is not None and not force:
            return RegisterResult(
                RegisterStatus.MISMATCH,
                _diff_specs(existing, spec),
            )

        if existing is not None and force:
            # Remove the existing entry before rewriting.
            self.unregister_server(spec.name)

        return self._write_entry(spec)

    def prepare_refresh(self, spec: ServerSpec) -> ServerSpec:
        """Keep local options when refreshing a local stdio server.

        Remote URL, headers and OAuth settings are invalid on local entries.
        Preserve only options supported by the destination transport.
        """
        existing = self.get_server(spec.name)
        extra = dict(spec.extra)
        if existing is not None:
            for key in ("timeout", "cwd"):
                if key in existing.extra:
                    if key == "timeout" and not _valid_timeout(existing.extra[key]):
                        continue
                    extra.setdefault(key, existing.extra[key])
        enabled = spec.enabled
        if existing is not None and not existing.enabled:
            enabled = False
        return replace(spec, extra=extra, enabled=enabled)

    def unregister_server(self, server_name: str) -> bool:
        data = _read_json(self._config_path)
        mcp = data.get("mcp", {})
        if not isinstance(mcp, dict):
            return False
        if server_name not in mcp:
            return False
        del mcp[server_name]
        if not mcp:
            data.pop("mcp", None)
        try:
            _write_json(self._config_path, data)
        except OSError:
            return False
        return True

    def _write_entry(self, spec: ServerSpec) -> RegisterResult:
        try:
            self._config_path.parent.mkdir(parents=True, exist_ok=True)
            data = _read_json_for_write(self._config_path)
            mcp = data.setdefault("mcp", {})
            if not isinstance(mcp, dict):
                mcp = {}
                data["mcp"] = mcp
            mcp[spec.name] = _spec_to_entry(spec)
            _write_json(self._config_path, data)
        except _MalformedConfigError as exc:
            # Refuse to overwrite: the config file holds theme/model/provider
            # and other MCP servers that a blind rewrite would wipe.
            return RegisterResult(
                RegisterStatus.FAILED,
                f"{self._config_path} exists but is not valid JSON ({exc}); "
                "refusing to overwrite. Fix or remove the file, then re-run.",
            )
        except OSError as exc:
            return RegisterResult(
                RegisterStatus.FAILED, f"could not write {self._config_path}: {exc}"
            )
        return RegisterResult(RegisterStatus.REGISTERED, f"wrote to {self._config_path}")
