"""Transparent VS Code Copilot proxy configuration helpers."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import click

from headroom import fsutil
from headroom.proxy.project_context import with_project_prefix

_MARKER_START = "// --- Headroom Copilot proxy ---"
_MARKER_END = "// --- end Headroom Copilot proxy ---"
_PROXY_KEY = "github.copilot.advanced.debug.overrideProxyUrl"
_CAPI_KEY = "github.copilot.advanced.debug.overrideCapiUrl"
# Written by Headroom until #3076: it no longer exists. The modern Copilot Chat
# extension — the only one left after `GitHub.copilot` was deprecated in early
# 2026 — defines no `authType` setting in either its own configuration
# (`advanced.authPermissions`, `advanced.authProvider`,
# `advanced.debug.overrideCapiUrl`, `advanced.debug.overrideProxyUrl`,
# `advanced.debug.use*Fetcher`) or in the completions code merged into it. Still
# recognised below so a stale hand-written copy is detected, but never emitted:
# VS Code flags unknown keys, and shipping one that does nothing invited the
# conclusion that the override mechanism had stopped working.
_AUTH_KEY = "github.copilot.advanced.debug.overrideAuthType"
# A chat on VS Code's "Copilot harness" (Agent Host, the bundled Copilot SDK
# runtime) ignores both endpoint overrides and never reaches the proxy. These
# user settings pin new chats to the Local harness, which honours them. By
# VS Code 1.147 both harness preferences default to true, and the Local agent
# itself is tagged `experiment: startup`, so a rollout can switch it off; only
# an explicit user value holds against either.
LOCAL_HARNESS_SETTINGS: Mapping[str, bool] = MappingProxyType(
    {
        "chat.defaultToCopilotHarness": False,
        "chat.editor.preferCopilotHarness": False,
        "chat.editor.localAgent.enabled": True,
    }
)


def _read_settings(path: Path) -> str:
    """Read UTF-8 settings without normalizing Windows line endings or a BOM."""
    with path.open(encoding="utf-8", newline="") as settings_file:
        return settings_file.read()


def vscode_user_dir(
    *, platform: str | None = None, environ: Mapping[str, str] | None = None
) -> Path:
    """Return stable VS Code's user-data directory on macOS, Windows, or Linux."""
    env = environ if environ is not None else os.environ
    current_platform = platform or sys.platform
    home = Path(env.get("HOME") or env.get("USERPROFILE") or Path.home())
    if current_platform == "darwin":
        return home / "Library" / "Application Support" / "Code" / "User"
    if current_platform == "win32":
        appdata = env.get("APPDATA")
        if not appdata:
            raise click.ClickException("APPDATA is not set; pass --settings-file explicitly.")
        return Path(appdata) / "Code" / "User"
    return Path(env.get("XDG_CONFIG_HOME") or home / ".config") / "Code" / "User"


def vscode_settings_path(
    *, platform: str | None = None, environ: Mapping[str, str] | None = None
) -> Path:
    return vscode_user_dir(platform=platform, environ=environ) / "settings.json"


def vscode_proxy_url(port: int, project: str | None = None) -> str:
    """Return the transparent Copilot endpoint override for a Headroom proxy."""
    return str(with_project_prefix(f"http://127.0.0.1:{port}", project))


def _strip_jsonc_comments(value: str) -> str:
    """Strip JSONC comments while respecting quoted strings."""
    result: list[str] = []
    index = 0
    in_string = False
    escaped = False
    while index < len(value):
        char = value[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if value.startswith("//", index):
            next_lf = value.find("\n", index)
            next_cr = value.find("\r", index)
            breaks = [pos for pos in (next_lf, next_cr) if pos >= 0]
            if not breaks:
                break
            boundary = min(breaks)
            if value.startswith("\r\n", boundary):
                result.append("\r\n")
                index = boundary + 2
            else:
                result.append(value[boundary])
                index = boundary + 1
            continue
        if value.startswith("/*", index):
            end = value.find("*/", index + 2)
            if end < 0:
                raise click.ClickException(
                    "VS Code settings contain an unterminated block comment."
                )
            result.extend("\n" for char in value[index : end + 2] if char == "\n")
            index = end + 2
            continue
        result.append(char)
        index += 1
    return "".join(result)


def _code_end(value: str) -> int:
    """Return the offset just past the last JSONC token that is not a comment."""
    end = 0
    for match in re.finditer(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*.*?\*/|\S', value, re.DOTALL):
        if not match.group().startswith(("//", "/*")):
            end = match.end()
    return end


def _parse_settings(raw: str) -> object:
    candidate = _strip_jsonc_comments(raw)
    if candidate.startswith("\ufeff"):
        candidate = candidate[1:]
    return json.loads(re.sub(r",\s*([}\]])", r"\1", candidate))


def _validate_settings(raw: str, path: Path) -> dict[str, object]:
    try:
        parsed = _parse_settings(raw)
    except json.JSONDecodeError as exc:
        raise click.ClickException(
            f"Could not safely parse {path}: {exc}. Headroom did not overwrite it."
        ) from exc
    if not isinstance(parsed, dict):
        raise click.ClickException(f"{path} must contain a JSON object; refusing to overwrite it.")
    return parsed


def _managed_block(
    settings: Mapping[str, object], *, owns_preceding_comma: bool, line_sep: str
) -> str:
    marker = _MARKER_START + (" (comma-added)" if owns_preceding_comma else "")
    entries = f",{line_sep}".join(
        f"\t{json.dumps(key)}: {json.dumps(value)}" for key, value in settings.items()
    )
    return f"\t{marker}{line_sep}{entries}{line_sep}\t{_MARKER_END}"


def _line_span(value: str, start: int, end: int) -> tuple[int, int]:
    """Return the span of the lines overlapping ``[start, end)``.

    A bare carriage return is a line break, the same as ``\\n``. ``\\r\\n``
    stays one break, so a Windows line is not split and the byte after it
    is kept.
    """
    line_start = max(value.rfind("\n", 0, start), value.rfind("\r", 0, start)) + 1
    next_lf = value.find("\n", end)
    next_cr = value.find("\r", end)
    breaks = [index for index in (next_lf, next_cr) if index >= 0]
    if not breaks:
        return line_start, len(value)
    boundary = min(breaks)
    if value.startswith("\r\n", boundary):
        boundary += 1
    return line_start, boundary + 1


def remove_vscode_proxy_settings(path: Path) -> bool:
    """Remove Headroom's marker-owned settings without reformatting user content."""
    if not path.exists():
        return False
    raw = _read_settings(path)
    start_count = raw.count(_MARKER_START)
    end_count = raw.count(_MARKER_END)
    start = raw.find(_MARKER_START)
    end = raw.find(_MARKER_END)
    if start < 0 and end < 0:
        return False
    if start_count != 1 or end_count != 1 or end < start:
        raise click.ClickException(f"Incomplete Headroom marker block in {path}; refusing to edit.")
    # The block can begin right after a bare CR. Scanning back only to LF
    # then deletes the user setting that shares that break.
    line_start, line_end = _line_span(raw, start, end)
    prefix = raw[:line_start]
    suffix = raw[line_end:]
    # The installer owns a preceding comma only when it had to add one.
    marker_line = raw[line_start : _line_span(raw, start, start)[1]]
    code_end = _code_end(prefix)
    if "(comma-added)" in marker_line and prefix[:code_end].endswith(","):
        prefix = prefix[: code_end - 1] + prefix[code_end:]
    updated = prefix + suffix
    _validate_settings(updated, path)
    fsutil.write_text(path, updated)
    return True


def configure_vscode_proxy_settings(path: Path, proxy_url: str) -> str:
    """Add/update transparent routing while preserving all non-Headroom text.

    The block also pins new chats to the Local harness, except for a harness
    setting the user already set themselves: theirs is left alone, and
    ``copilot_harness_settings_enabled`` reports it when it bypasses Headroom.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _read_settings(path) if path.exists() else "{}\n"
    _validate_settings(raw, path)
    had_managed_block = _MARKER_START in raw or _MARKER_END in raw
    if had_managed_block:
        remove_vscode_proxy_settings(path)
        raw = _read_settings(path)
    # Parsed top-level keys, not the raw text: a key name listed in
    # settingsSync.ignoredSettings or commented out is not an override.
    elif any(key in _validate_settings(raw, path) for key in (_PROXY_KEY, _CAPI_KEY, _AUTH_KEY)):
        raise click.ClickException(
            f"{path} already configures a Copilot endpoint override outside Headroom's "
            "managed block; refusing to replace it. Remove it or use --no-configure."
        )
    user_settings = _validate_settings(raw, path)
    managed: dict[str, object] = {_PROXY_KEY: proxy_url, _CAPI_KEY: proxy_url}
    managed.update(
        {key: value for key, value in LOCAL_HARNESS_SETTINGS.items() if key not in user_settings}
    )

    # The root object's brace is the last token outside comments; a "}" in a
    # trailing comment is not it. The file already parsed as an object.
    close = _code_end(raw) - 1
    prefix_raw = raw[:close]
    # Trailing spaces on a comment, and a blank line before the brace, are
    # user text. rstrip() dropped both, so removal rewrote the file. Whitespace
    # that shares the brace's own line is still dropped: the block has to start
    # on the next line, and that layout was already not restored byte for byte.
    stripped = prefix_raw.rstrip()
    trailing = prefix_raw[len(stripped) :]
    before = prefix_raw if trailing.endswith(("\n", "\r")) else stripped
    after = raw[close:]
    # The separator goes right after the last token: appended after a trailing
    # line comment it would be commented out.
    code_end = _code_end(before)
    needs_comma = not before[:code_end].endswith(("{", ","))
    separator = "," if needs_comma else ""
    line_sep = "\r\n" if "\r\n" in raw else "\n"
    newline = "" if before.endswith(("\n", "\r")) else line_sep
    updated = (
        before[:code_end]
        + separator
        + before[code_end:]
        + newline
        + _managed_block(managed, owns_preceding_comma=needs_comma, line_sep=line_sep)
        + line_sep
        + after
    )
    written = _validate_settings(updated, path)
    if any(written.get(key) != value for key, value in managed.items()):
        raise click.ClickException(
            f"Could not add active settings to {path}. Headroom did not overwrite it."
        )
    fsutil.write_text(path, updated)
    return "updated" if had_managed_block else "added"


def copilot_harness_settings_enabled(path: Path) -> list[str]:
    """Return the harness settings in ``path`` that send new chats around Headroom."""
    settings = _validate_settings(_read_settings(path), path)
    return [
        key for key, local in LOCAL_HARNESS_SETTINGS.items() if settings.get(key) is (not local)
    ]


def unrouted_vscode_profiles(user_dir: Path) -> list[tuple[str, Path]]:
    """Return ``(name, settings.json)`` for profiles that ignore ``user_dir/settings.json``.

    A window in a profile with its own settings reads only that profile's
    settings.json, and Copilot takes its endpoint overrides from user settings
    alone, so overrides in the user directory's settings.json never reach it.
    A directory that is not a VS Code user directory has no profiles.
    """
    try:
        state = json.loads(
            (user_dir / "globalStorage" / "storage.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return []
    profiles = state.get("userDataProfiles") if isinstance(state, dict) else None
    unrouted: list[tuple[str, Path]] = []
    for profile in profiles if isinstance(profiles, list) else []:
        if not isinstance(profile, dict):
            continue
        flags = profile.get("useDefaultFlags")
        location = profile.get("location")
        # VS Code names local profile folders hash(uuid).toString(16); any other
        # location (a remote URI) is not a folder under profiles/.
        if (isinstance(flags, dict) and flags.get("settings")) or not (
            isinstance(location, str) and re.fullmatch(r"[\w-]+", location)
        ):
            continue
        path = user_dir / "profiles" / location / "settings.json"
        try:
            settings = _parse_settings(_read_settings(path))
        except (OSError, ValueError, click.ClickException):
            settings = None
        # Only live settings count: the managed-block marker is itself a comment.
        if isinstance(settings, dict) and _PROXY_KEY in settings and _CAPI_KEY in settings:
            continue
        name = profile.get("name")
        unrouted.append((name if isinstance(name, str) else location, path))
    return unrouted
