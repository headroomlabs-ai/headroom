"""Durable agent initialization commands."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from headroom import fsutil
from headroom._subprocess import run
from headroom.binaries import which_outside_cwd

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

import click
from click.core import ParameterSource

from headroom.cli.port_discovery import (
    DEFAULT_PROXY_PORT,
    env_port,
    loopback_port,
    reconcile_default_port,
    warn_codex_provider_port_change,
)
from headroom.install.models import (
    ConfigScope,
    DeploymentManifest,
    InstallPreset,
    RuntimeKind,
    SupervisorKind,
)
from headroom.install.paths import (
    claude_settings_path,
    codex_config_path,
    codex_home_dir,
    codex_hooks_path,
    codex_project_config_path,
    profile_root,
    validate_profile_name,
)
from headroom.install.planner import build_manifest
from headroom.install.providers import _apply_unix_env_scope, _apply_windows_env_scope
from headroom.install.runtime import (
    acquire_runtime_start_lock,
    resolve_headroom_command,
    runtime_ownership,
    runtime_status,
    start_detached_agent,
    start_persistent_docker,
    stop_runtime,
    wait_ready,
)
from headroom.install.state import ManifestError, load_manifest, save_manifest
from headroom.install.supervisors import start_supervisor
from headroom.providers.claude import TOOL_SEARCH_DEFAULT, TOOL_SEARCH_ENV
from headroom.providers.claude.runtime import (
    REMOTE_CONTROL_BASE_URL_ENV,
    TOOL_SEARCH_FOUNDRY_DEFAULT,
    detect_claude_code_version,
    is_custom_anthropic_base_url,
    remote_control_applies_to_auth,
    remote_control_gate_active,
    remote_control_gate_message,
)
from headroom.providers.codex.config_toml import (
    loads_codex_config,
    remove_marked_block,
    root_assignment_lines,
    split_toml_lines,
    top_level_lines,
)
from headroom.providers.codex.install import (
    CodexAuthConfigError,
    build_codex_auth_config,
    codex_supports_websockets,
    codex_uses_chatgpt_auth,
)
from headroom.providers.codex.threads import retag_to_headroom
from headroom.providers.registry import _litellm_provider

from .main import main

logger = logging.getLogger(__name__)


_VERBOSE_HANDLER_ATTR = "_headroom_init_verbose_handler"

_GLOBAL_PROFILE = "init-user"
_CLAUDE_HOOK_MARKER = "headroom-init-claude"
_COPILOT_HOOK_MARKER = "headroom-init-copilot"
_CODEX_HOOK_MARKER = "headroom-init-codex"
_CODEX_PROVIDER_MARKER_START = "# --- Headroom init provider ---"
_CODEX_PROVIDER_MARKER_END = "# --- end Headroom init provider ---"
_CODEX_FEATURE_MARKER_START = "# --- Headroom init features ---"
_CODEX_FEATURE_MARKER_END = "# --- end Headroom init features ---"
_SUPPORTED_TARGETS = ("claude", "copilot", "codex", "openclaw")
_LOCAL_TARGETS = {"claude", "codex"}
_GLOBAL_TARGETS = {"claude", "copilot", "codex", "openclaw"}
_STARTUP_READY_TIMEOUT_SECONDS = 15
# External kill timeout Claude/Copilot/Codex apply to the `headroom init hook
# ensure` command itself. Must stay above the internal wait_ready(45s) call in
# _ensure_profile_running for a cold start (measured 15.9-36.9s in #3417) --
# otherwise the host kills the hook before a first-ever proxy start can ever
# report ready, and every session is permanently cold.
_HOOK_ENSURE_TIMEOUT_SECONDS = 60
_TOML_TABLE_HEADER_RE = re.compile(r"^[ \t]*(?:\[\[[^\]\r\n]+\]\]|\[[^\]\r\n]+\])[ \t]*(?:#.*)?$")
_ROOT_PROVIDER_KEY_RE = re.compile(r"[ \t]*(?:model_provider|openai_base_url)[ \t]*=")
_TOML_FEATURES_NAME_RE = r"(?:features|\"features\"|'features')"
_TOML_CODEX_HOOKS_NAME_RE = r"(?:codex_hooks|\"codex_hooks\"|'codex_hooks')"
_CODEX_FEATURES_TABLE_RE = re.compile(
    rf"^[ \t]*\[[ \t]*{_TOML_FEATURES_NAME_RE}[ \t]*\][ \t]*(?:#.*)?$"
)
_CODEX_FEATURES_DOTTED_LEGACY_RE = re.compile(
    rf"^[ \t]*{_TOML_FEATURES_NAME_RE}[ \t]*\.[ \t]*{_TOML_CODEX_HOOKS_NAME_RE}[ \t]*="
)
_CODEX_FEATURES_LEGACY_KEY_RE = re.compile(rf"^[ \t]*{_TOML_CODEX_HOOKS_NAME_RE}[ \t]*=")


def _command_string(parts: list[str]) -> str:
    if os.name == "nt":
        # Normalize backslash paths to forward slashes so hook commands
        # work when Claude Code executes them via Git Bash (#724).
        parts = [p.replace("\\", "/") for p in parts]
        return subprocess.list2cmdline(parts)
    return shlex.join(parts)


def _hook_command(*parts: str) -> str:
    return _command_string([*resolve_headroom_command(), "init", "hook", "ensure", *parts])


def _powershell_matcher() -> str:
    return "Bash|PowerShell" if os.name == "nt" else "Bash"


def _enable_verbose_logging() -> None:
    """Attach a stderr handler to the init logger at DEBUG level.

    Idempotent: calling this multiple times in one process (e.g. when nested
    subcommands are invoked) leaves exactly one handler attached. Does NOT
    mutate stdout; all verbose output goes to stderr so ``headroom init``
    can still be composed in pipes that consume stdout.
    """

    if getattr(logger, _VERBOSE_HANDLER_ATTR, None) is not None:
        return
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter("[headroom init] %(message)s"))
    handler.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    setattr(logger, _VERBOSE_HANDLER_ATTR, handler)


def _local_profile(cwd: Path | None = None) -> str:
    root = (cwd or Path.cwd()).resolve()
    slug = "".join(
        ch if (ch.isascii() and ch.isalnum()) or ch in "-._" else "-" for ch in root.name.lower()
    ).strip("-")
    try:
        raw = str(root).encode("utf-8")
    except UnicodeEncodeError:
        # A POSIX directory name that is not valid UTF-8 is carried by pathlib as
        # surrogate escapes. Hash the native bytes; valid paths keep their IDs.
        raw = os.fsencode(root)
    digest = sha1(raw).hexdigest()[:8]
    return validate_profile_name(f"init-{slug or 'repo'}-{digest}")


def _runtime_profile(global_scope: bool, cwd: Path | None = None) -> str:
    return _GLOBAL_PROFILE if global_scope else _local_profile(cwd)


def _copilot_config_path() -> Path:
    return Path.home() / ".copilot" / "config.json"


def _codex_hooks_path(global_scope: bool) -> Path:
    # User scope follows Codex's own home resolution (CODEX_HOME, else ~/.codex)
    # so `init -g codex` writes the hooks file Codex will actually load.
    if global_scope:
        return codex_hooks_path()
    return Path.cwd() / ".codex" / "hooks.json"


def _claude_scope_path(global_scope: bool) -> Path:
    if global_scope:
        return claude_settings_path()
    return Path.cwd() / ".claude" / "settings.local.json"


def _codex_scope_path(global_scope: bool) -> Path:
    if global_scope:
        return codex_config_path()
    return codex_project_config_path()


def _json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return {}
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as e:
        # This is a user-owned file (e.g. ~/.claude/settings.json or Codex's
        # hooks.json) that the callers read-merge-write. Returning {} would make
        # the following _write_json overwrite it, silently discarding the user's
        # settings; letting the raw JSONDecodeError propagate crashes `headroom
        # init` with a traceback. Abort with an actionable message so the user
        # can fix the JSON (or move it aside) without losing it.
        raise click.ClickException(
            f"{path} contains invalid JSON ({e}); fix it and re-run, or move it aside."
        ) from e
    return payload if isinstance(payload, dict) else {}


_UNSET = object()
_SCOPE_PROJECT_ROOT: ContextVar[Any] = ContextVar("init_scope_project_root", default=_UNSET)


@contextmanager
def _project_scope(root: Path | None) -> Iterator[None]:
    """Bind the explicit project root (or None for user scope) for init writes."""
    token = _SCOPE_PROJECT_ROOT.set(root)
    try:
        yield
    finally:
        _SCOPE_PROJECT_ROOT.reset(token)


def _is_known_global_config(path: Path) -> bool:
    target = Path(os.path.abspath(path))
    candidates = (
        claude_settings_path(),
        codex_config_path(),
        codex_hooks_path(),
        _copilot_config_path(),
    )
    return any(target == Path(os.path.abspath(candidate)) for candidate in candidates)


def _check_project_write(path: Path, *, project_root: Any = _UNSET) -> Path | None:
    """Refuse a symlinked project-scope target before reading or writing it.

    Callers that know the scope pass ``project_root=Path.cwd()`` for local
    scope or ``project_root=None`` for user scope (so global config dirs under
    ``CLAUDE_CONFIG_DIR``/``CODEX_HOME`` keep dotfile symlinks). Direct helper
    calls without an explicit scope fall back to cwd containment, then to the
    nearest existing ancestor unless the path is a known user-global config.
    """
    if project_root is _UNSET:
        project_root = _SCOPE_PROJECT_ROOT.get()
    if project_root is _UNSET:
        root = fsutil.project_root_for(path)
        if (
            root is None
            and not fsutil.is_home_path(Path.cwd())
            and not _is_known_global_config(path)
        ):
            candidate = fsutil.nearest_existing_dir(path.parent)
            root = None if fsutil.is_home_path(candidate) else candidate
    else:
        root = project_root  # type: ignore[assignment]
        if root is not None and fsutil.is_home_path(root):
            root = None
    if root is not None:
        fsutil.check_write_path(path, root=root)
    return root


def _write_text(path: Path, content: str, *, project_root: Any = _UNSET) -> None:
    """Write *path*, refusing symlinks and confining project-scope targets."""
    root = _check_project_write(path, project_root=project_root)
    if root is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fsutil.write_text(path, content)
    else:
        fsutil.makedirs_confined(path.parent, root=root)
        fsutil.write_text(path, content, follow_symlinks=False, root=root)


def _write_json(path: Path, payload: dict[str, Any], *, project_root: Any = _UNSET) -> None:
    logger.debug("write json: %s (keys=%s)", path, sorted(payload.keys()))
    _write_text(path, json.dumps(payload, indent=2) + "\n", project_root=project_root)


_CLAUDE_INIT_STATE_FILENAME = ".headroom_init_state.json"


def _claude_init_state_path(settings_path: Path) -> Path:
    return settings_path.parent / _CLAUDE_INIT_STATE_FILENAME


def _claude_init_symlinked_path(settings_path: Path) -> Path | None:
    """The first of the paths init writes for *settings_path* that is a symlink, if any."""
    for candidate in (settings_path.parent, settings_path, _claude_init_state_path(settings_path)):
        try:
            if stat.S_ISLNK(os.lstat(candidate).st_mode):
                return candidate
        except OSError:
            continue
    return None


def _claude_init_state_is_safe(settings_path: Path) -> bool:
    return _claude_init_symlinked_path(settings_path) is None


def _read_claude_init_owned_env(settings_path: Path) -> dict[str, str]:
    """Env keys local init inserted into *settings_path*, with the values it wrote."""
    if not _claude_init_state_is_safe(settings_path):
        return {}
    state_path = _claude_init_state_path(settings_path)
    try:
        if not stat.S_ISREG(os.lstat(state_path).st_mode):
            return {}
        payload = json.loads(fsutil.read_text(state_path))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    owned = payload.get("owned_env")
    if not isinstance(owned, dict):
        return {}
    return {
        key: value
        for key, value in owned.items()
        if isinstance(key, str) and isinstance(value, str)
    }


def _write_claude_init_owned_env(
    settings_path: Path, owned: dict[str, str], *, project_root: Any = _UNSET
) -> None:
    if not _claude_init_state_is_safe(settings_path):
        return
    state_path = _claude_init_state_path(settings_path)
    try:
        if not owned:
            state_path.unlink(missing_ok=True)
            return
        _write_text(
            state_path,
            json.dumps({"version": 1, "owned_env": owned}, indent=2) + "\n",
            project_root=project_root,
        )
    except OSError:
        # Best effort: without the record, unwrap preserves an existing pref.
        logger.debug("could not record Claude init env ownership at %s", state_path)


def _claude_proxy_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


# Which ANTHROPIC_BASE_URL `init claude` wrote into which Claude settings file
# (#4950), kept in its own file beside the profile's manifest:
# {"<settings path>": "<url>" | null}. Null after a `--no-routing` init: init
# owns no routing in that file. Not a manifest mutation: those are replayed by
# `install stop`/`remove` through the Claude reverter, which would read this
# record as saved settings to restore and delete the user's own values.
_CLAUDE_ROUTING_FILE = "claude-routing.json"


def _load_manifest_quietly(profile: str) -> DeploymentManifest | None:
    try:
        return load_manifest(profile)
    except ManifestError:
        return None


def _claude_routing_records_path(profile: str) -> Path:
    return profile_root(profile) / _CLAUDE_ROUTING_FILE


def _claude_routing_records(profile: str) -> dict[str, str | None] | None:
    """Recorded routing per settings file, or None for a profile without records.

    None means the profile predates ownership records (or never set up
    Claude): the caller cannot tell what init wrote. A file that exists but
    cannot be read is treated as empty, so nothing is claimed from it.
    """
    path = _claude_routing_records_path(profile)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): (str(value) if value else None) for key, value in payload.items()}


def _claude_routing_key(settings_path: Path) -> str:
    """Canonical identity of a settings file for routing records (resolved once at write)."""
    try:
        return str(settings_path.resolve())
    except OSError:
        return os.path.abspath(str(settings_path))


def _claude_routing_evidence(
    records: dict[str, str | None] | None, settings_path: Path
) -> tuple[str, str | None]:
    """Return ``(kind, value)`` evidence for *settings_path*: none, canonical, conflict, or alias_only."""
    if records is None:
        return "none", None
    direct = _claude_routing_key(settings_path)
    if direct in records:
        canonical_value = records[direct]
        if any(
            value != canonical_value
            for key, value in records.items()
            if key != direct and os.path.realpath(key) == direct
        ):
            return "conflict", None
        return "canonical", canonical_value
    values = {value for key, value in records.items() if os.path.realpath(key) == direct}
    if not values:
        return "none", None
    if len(values) > 1:
        return "conflict", None
    return "alias_only", next(iter(values))


def _record_claude_routing(profile: str, settings_path: Path, base_url: str | None) -> None:
    records = _claude_routing_records(profile) or {}
    direct = _claude_routing_key(settings_path)
    # Drop alias keys for this file so only the latest decision is recorded.
    records = {key: value for key, value in records.items() if os.path.realpath(key) != direct}
    records[direct] = base_url
    path = _claude_routing_records_path(profile)
    path.parent.mkdir(parents=True, exist_ok=True)
    fsutil.write_text(path, json.dumps(records, indent=2, sort_keys=True) + "\n")


def _url_origin(url: str) -> str:
    """``scheme://host[:port]`` of ``url``: no userinfo, path or query, which can hold credentials."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return "(unparseable URL)"
    if ":" in host:
        host = f"[{host}]"
    return f"{parts.scheme}://{host}{f':{port}' if port is not None else ''}"


def _legacy_routing_removal_confirmed(base_url: str, settings_path: Path) -> bool:
    """Ask before removing routing from an install that predates ownership records.

    Such an install did write a loopback URL, but the scope's shared runtime
    port may have moved since (another agent's init updates it), so the URL
    cannot be matched safely. Only an interactive user can confirm it, and
    only for the bare ``http://127.0.0.1:<port>`` that init writes.
    """
    if not sys.stdin or not sys.stdin.isatty():
        return False
    return bool(
        click.confirm(
            f"{settings_path} has ANTHROPIC_BASE_URL={_url_origin(base_url)}, most likely "
            "written by an "
            "earlier `headroom init claude` before init recorded what it writes. Remove it?",
            default=False,
        )
    )


# Prefix of the record for a settings file whose pre-record routing URL could
# not be confirmed (no terminal), followed by that exact URL. It grants no
# ownership; a later interactive run asks only while the file still holds
# that same URL, so a value another tool wrote since is never offered.
_LEGACY_ROUTING_PENDING = "legacy-unconfirmed:"


@dataclass(frozen=True)
class _ClaudeRoutingOwnership:
    """What a ``--no-routing`` init may remove from one Claude settings file."""

    base_url: str | None = None
    # The pre-record loopback URL that is present but was not confirmed.
    pending_url: str | None = None


def _claude_owned_routing(
    profile: str,
    previous: DeploymentManifest | None,
    settings_path: Path,
) -> _ClaudeRoutingOwnership:
    """The ANTHROPIC_BASE_URL in ``settings_path`` that init may remove, if any.

    With ownership records, only the URL recorded for this exact file: a
    record for another settings file (another ``CLAUDE_CONFIG_DIR``) or none
    at all authorises nothing. A profile from before the records existed is
    resolved explicitly: a loopback URL in a scope where Claude was set up
    before is removed only if the user confirms it. Without a terminal it is
    kept and stays pending, so a later interactive run still asks.

    Called before the runtime manifest changes, so cancelling the question
    leaves the deployment and the settings as they were.
    """
    records = _claude_routing_records(profile)
    kind, recorded = _claude_routing_evidence(records, settings_path)
    pending = (
        recorded[len(_LEGACY_ROUTING_PENDING) :]
        if recorded and recorded.startswith(_LEGACY_ROUTING_PENDING)
        else None
    )
    if kind == "canonical" and pending is None:
        return _ClaudeRoutingOwnership(base_url=recorded)
    if kind == "conflict":
        canonical = records.get(_claude_routing_key(settings_path)) if records else None
        env = _json_file(settings_path).get("env")
        current = env.get("ANTHROPIC_BASE_URL") if isinstance(env, dict) else None
        if not canonical or canonical != current:
            return _ClaudeRoutingOwnership()
        return _legacy_loopback_ownership(current, settings_path, None)
    if kind == "alias_only":
        if recorded is None or pending is not None:
            return _ClaudeRoutingOwnership()
    elif records is not None and pending is None:
        return _ClaudeRoutingOwnership()
    elif pending is None and (previous is None or "claude" not in previous.targets):
        return _ClaudeRoutingOwnership()
    env = _json_file(settings_path).get("env")
    current = env.get("ANTHROPIC_BASE_URL") if isinstance(env, dict) else None
    expected = recorded if kind == "alias_only" else None
    return _legacy_loopback_ownership(current, settings_path, pending, expected=expected)


def _legacy_loopback_ownership(
    current: Any, settings_path: Path, pending: str | None, *, expected: str | None = None
) -> _ClaudeRoutingOwnership:
    port = loopback_port(str(current)) if current else None
    if port is None or str(current) != _claude_proxy_url(port):
        # Init only ever wrote the bare ``http://127.0.0.1:<port>``. A path,
        # query or userinfo means another tool wrote it (e.g. the
        # `wrap vscode-claude` project route): keep it, never offer it.
        return _ClaudeRoutingOwnership()
    current = str(current)
    if pending is not None and current != pending:
        # Replaced since it was deferred: not the URL the old init wrote.
        return _ClaudeRoutingOwnership()
    if expected is not None and current != expected:
        return _ClaudeRoutingOwnership()
    if _legacy_routing_removal_confirmed(current, settings_path):
        return _ClaudeRoutingOwnership(base_url=current)
    return _ClaudeRoutingOwnership(pending_url=current)


def _ensure_claude_hooks(
    path: Path,
    profile: str,
    port: int,
    *,
    routing: bool = True,
    owned_base_url: str | None = None,
    project_root: Any = _UNSET,
) -> str | None:
    """Write Headroom's Claude Code hooks, and its provider routing unless ``routing`` is off.

    Without routing (#4950) Claude Code keeps talking to api.anthropic.com, so
    Remote Control stays available; the hooks still keep the proxy running for
    the MCP tools. ``ANTHROPIC_BASE_URL`` is removed only when it still equals
    ``owned_base_url``, the value an earlier ``init`` wrote. Returns the
    ``ANTHROPIC_BASE_URL`` left in place, if any, when routing is off.
    """
    logger.debug(
        "ensure claude hooks: %s (profile=%s, port=%s, routing=%s)", path, profile, port, routing
    )
    _check_project_write(path, project_root=project_root)
    payload = _json_file(path)
    env_map = dict(payload.get("env") or {}) if isinstance(payload.get("env"), dict) else {}
    owned_env = _read_claude_init_owned_env(path)
    if routing:
        env_map["ANTHROPIC_BASE_URL"] = _claude_proxy_url(port)
        # GH #746: with a custom ANTHROPIC_BASE_URL and ENABLE_TOOL_SEARCH unset,
        # Claude Code stops deferring MCP/system tool schemas and materializes them
        # all into its context window — overflowing it (breaks sub-agent spawns,
        # forces constant compaction). Keep deferral on; respect a user-set value.
        # Shares the TOOL_SEARCH_* constants with `wrap` and `install`.
        tool_search_default = (
            TOOL_SEARCH_FOUNDRY_DEFAULT
            if os.environ.get("CLAUDE_CODE_USE_FOUNDRY")
            else TOOL_SEARCH_DEFAULT
        )
        if TOOL_SEARCH_ENV not in env_map:
            env_map[TOOL_SEARCH_ENV] = tool_search_default
            owned_env[TOOL_SEARCH_ENV] = tool_search_default
    elif owned_base_url and env_map.get("ANTHROPIC_BASE_URL") == owned_base_url:
        del env_map["ANTHROPIC_BASE_URL"]
    if env_map.get(TOOL_SEARCH_ENV) != owned_env.get(TOOL_SEARCH_ENV):
        # The user replaced or removed the value init inserted: theirs now.
        owned_env.pop(TOOL_SEARCH_ENV, None)
    if env_map or "env" in payload:
        payload["env"] = env_map
    retained_base_url = None if routing else env_map.get("ANTHROPIC_BASE_URL")

    hooks = dict(payload.get("hooks") or {}) if isinstance(payload.get("hooks"), dict) else {}
    command = _hook_command("--profile", profile)
    for event, matcher in (
        ("SessionStart", "startup|resume"),
        ("PreToolUse", _powershell_matcher()),
    ):
        entries = list(hooks.get(event) or []) if isinstance(hooks.get(event), list) else []
        retained: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                retained.append(entry)
                continue
            hook_items = entry.get("hooks")
            if not isinstance(hook_items, list):
                retained.append(entry)
                continue
            has_headroom = any(
                isinstance(item, dict)
                and item.get("command")
                and _CLAUDE_HOOK_MARKER in str(item.get("command"))
                for item in hook_items
            )
            if not has_headroom:
                retained.append(entry)
        retained.append(
            {
                "matcher": matcher,
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{command} --marker {_CLAUDE_HOOK_MARKER}",
                        "timeout": _HOOK_ENSURE_TIMEOUT_SECONDS,
                    }
                ],
            }
        )
        hooks[event] = retained
    payload["hooks"] = hooks
    _write_json(path, payload, project_root=project_root)
    _write_claude_init_owned_env(path, owned_env, project_root=project_root)
    return retained_base_url


def _ensure_copilot_hooks(path: Path, profile: str, *, project_root: Any = _UNSET) -> None:
    logger.debug("ensure copilot hooks: %s (profile=%s)", path, profile)
    payload = _json_file(path)
    hooks = dict(payload.get("hooks") or {}) if isinstance(payload.get("hooks"), dict) else {}
    command = f"{_hook_command('--profile', profile)} --marker {_COPILOT_HOOK_MARKER}"
    for event in ("SessionStart", "PreToolUse"):
        entries = list(hooks.get(event) or []) if isinstance(hooks.get(event), list) else []
        retained = [
            entry
            for entry in entries
            if not (
                isinstance(entry, dict) and _COPILOT_HOOK_MARKER in str(entry.get("command", ""))
            )
        ]
        retained.append(
            {
                "type": "command",
                "command": command,
                "cwd": ".",
                "timeout": _HOOK_ENSURE_TIMEOUT_SECONDS,
            }
        )
        hooks[event] = retained
    payload["hooks"] = hooks
    _write_json(path, payload, project_root=project_root)


def _replace_marker_block(
    content: str, marker_start: str, marker_end: str, block: str, *, at_root: bool = False
) -> str:
    content = _remove_marker_block(content, marker_start, marker_end)
    block = block.strip()
    if at_root:
        # The block carries top-level keys, so it must sit above the first table
        # header; appended after a table (e.g. [features]) TOML scopes those keys
        # into that table and Codex rejects the config (#260).
        lines = split_toml_lines(content)
        for index, line in top_level_lines(content):
            if _TOML_TABLE_HEADER_RE.search(line):
                head = "\n".join(lines[:index]).rstrip()
                tail = "\n".join(lines[index:]).lstrip("\n")
                prefix = f"{head}\n\n" if head else ""
                return (f"{prefix}{block}\n\n{tail}").rstrip() + "\n"
    return (content.rstrip() + "\n\n" + block + "\n").lstrip()


def _remove_marker_block(content: str, marker_start: str, marker_end: str) -> str:
    if marker_start not in content or marker_end not in content:
        return content
    start = content.index(marker_start)
    end = content.index(marker_end) + len(marker_end)
    return content[:start].rstrip() + "\n\n" + content[end:].lstrip()


_CODEX_ROOT_ROUTING_ORPHAN_RE = re.compile(
    r'[ \t]*(?:model_provider[ \t]*=[ \t]*"headroom"'
    r'|openai_base_url[ \t]*=[ \t]*"http://127\.0\.0\.1:\d+/v1")[ \t]*\r?\n?$'
)


def _strip_codex_root_routing_orphans(content: str) -> str:
    """Drop Headroom loopback routing keys left at the document root.

    Only the root (everything before the first table header) is Headroom's to
    clean: the same keys inside ``[profiles.*]`` tables are user-owned
    per-profile overrides, even when they point at Headroom.
    """
    roots = root_assignment_lines(content)
    return "".join(
        line
        for index, line in enumerate(split_toml_lines(content, keepends=True))
        if index not in roots or not _CODEX_ROOT_ROUTING_ORPHAN_RE.match(line)
    )


_CODEX_PROVIDER_SNAPSHOT_PREFIX = "# Headroom init previous provider: "


def _codex_init_provider_snapshot(content: str) -> str | None:
    match = re.search(r"(?m)^" + re.escape(_CODEX_PROVIDER_SNAPSHOT_PREFIX) + r"([^\n]*)", content)
    if match is None:
        return None
    snapshot = json.loads(match.group(1))
    if not isinstance(snapshot, str):
        raise ValueError("Invalid Headroom init provider snapshot")
    loads_codex_config(snapshot)
    return snapshot


def _drop_empty_codex_features_table(content: str) -> str:
    """Drop a ``[features]`` header with nothing under it.

    init adds a bare header when the user had none, so it must go once init's
    block was its only content. A header followed by comments is kept, and so is
    the same text inside a multi-line string.
    """
    lines = split_toml_lines(content, keepends=True)
    top_level = [(index, line) for index, line in top_level_lines(content) if line.strip()]
    # Only blank lines can sit between a header and the next top-level line.
    following = [*top_level[1:], (len(lines), "[")]
    for (start, line), (end, next_line) in reversed(list(zip(top_level, following))):
        if line.rstrip() == "[features]" and next_line.startswith("["):
            del lines[start:end]
    return "".join(lines)


_CODEX_INIT_FEATURE_FLAG_RE = re.compile(
    r"^[ \t]*(?:features\.)?(?:codex_)?hooks[ \t]*=[ \t]*true[ \t]*(?:#.*)?$"
)


def _strip_codex_init_feature_block(content: str) -> str:
    """Remove init's ``[features].hooks`` block, and the header if it was all init added.

    Touches nothing else, so a config that only carries this block keeps the
    user's own routing keys. Codex's TOML writer keeps a trailing comment at the
    end of the file, so settings it adds later can sit between the markers: only
    the marker lines and init's own flag are removed.
    """
    lines = split_toml_lines(content, keepends=True)
    top_level = dict(top_level_lines(content))
    start = next(
        (i for i, line in top_level.items() if line.strip() == _CODEX_FEATURE_MARKER_START), None
    )
    if start is None:
        return content
    end = next(
        (
            i
            for i, line in top_level.items()
            if i > start and line.strip() == _CODEX_FEATURE_MARKER_END
        ),
        None,
    )
    if end is None:
        # Removing the table after the block takes the end marker, its leading
        # comment, along. Only the flag right after our marker is init's then.
        end = start
        if start + 1 < len(lines) and _CODEX_INIT_FEATURE_FLAG_RE.match(lines[start + 1].rstrip()):
            end = start + 1
    kept: list[str] = []
    in_later_table = False
    for index in range(start + 1, end):
        line = lines[index]
        if index in top_level and not in_later_table:
            in_later_table = line.lstrip(" \t").startswith("[")
            if _CODEX_INIT_FEATURE_FLAG_RE.match(line.rstrip()):
                continue
        kept.append(line)
    parts = (
        "".join(lines[:start]).rstrip(),
        "".join(kept).strip(),
        "".join(lines[end + 1 :]).strip(),
    )
    return _drop_empty_codex_features_table("\n\n".join(part for part in parts if part) + "\n")


_CODEX_ORPHAN_PROVIDER_TABLE_RE = re.compile(
    r"\[model_providers\.headroom\][^\[]*?"
    r'base_url[ \t]*=[ \t]*"http://127\.0\.0\.1:\d+/v1"[^\[]*'
)


def _strip_codex_init_block(
    content: str, *, restore_provider: bool = True, keep_feature_flag: bool = False
) -> str:
    """Remove all Headroom init-managed blocks and orphan keys from a Codex config.toml string.

    ``keep_feature_flag`` leaves init's ``[features].hooks`` block in place, for
    when hooks other than Headroom's still rely on it.
    """
    provider_snapshot = _codex_init_provider_snapshot(content)

    if not keep_feature_flag and _CODEX_FEATURE_MARKER_START in content:
        content = _strip_codex_init_feature_block(content)

    # init's note about the previous provider goes even when a table Codex added
    # in front of it stays, or a later unwrap would restore an outdated provider.
    notes = {
        index
        for index, line in top_level_lines(content)
        if line.startswith(_CODEX_PROVIDER_SNAPSHOT_PREFIX)
    }
    content = "".join(
        line
        for index, line in enumerate(split_toml_lines(content, keepends=True))
        if index not in notes
    )
    # Settings Codex added inside the block after init are the user's and stay.
    content = remove_marked_block(
        content,
        _CODEX_PROVIDER_MARKER_START,
        _CODEX_PROVIDER_MARKER_END,
        table=("model_providers", "headroom"),
        root_keys=("model_provider", "openai_base_url"),
    )

    # Strip any orphan top-level keys that a crashed or partial write may have
    # left outside the marker block.
    content = _strip_codex_root_routing_orphans(content)

    # Strip any orphaned [model_providers.headroom] table that is recognisably ours.
    lines = split_toml_lines(content, keepends=True)
    headers = [index for index, line in top_level_lines(content) if line.startswith("[")]
    for start, end in reversed(list(zip(headers, [*headers[1:], len(lines)]))):
        if _CODEX_ORPHAN_PROVIDER_TABLE_RE.fullmatch("".join(lines[start:end])):
            del lines[start:end]
    content = "".join(lines)
    if restore_provider and provider_snapshot is not None:
        content = content.rstrip() + "\n\n" + provider_snapshot

    return content.lstrip("\n").rstrip() + "\n" if content.strip() else ""


def _ensure_codex_provider(path: Path, port: int, *, project_root: Any = _UNSET) -> None:
    import re

    logger.debug("ensure codex provider block: %s (port=%s)", path, port)
    _check_project_write(path, project_root=project_root)
    warn_codex_provider_port_change(path, port)
    auth_path = codex_home_dir() / "auth.json"
    # Emit requires_openai_auth only for ChatGPT-OAuth users (restores the
    # account menu); omitting it for API-key users avoids forcing an OAuth
    # login (#406).
    requires_openai_auth = (
        "requires_openai_auth = true\n" if codex_uses_chatgpt_auth(auth_path) else ""
    )
    try:
        auth_config = build_codex_auth_config(auth_path, config_path=path)
    except CodexAuthConfigError as exc:
        raise click.ClickException(str(exc)) from exc
    block = (
        f"{_CODEX_PROVIDER_MARKER_START}\n"
        'model_provider = "headroom"\n'
        f'openai_base_url = "http://127.0.0.1:{port}/v1"\n\n'
        "[model_providers.headroom]\n"
        # Codex derives remote-compaction support from the provider display
        # name. Keep the proxy's provider id as ``headroom`` for routing, but
        # use the built-in OpenAI name so the capability is preserved.
        'name = "OpenAI"\n'
        f'base_url = "http://127.0.0.1:{port}/v1"\n'
        f"supports_websockets = {str(codex_supports_websockets(os.environ)).lower()}\n"
        f"{auth_config}"
        f"{requires_openai_auth}"
        f"{_CODEX_PROVIDER_MARKER_END}"
    )
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    # Adopt an existing unmarked provider table instead of declaring it twice.
    # Keep user options that are not owned by the generated provider block.
    provider_snapshot = _codex_init_provider_snapshot(content)
    provider_table = re.search(
        r"(?m)^[ \t]*\[model_providers\.headroom\][ \t]*(?:#[^\n]*)?\r?\n", content
    )
    if provider_table:
        next_table = re.search(r"(?m)^[ \t]*\[", content[provider_table.end() :])
        table_end = provider_table.end() + next_table.start() if next_table else len(content)
        if provider_snapshot is None and _CODEX_PROVIDER_MARKER_START not in content:
            provider_snapshot = content[provider_table.start() : table_end]
        existing_options = content[provider_table.end() : table_end]
        existing_options = re.sub(
            r"(?m)^" + re.escape(_CODEX_PROVIDER_SNAPSHOT_PREFIX) + r"[^\n]*(?:\n|$)",
            "",
            existing_options,
        )
        existing_options = existing_options.replace(_CODEX_PROVIDER_MARKER_END, "")
        generated_keys = set(re.findall(r"(?m)^([A-Za-z_][A-Za-z_0-9]*)[ \t]*=", block))
        generated_keys.update(
            {"auth", "env_key", "requires_openai_auth", "experimental_bearer_token"}
        )
        for key in generated_keys:
            existing_options = re.sub(
                rf"(?m)^[ \t]*{re.escape(key)}[ \t]*=[^\n]*(?:\n|$)",
                "",
                existing_options,
            )
        block = block.replace(
            _CODEX_PROVIDER_MARKER_END,
            existing_options + _CODEX_PROVIDER_MARKER_END,
        )
        if _CODEX_PROVIDER_MARKER_START not in content:
            content = content[: provider_table.start()] + content[table_end:]
    content = _replace_marker_block(
        content, _CODEX_PROVIDER_MARKER_START, _CODEX_PROVIDER_MARKER_END, "", at_root=True
    )
    if provider_snapshot is not None:
        block = block.replace(
            _CODEX_PROVIDER_MARKER_END,
            _CODEX_PROVIDER_SNAPSHOT_PREFIX
            + json.dumps(provider_snapshot)
            + "\n"
            + _CODEX_PROVIDER_MARKER_END,
        )
    # init owns the ROOT-level model_provider/openai_base_url: drop any prior
    # root assignment so we replace it instead of emitting a duplicate top-level
    # key (#260). Scope the strip to the document root (everything before the
    # first table header) -- these keys also appear legitimately inside
    # [profiles.*] tables as per-profile overrides, and stripping them there
    # silently reroutes the user's profiles to the injected "headroom" default.
    # Lines nested in a multi-line inline table (e.g. ``profiles = {``) are
    # profile overrides too, so only true root assignments are dropped.
    _root_lines = root_assignment_lines(content)
    content = "".join(
        line
        for index, line in enumerate(split_toml_lines(content, keepends=True))
        if index not in _root_lines or not _ROOT_PROVIDER_KEY_RE.match(line)
    )
    # The provider block carries top-level keys (model_provider, openai_base_url),
    # so it must land at the document root rather than after a trailing table (#260).
    content = _replace_marker_block(
        content, _CODEX_PROVIDER_MARKER_START, _CODEX_PROVIDER_MARKER_END, block, at_root=True
    )
    loads_codex_config(content)
    _write_text(path, content, project_root=project_root)
    # Codex filters its history menu by the active model_provider, so existing
    # native threads vanish once we switch to "headroom". Retag them to match the
    # active provider so the history stays whole (#961), mirroring the install
    # (providers.codex.install) and wrap (cli.wrap) paths. The revert direction is
    # handled by `headroom unwrap codex`.
    retag_to_headroom(path.parent)


def _codex_feature_block() -> str:
    return f"{_CODEX_FEATURE_MARKER_START}\nhooks = true\n{_CODEX_FEATURE_MARKER_END}"


def _codex_dotted_feature_block() -> str:
    return f"{_CODEX_FEATURE_MARKER_START}\nfeatures.hooks = true\n{_CODEX_FEATURE_MARKER_END}"


def _codex_features_table_index(lines: list[str]) -> int | None:
    return next(
        (
            index
            for index, line in top_level_lines("\n".join(lines))
            if _CODEX_FEATURES_TABLE_RE.search(line)
        ),
        None,
    )


def _codex_features(content: str) -> dict[str, Any] | None:
    if not content.strip():
        return None
    try:
        parsed = loads_codex_config(content)
    except tomllib.TOMLDecodeError:
        return None
    features = parsed.get("features")
    return features if isinstance(features, dict) else None


def _codex_features_has_hooks(content: str) -> bool:
    features = _codex_features(content)
    if features is None:
        # Keep init resilient for already-invalid user configs; this fallback
        # only needs to avoid adding a second obvious hooks line.
        lines = split_toml_lines(content)
        features_index = _codex_features_table_index(lines)
        if features_index is None:
            return False
        for line in lines[features_index + 1 :]:
            if _TOML_TABLE_HEADER_RE.search(line):
                break
            if re.search(r"^[ \t]*hooks[ \t]*=", line):
                return True
        return False

    return "hooks" in features


def _strip_codex_legacy_feature_flag(content: str) -> str:
    lines = split_toml_lines(content, keepends=True)
    retained: list[str] = []
    in_features = False
    in_root = True

    for line in lines:
        if _TOML_TABLE_HEADER_RE.search(line):
            in_root = False
            in_features = bool(_CODEX_FEATURES_TABLE_RE.search(line))
            retained.append(line)
            continue
        if (in_root and _CODEX_FEATURES_DOTTED_LEGACY_RE.search(line)) or (
            in_features and _CODEX_FEATURES_LEGACY_KEY_RE.search(line)
        ):
            continue
        retained.append(line)

    return "".join(retained)


def _ensure_codex_feature_flag(path: Path, *, project_root: Any = _UNSET) -> None:
    """Ensure Codex's ``[features].hooks`` flag is enabled in config.toml.

    ``hooks`` is the canonical key. ``codex_hooks`` was the original key name and
    still resolves as a deprecated alias, but Codex >= 0.129 emits a deprecation
    warning for it (renamed in openai/codex#20522). Any legacy
    ``[features].codex_hooks`` line is removed, whether inside or outside our
    marker block, so a migrated config drops the deprecated key and never
    collides with a duplicate ``hooks`` key. A user-managed ``hooks`` value
    outside our marker block is left untouched.
    """
    _check_project_write(path, project_root=project_root)
    content = path.read_text(encoding="utf-8") if path.exists() else ""
    # Drop the deprecated alias key from [features]. Mirrors the top-level key
    # cleanup in _ensure_codex_provider (#260) so re-running init migrates a
    # legacy config rather than producing a duplicate `hooks` key, while leaving
    # unrelated user tables untouched.
    content = _strip_codex_legacy_feature_flag(content)
    if _CODEX_FEATURE_MARKER_START in content and _CODEX_FEATURE_MARKER_END in content:
        # init owns its marker block; remove it first, then reinsert under the
        # correct TOML scope below.
        content = _remove_marker_block(
            content, _CODEX_FEATURE_MARKER_START, _CODEX_FEATURE_MARKER_END
        )

    if _codex_features_has_hooks(content):
        # A user-managed `[features].hooks` key already exists outside our
        # marker block; respect their value. Clearing the legacy key above was
        # the only work.
        pass
    else:
        lines = split_toml_lines(content)
        features_index = _codex_features_table_index(lines)
        if features_index is not None:
            # Leading blank line matches the normalisation _replace_marker_block
            # applies on later runs, so re-running init is byte-idempotent.
            lines[features_index + 1 : features_index + 1] = [
                "",
                *_codex_feature_block().splitlines(),
            ]
            content = "\n".join(lines).rstrip() + "\n"
        elif _codex_features(content) is not None:
            # The user expressed [features] via dotted keys, so adding a new
            # table would duplicate it. Keep this key at the document root.
            content = _replace_marker_block(
                content,
                _CODEX_FEATURE_MARKER_START,
                _CODEX_FEATURE_MARKER_END,
                _codex_dotted_feature_block(),
                at_root=True,
            )
        else:
            content = (
                content.rstrip() + "\n\n[features]\n\n" + _codex_feature_block() + "\n"
            ).lstrip()
    _write_text(path, content, project_root=project_root)


def _ensure_codex_hooks(path: Path, profile: str, *, project_root: Any = _UNSET) -> None:
    logger.debug("ensure codex hooks: %s (profile=%s)", path, profile)
    _check_project_write(path, project_root=project_root)
    command = f"{_hook_command('--profile', profile)} --marker {_CODEX_HOOK_MARKER}"
    # Read-merge-write rather than overwrite: the previous version wrote a fresh
    # payload wholesale, destroying any user-managed hooks (and other top-level
    # keys) in codex hooks.json. Merge per event and dedup on the Headroom
    # marker, matching _ensure_claude_hooks / _ensure_copilot_hooks.
    payload = _json_file(path)
    hooks = dict(payload.get("hooks") or {}) if isinstance(payload.get("hooks"), dict) else {}
    for event, matcher in (
        ("SessionStart", "startup|resume"),
        ("PreToolUse", "Bash"),
    ):
        entries = list(hooks.get(event) or []) if isinstance(hooks.get(event), list) else []
        retained: list[dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                retained.append(entry)
                continue
            hook_items = entry.get("hooks")
            if not isinstance(hook_items, list):
                retained.append(entry)
                continue
            has_headroom = any(
                isinstance(item, dict)
                and item.get("command")
                and _CODEX_HOOK_MARKER in str(item.get("command"))
                for item in hook_items
            )
            if not has_headroom:
                retained.append(entry)
        retained.append(
            {
                "matcher": matcher,
                "hooks": [
                    {
                        "type": "command",
                        "command": command,
                        "timeout": _HOOK_ENSURE_TIMEOUT_SECONDS,
                    }
                ],
            }
        )
        hooks[event] = retained
    payload["hooks"] = hooks
    _write_json(path, payload, project_root=project_root)


def _manifest_changed(
    existing: Any,
    *,
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    memory: bool,
) -> bool:
    return any(
        [
            getattr(existing, "port", port) != port,
            getattr(existing, "backend", backend) != backend,
            getattr(existing, "anyllm_provider", anyllm_provider) != anyllm_provider,
            getattr(existing, "region", region) != region,
            getattr(existing, "memory_enabled", memory) != memory,
        ]
    )


def _ensure_runtime_manifest(
    *,
    global_scope: bool,
    targets: list[str],
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    memory: bool,
) -> str:
    profile = _runtime_profile(global_scope)
    try:
        existing = load_manifest(profile)
    except ManifestError as e:
        # Recover from a corrupt manifest by overwriting it rather than crashing.
        click.echo(f"Warning: {e}; overwriting.")
        existing = None
    merged_targets = sorted(set(existing.targets if existing else []).union(targets))
    manifest = build_manifest(
        profile=profile,
        preset=InstallPreset.PERSISTENT_TASK.value,
        runtime_kind=RuntimeKind.PYTHON.value,
        scope=ConfigScope.USER.value,
        provider_mode="manual",
        targets=merged_targets,
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        proxy_mode="token",
        memory_enabled=memory,
        telemetry_enabled=True,
        image="ghcr.io/headroomlabs-ai/headroom:latest",
    )
    manifest.supervisor_kind = SupervisorKind.NONE.value
    manifest.artifacts = []
    manifest.mutations = existing.mutations if existing else []
    if existing is not None and _manifest_changed(
        existing,
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        memory=memory,
    ):
        try:
            stop_runtime(existing)
        except Exception:
            pass
    save_manifest(manifest)
    return profile


def _env_manifest(values: dict[str, str]) -> Any:
    return build_manifest(
        profile="init-env",
        preset=InstallPreset.PERSISTENT_TASK.value,
        runtime_kind=RuntimeKind.PYTHON.value,
        scope=ConfigScope.USER.value,
        provider_mode="manual",
        targets=["copilot"],
        port=8787,
        backend="anthropic",
        anyllm_provider=None,
        region=None,
        proxy_mode="token",
        memory_enabled=False,
        telemetry_enabled=True,
        image="ghcr.io/headroomlabs-ai/headroom:latest",
    )


def _apply_user_env(values: dict[str, str]) -> None:
    manifest = _env_manifest(values)
    manifest.base_env = {}
    manifest.tool_envs = {"copilot": values}
    scope = "windows" if os.name == "nt" else "unix"
    logger.debug("apply user env scope=%s keys=%s", scope, sorted(values.keys()))
    if os.name == "nt":
        _apply_windows_env_scope(manifest)
    else:
        _apply_unix_env_scope(manifest)


def _resolve_copilot_env(port: int, backend: str) -> dict[str, str]:
    if backend == "anthropic":
        return {
            "COPILOT_PROVIDER_TYPE": "anthropic",
            "COPILOT_PROVIDER_BASE_URL": f"http://127.0.0.1:{port}",
        }
    return {
        "COPILOT_PROVIDER_TYPE": "openai",
        "COPILOT_PROVIDER_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "COPILOT_PROVIDER_WIRE_API": "completions",
    }


def _marketplace_source() -> str:
    override = os.environ.get("HEADROOM_MARKETPLACE_SOURCE")
    if override:
        return override
    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / ".claude-plugin" / "marketplace.json").exists():
        return str(repo_root)
    return "headroomlabs-ai/headroom"


def _run_checked(command: list[str], *, action: str) -> None:
    logger.debug("subprocess [%s]: %s", action, _command_string(command))
    result = run(
        command,
        capture_output=True,
        text=True,
    )
    logger.debug(
        "subprocess [%s] exit=%s stdout=%r stderr=%r",
        action,
        result.returncode,
        result.stdout[:200],
        result.stderr[:200],
    )
    if result.returncode == 0:
        return
    detail = "\n".join(part for part in (result.stderr.strip(), result.stdout.strip()) if part)
    if "already" in detail.lower() or "exists" in detail.lower():
        logger.debug(
            "subprocess [%s] non-zero exit tolerated ('already'/'exists' detected)", action
        )
        return
    raise click.ClickException(f"{action} failed: {detail or result.returncode}")


def _install_claude_marketplace(scope: str) -> None:
    found = which_outside_cwd("claude")
    if not found:
        raise click.ClickException("'claude' not found in PATH. Install Claude Code first.")
    claude_bin = str(found)
    source = _marketplace_source()
    _run_checked(
        [claude_bin, "plugin", "marketplace", "add", source], action="claude marketplace add"
    )
    _run_checked(
        [claude_bin, "plugin", "install", "headroom@headroom-marketplace", "--scope", scope],
        action="claude plugin install",
    )


def _install_copilot_marketplace() -> None:
    found = which_outside_cwd("copilot")
    if not found:
        raise click.ClickException("'copilot' not found in PATH. Install GitHub Copilot CLI first.")
    copilot_bin = str(found)
    source = _marketplace_source()
    _run_checked(
        [copilot_bin, "plugin", "marketplace", "add", source],
        action="copilot marketplace add",
    )
    _run_checked(
        [copilot_bin, "plugin", "install", "headroom@headroom-marketplace"],
        action="copilot plugin install",
    )


@contextmanager
def _suppress_hook_output() -> Iterator[None]:
    """Keep best-effort hook recovery from emitting invalid hook output."""
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            with redirect_stdout(devnull), redirect_stderr(devnull):
                yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


def _ensure_profile_running(profile: str) -> None:
    # Best-effort hook path: a corrupt manifest must not crash the session.
    try:
        manifest = load_manifest(profile)
    except ManifestError:
        return
    if manifest is None:
        return
    failure: str | None = None
    with _suppress_hook_output():
        if wait_ready(manifest, timeout_seconds=1, require_identity=True):
            return
        try:
            with acquire_runtime_start_lock(manifest.profile) as acquired:
                if not acquired:
                    return
                if wait_ready(manifest, timeout_seconds=1, require_identity=True):
                    return
                if runtime_status(manifest) == "running":
                    if wait_ready(
                        manifest,
                        timeout_seconds=_STARTUP_READY_TIMEOUT_SECONDS,
                        require_identity=True,
                    ):
                        return
                    stop_runtime(manifest)
                if runtime_ownership(manifest) == "docker-supervisor":
                    start_persistent_docker(manifest)
                elif manifest.supervisor_kind == SupervisorKind.SERVICE.value:
                    start_supervisor(manifest)
                else:
                    start_detached_agent(manifest.profile)
                if not wait_ready(manifest, timeout_seconds=45, require_identity=True):
                    failure = "it did not become ready within 45s"
        except (click.ClickException, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            # Supervisor and runtime starts raise these; anything else is a bug
            # and should surface. Report outside the suppressed block so the
            # one line reaches stderr while stdout stays clean for the hook.
            failure = str(exc)
    if failure is not None:
        logger.warning(
            "headroom: could not start persistent proxy %r: %s. "
            "Check it with `headroom install status --profile %s`.",
            manifest.profile,
            failure,
            manifest.profile,
        )


def _probe_init_targets(global_scope: bool) -> list[tuple[str, str | None]]:
    """Return ``[(target, which_result)]`` for every in-scope supported target.

    ``which_result`` is the absolute path reported by :func:`shutil.which`, or
    ``None`` when the binary is not on PATH. Callers use the list both to
    build an auto-detected target list and to produce a diagnostic error
    message when nothing was found.
    """

    allowed = _GLOBAL_TARGETS if global_scope else _LOCAL_TARGETS
    logger.debug(
        "detect_init_targets: global_scope=%s allowed=%s",
        global_scope,
        sorted(allowed),
    )
    probes: list[tuple[str, str | None]] = []
    for target in _SUPPORTED_TARGETS:
        if target not in allowed:
            continue
        path = shutil.which(target)
        logger.debug("detect_init_targets: shutil.which(%r) -> %s", target, path or "None")
        probes.append((target, path))
    return probes


def detect_init_targets(global_scope: bool) -> list[str]:
    """Return agent names in scope for which a binary was found on PATH."""

    return [name for name, path in _probe_init_targets(global_scope) if path]


def _format_empty_detection_error(global_scope: bool) -> str:
    """Build the error message shown when no in-scope targets were detected.

    Lists every agent that was probed, what ``shutil.which`` returned, and
    confirms how to proceed explicitly — including that the ``-g`` / ``--global``
    flag the user tried is still valid.
    """

    probes = _probe_init_targets(global_scope)
    scope_flag = "-g" if global_scope else ""
    scope_label = "user" if global_scope else "local"

    lines: list[str] = [
        f"No supported {scope_label}-scope agents were found on PATH.",
        "",
        "Headroom probed the following agents via shutil.which():",
    ]
    for name, path in probes:
        status = f"found at {path}" if path else "not found"
        lines.append(f"  - {name}: {status}")

    lines.extend(
        [
            "",
            f"The {scope_flag or '--local (no flag)'} option is still supported; "
            "headroom init just needs to know which agent to target.",
            "Install the agent you want first, then re-run with an explicit target:",
            "",
        ]
    )
    for name, _path in probes:
        flag = " -g" if global_scope else ""
        lines.append(f"  headroom init{flag} {name}")

    lines.extend(
        [
            "",
            "Tip: run `headroom init --help` to see all options.",
        ]
    )
    return "\n".join(lines)


def _claude_remote_control_warning(settings_path: Path, port: int) -> str | None:
    """Remote Control notice for a Claude Code that ``init`` just routed (#4950).

    Same rules as ``wrap`` and ``doctor`` (#1779): only for an auth mode that
    has Remote Control (no API key or cloud IAM, read from the shell over the
    settings ``env`` just written) and a Claude Code at or past the gated
    version, or one whose version is unknown.
    """
    settings_env = _json_file(settings_path).get("env")
    effective_env: dict[str, object] = {
        **(settings_env if isinstance(settings_env, dict) else {}),
        **os.environ,
    }
    if not remote_control_applies_to_auth(effective_env):
        return None
    base_url = _claude_proxy_url(port)
    version = detect_claude_code_version()
    if not remote_control_gate_active(base_url, effective_env, version):
        return None
    return remote_control_gate_message(
        f"{REMOTE_CONTROL_BASE_URL_ENV} in {settings_path}", version=version
    )


def _init_claude(
    *,
    global_scope: bool,
    profile: str,
    port: int,
    routing: bool = True,
    ownership: _ClaudeRoutingOwnership | None = None,
) -> None:
    """Configure Claude Code; ``ownership`` is resolved before the manifest changes."""
    settings_path = _claude_scope_path(global_scope)
    scope = "user" if global_scope else "local"
    project_root = None if global_scope else Path.cwd()
    if routing:
        base_url = _claude_proxy_url(port)
        _ensure_claude_hooks(settings_path, profile, port, project_root=project_root)
        _record_claude_routing(profile, settings_path, base_url)
    else:
        retained = _ensure_claude_hooks(
            settings_path,
            profile,
            port,
            routing=False,
            owned_base_url=(ownership or _ClaudeRoutingOwnership()).base_url,
            project_root=project_root,
        )
        pending_url = ownership.pending_url if ownership else None
        _record_claude_routing(
            profile,
            settings_path,
            f"{_LEGACY_ROUTING_PENDING}{retained}"
            if pending_url and retained == pending_url
            else None,
        )
    _install_claude_marketplace(scope)
    if not routing:
        click.echo(f"Configured Claude Code ({scope} scope) without provider routing.")
        if retained:
            click.echo(
                f"Kept ANTHROPIC_BASE_URL in {settings_path}: Headroom has no "
                "record of writing it, so it was left in place and Claude Code still "
                "sends its requests there."
            )
            if is_custom_anthropic_base_url(retained):
                click.echo(
                    "  Remote Control stays off while it names a host other than "
                    "api.anthropic.com. Remove that entry yourself if you want Remote Control."
                )
        else:
            # Only the edited file is known here: the shell and Claude Code's
            # other settings files can still name a URL, and are left alone.
            shell_url = os.environ.get(REMOTE_CONTROL_BASE_URL_ENV)
            if is_custom_anthropic_base_url(shell_url):
                click.echo(
                    f"No {REMOTE_CONTROL_BASE_URL_ENV} in {settings_path}, but your shell "
                    f"sets {REMOTE_CONTROL_BASE_URL_ENV} to a custom endpoint, so Claude Code "
                    "started from it still sends its requests there and Remote Control "
                    "stays off. Unset it in the shell if you want Remote Control."
                )
            else:
                click.echo(
                    f"No {REMOTE_CONTROL_BASE_URL_ENV} in {settings_path}, so Headroom "
                    "does not route Claude Code's requests and Remote Control is not "
                    f"blocked by this file. If it is still off, check "
                    f"{REMOTE_CONTROL_BASE_URL_ENV} in your shell and in the other "
                    "Claude Code settings files."
                )
            click.echo(
                "Headroom does not compress Claude Code's requests. The hooks keep the "
                "proxy running for the Headroom MCP tools."
            )
        click.echo("Restart Claude Code to activate Headroom hooks.")
        return
    click.echo(f"Configured Claude Code ({scope} scope).")
    warning = _claude_remote_control_warning(settings_path, port)
    if warning:
        options = " -g" if global_scope else ""
        if port != DEFAULT_PROXY_PORT:
            options += f" --port {port}"
        click.echo(f"Warning: {warning}")
        click.echo(
            f"  To keep Remote Control, run `headroom init{options} claude --no-routing` "
            "(hooks and MCP tools only, no compression of Claude Code's requests)."
        )
    click.echo("Restart Claude Code to activate Headroom hooks and provider routing.")


def _init_copilot(*, global_scope: bool, profile: str, port: int, backend: str) -> None:
    if not global_scope:
        raise click.ClickException(
            "Copilot durable init currently requires -g (current-user scope)."
        )
    with _project_scope(None):
        _ensure_copilot_hooks(_copilot_config_path(), profile)
    _apply_user_env(_resolve_copilot_env(port, backend))
    _install_copilot_marketplace()
    click.echo("Configured GitHub Copilot CLI (user scope).")
    click.echo("Restart Copilot CLI to activate Headroom hooks and provider routing.")


def _init_codex(*, global_scope: bool, profile: str, port: int) -> None:
    config_path = _codex_scope_path(global_scope)
    hooks_path = _codex_hooks_path(global_scope)
    with _project_scope(None if global_scope else Path.cwd()):
        # Preflight both local Codex paths before rewriting provider config so a
        # refused hooks file cannot leave the provider rerouted without hooks.
        _check_project_write(config_path)
        _check_project_write(hooks_path)
        _ensure_codex_provider(config_path, port)
        _ensure_codex_feature_flag(config_path)
        _ensure_codex_hooks(hooks_path, profile)
    click.echo(f"Configured Codex ({'user' if global_scope else 'local'} scope).")
    if os.name == "nt":
        click.echo(
            "Codex hooks are currently disabled upstream on Windows; provider routing was still installed."
        )
        click.echo(
            "Nothing starts the Headroom proxy for Codex on Windows, so Codex cannot connect "
            "while it is down. Use `headroom install apply` for a supervised proxy. To remove "
            "this routing, run `headroom unwrap codex` (user scope) or delete the Headroom init "
            "provider block from the project's .codex/config.toml."
        )
    click.echo("Restart Codex to activate Headroom configuration.")


def _init_openclaw(*, global_scope: bool, port: int) -> None:
    if not global_scope:
        raise click.ClickException(
            "OpenClaw durable init currently requires -g (current-user scope)."
        )
    command = [*resolve_headroom_command(), "wrap", "openclaw", "--proxy-port", str(port)]
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def _refuse_symlinked_claude_project_state(settings_path: Path) -> None:
    """Stop before writing through a symlink that a checkout can point anywhere."""
    unsafe = _claude_init_symlinked_path(settings_path)
    if unsafe is not None:
        raise click.ClickException(
            f"{unsafe} is a symlink; refusing to write project Claude settings through it. "
            "Replace it with a regular file or directory, or run `headroom init -g claude` "
            "to configure your user settings instead."
        )


def _preflight_project_configs(targets: list[str]) -> None:
    """Stop with a clear error when a local config path is a symlink or is blocked by a file."""
    paths = {
        "claude": [_claude_scope_path(False)],
        "codex": [_codex_scope_path(False), _codex_hooks_path(False)],
    }
    for target in targets:
        for path in paths.get(target, []):
            try:
                _check_project_write(path, project_root=Path.cwd())
            except OSError as exc:
                raise click.ClickException(f"cannot write {path}: {exc}") from exc


def _run_init_targets(
    *,
    targets: list[str],
    global_scope: bool,
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    memory: bool,
    claude_routing: bool = True,
) -> None:
    logger.debug(
        "run_init_targets: targets=%s global_scope=%s port=%s backend=%s memory=%s",
        targets,
        global_scope,
        port,
        backend,
        memory,
    )
    if "claude" in targets and not global_scope:
        # Before the manifest changes, so a refusal leaves nothing half set up.
        _refuse_symlinked_claude_project_state(_claude_scope_path(global_scope))
    if not global_scope:
        _preflight_project_configs(targets)
    runtime_targets = [target for target in targets if target != "openclaw"]
    previous_manifest = _load_manifest_quietly(_runtime_profile(global_scope))
    # Resolve what hook-only Claude init may remove before anything changes:
    # it can ask, and cancelling must leave the runtime and settings as they were.
    claude_ownership = (
        _claude_owned_routing(
            _runtime_profile(global_scope),
            previous_manifest,
            _claude_scope_path(global_scope),
        )
        if "claude" in targets and not claude_routing
        else None
    )
    profile = _ensure_runtime_manifest(
        global_scope=global_scope,
        targets=runtime_targets,
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        memory=memory,
    )
    logger.debug("run_init_targets: using profile=%s", profile)
    for target in targets:
        logger.debug("run_init_targets: dispatching -> %s", target)
        if target == "claude":
            _init_claude(
                global_scope=global_scope,
                profile=profile,
                port=port,
                routing=claude_routing,
                ownership=claude_ownership,
            )
        elif target == "copilot":
            _init_copilot(global_scope=global_scope, profile=profile, port=port, backend=backend)
        elif target == "codex":
            _init_codex(global_scope=global_scope, profile=profile, port=port)
        elif target == "openclaw":
            _init_openclaw(global_scope=global_scope, port=port)

    # Register the headroom MCP server with every targeted agent that has
    # a registrar implemented. Wave 1 covers Claude Code; subsequent waves
    # add Cursor / Codex / Continue / Cline / Windsurf / Goose without
    # touching the call sites.
    _install_headroom_mcp_for_targets(targets=targets, port=port)


def _install_headroom_mcp_for_targets(*, targets: list[str], port: int) -> None:
    """Install the headroom MCP server into each detected target agent."""
    from headroom.mcp_registry import format_results, install_everywhere

    proxy_url = f"http://127.0.0.1:{port}"
    results = install_everywhere(proxy_url=proxy_url, agents=targets)
    if not results:
        return

    lines = format_results(
        results,
        verbose=True,
        overwrite_hint=f"headroom mcp install --proxy-url {proxy_url} --force",
    )
    if lines:
        click.echo("\nMCP retrieve tool:")
        for line in lines:
            click.echo(line)


def _resolve_init_port(ctx: click.Context, port: int) -> int:
    """Honor ``--port``; otherwise ``HEADROOM_PORT``; otherwise reconcile with a live proxy.

    Skipped for the internal ``init hook`` group: hooks run non-interactively
    on every session start and must stay silent and fast. Deferred for
    ``init claude``, which resolves its port after reading ``--no-routing``
    (see :func:`_claude_init_port`).
    """
    if ctx.invoked_subcommand in ("hook", "claude"):
        return port
    if ctx.get_parameter_source("port") is not ParameterSource.DEFAULT:
        return port
    configured = env_port()
    if configured is not None:
        return configured
    return reconcile_default_port(port)


@main.group(invoke_without_command=True)
@click.option("-g", "--global", "global_scope", is_flag=True, help="Install for the current user.")
@click.option(
    "--port",
    default=DEFAULT_PROXY_PORT,
    type=click.IntRange(1, 65535),
    show_default=True,
    help=(
        "Headroom proxy port. When omitted, HEADROOM_PORT is used if set; otherwise a "
        "live Headroom proxy on another port is detected and offered."
    ),
)
@click.option("--backend", default="anthropic", show_default=True, help="Proxy backend.")
@click.option("--anyllm-provider", default=None, help="Provider for any-llm backends.")
@click.option("--region", default=None, help="Cloud region for Bedrock / Vertex style backends.")
@click.option("--memory", is_flag=True, help="Enable persistent memory in the proxy runtime.")
@click.option(
    "-v",
    "--verbose",
    is_flag=True,
    help="Emit debug-level diagnostics to stderr (flag values, shutil.which results, "
    "file paths touched, subprocess invocations and exit codes).",
)
@click.pass_context
def init(
    ctx: click.Context,
    global_scope: bool,
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    memory: bool,
    verbose: bool,
) -> None:
    """Install durable Headroom integrations for supported agents."""
    if verbose:
        _enable_verbose_logging()
    port = _resolve_init_port(ctx, port)
    logger.debug(
        "init: global_scope=%s port=%s backend=%s anyllm_provider=%s region=%s memory=%s "
        "invoked_subcommand=%s",
        global_scope,
        port,
        backend,
        anyllm_provider,
        region,
        memory,
        ctx.invoked_subcommand,
    )
    if ctx.invoked_subcommand is not None:
        ctx.obj = {
            "global_scope": global_scope,
            "port": port,
            "port_flag_given": ctx.get_parameter_source("port") is not ParameterSource.DEFAULT,
            "runtime_flags_given": frozenset(
                name
                for name in _RUNTIME_OPTIONS
                if ctx.get_parameter_source(name) is not ParameterSource.DEFAULT
            ),
            "backend": backend,
            "anyllm_provider": anyllm_provider,
            "region": region,
            "memory": memory,
            "verbose": verbose,
        }
        return

    _warn_ignored_anyllm_provider(backend, anyllm_provider)
    targets = detect_init_targets(global_scope)
    if not targets:
        logger.debug("init: detect_init_targets returned empty; exiting with guided error")
        raise click.ClickException(_format_empty_detection_error(global_scope))
    logger.debug("init: detected targets=%s", targets)
    _run_init_targets(
        targets=targets,
        global_scope=global_scope,
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        memory=memory,
    )


def _ctx_value(ctx: click.Context, key: str) -> Any:
    return (ctx.obj or {}).get(key)


# Runtime options of the `init` group that `--no-routing` can take from the
# saved profile when they are not given (see `_init_runtime_options`).
_RUNTIME_OPTIONS = ("backend", "anyllm_provider", "region", "memory")


def _is_anyllm_backend(backend: str) -> bool:
    """Whether ``backend`` selects the any-llm adapter, as the proxy decides it.

    ``anyllm`` and every ``anyllm-*`` name select the same adapter
    (``create_proxy_backend``); the suffix does not pick the upstream, which
    comes only from ``--anyllm-provider``.
    """
    return backend == "anyllm" or backend.startswith("anyllm-")


def _region_cloud(backend: str) -> str | None:
    """The cloud ``--region`` names for ``backend``: ``"aws"``, ``"gcp"`` or None.

    The proxy uses the region only as Bedrock's AWS region or Vertex's Google
    Cloud location (``LiteLLMBackend``); every other backend ignores it.
    Backend names are normalized as the proxy does, so ``litellm-vertex`` and
    ``vertex`` are the same cloud.
    """
    if backend == "anthropic" or _is_anyllm_backend(backend):
        return None
    provider = _litellm_provider(backend)
    if provider == "bedrock":
        return "aws"
    if provider in ("vertex_ai", "vertex_ai_beta"):
        return "gcp"
    return None


def _warn_ignored_anyllm_provider(backend: str, anyllm_provider: str | None) -> None:
    if anyllm_provider and not _is_anyllm_backend(backend):
        click.echo(
            f"Warning: --anyllm-provider is ignored unless --backend anyllm "
            f"(got --backend {backend})."
        )


def _init_runtime_options(
    ctx: click.Context, *, keep_saved: bool, global_scope: bool
) -> dict[str, Any]:
    """``backend``, ``anyllm_provider``, ``region`` and ``memory`` for this init.

    With ``keep_saved`` (``--no-routing``), an option not given on the command
    line keeps the value the scope's runtime was set up with, instead of the
    option's default: undoing routing must not switch the shared proxy's
    backend or turn memory off for the other agents using it. An option that
    is given still wins.

    The saved region and any-llm provider belong to the saved backend. The
    region is kept only while the backend stays on the same cloud, and the
    provider while the backend name is unchanged or both backends select the
    any-llm adapter (``anyllm`` or any ``anyllm-*`` name); switching to another
    backend clears it. An unchanged backend keeps every saved value, so a run
    without options changes nothing and never stops the shared proxy. On a switch to Bedrock or Vertex from any other
    backend, a saved region may name the wrong cloud and the proxy's default
    is an AWS region, so ``--region`` is required. On a switch to a backend
    without a region, the saved one is dropped, so it cannot carry over into
    a later switch. Raises before anything is changed.
    """
    options: dict[str, Any] = {
        "backend": str(_ctx_value(ctx, "backend") or "anthropic"),
        "anyllm_provider": _ctx_value(ctx, "anyllm_provider"),
        "region": _ctx_value(ctx, "region"),
        "memory": bool(_ctx_value(ctx, "memory")),
    }
    previous = _load_manifest_quietly(_runtime_profile(global_scope)) if keep_saved else None
    if previous is None:
        return options
    given = _ctx_value(ctx, "runtime_flags_given") or frozenset()
    saved_backend = str(previous.backend)
    if "backend" not in given:
        options["backend"] = saved_backend
    if "memory" not in given:
        options["memory"] = bool(previous.memory_enabled)
    backend = options["backend"]
    if "anyllm_provider" not in given:
        options["anyllm_provider"] = (
            previous.anyllm_provider
            if backend == saved_backend
            or (_is_anyllm_backend(backend) and _is_anyllm_backend(saved_backend))
            else None
        )
    if "region" not in given:
        cloud = _region_cloud(backend)
        if backend == saved_backend or (cloud and cloud == _region_cloud(saved_backend)):
            options["region"] = previous.region
        elif cloud is None:
            options["region"] = None
        else:
            raise click.ClickException(
                f"--backend {backend} needs --region: this scope's proxy was set up "
                f"for --backend {saved_backend}, whose region does not apply. "
                f"Re-run with --backend {backend} --region <region>."
            )
    return options


def _claude_init_port(port: int, *, flag_given: bool, no_routing: bool, global_scope: bool) -> int:
    """Port for ``init claude``: ``--port``, then ``HEADROOM_PORT``, then the rest.

    Undoing routing must not move the proxy, so ``--no-routing`` on a scope
    that is already set up keeps its saved port and skips live-proxy discovery
    and its prompt, rather than asking and then overriding the answer.
    Otherwise this is :func:`_resolve_init_port`'s order.
    """
    if flag_given:
        return port
    configured = env_port()
    if configured is not None:
        return configured
    if no_routing:
        previous = _load_manifest_quietly(_runtime_profile(global_scope))
        if previous is not None:
            return int(previous.port)
    return reconcile_default_port(port)


@init.command("claude")
@click.option(
    "--no-routing",
    is_flag=True,
    help=(
        "Install the hooks and MCP tools without pointing Claude Code at the proxy "
        "(no ANTHROPIC_BASE_URL). Keeps Remote Control available; Claude Code's "
        "requests are not compressed."
    ),
)
@click.pass_context
def init_claude(ctx: click.Context, no_routing: bool) -> None:
    """Install Claude Code durable hooks and provider routing."""
    global_scope = bool(_ctx_value(ctx, "global_scope"))
    port = _claude_init_port(
        int(_ctx_value(ctx, "port") or DEFAULT_PROXY_PORT),
        flag_given=bool(_ctx_value(ctx, "port_flag_given")),
        no_routing=no_routing,
        global_scope=global_scope,
    )
    runtime_options = _init_runtime_options(ctx, keep_saved=no_routing, global_scope=global_scope)
    _warn_ignored_anyllm_provider(runtime_options["backend"], runtime_options["anyllm_provider"])
    _run_init_targets(
        claude_routing=not no_routing,
        targets=["claude"],
        global_scope=global_scope,
        port=port,
        **runtime_options,
    )


@init.command("copilot")
@click.pass_context
def init_copilot(ctx: click.Context) -> None:
    """Install GitHub Copilot CLI durable hooks and provider routing."""
    _warn_ignored_anyllm_provider(
        str(_ctx_value(ctx, "backend") or "anthropic"), _ctx_value(ctx, "anyllm_provider")
    )
    _run_init_targets(
        targets=["copilot"],
        global_scope=bool(_ctx_value(ctx, "global_scope")),
        port=int(_ctx_value(ctx, "port") or 8787),
        backend=str(_ctx_value(ctx, "backend") or "anthropic"),
        anyllm_provider=_ctx_value(ctx, "anyllm_provider"),
        region=_ctx_value(ctx, "region"),
        memory=bool(_ctx_value(ctx, "memory")),
    )


@init.command("codex")
@click.pass_context
def init_codex(ctx: click.Context) -> None:
    """Install Codex durable hooks and provider routing."""
    _warn_ignored_anyllm_provider(
        str(_ctx_value(ctx, "backend") or "anthropic"), _ctx_value(ctx, "anyllm_provider")
    )
    _run_init_targets(
        targets=["codex"],
        global_scope=bool(_ctx_value(ctx, "global_scope")),
        port=int(_ctx_value(ctx, "port") or 8787),
        backend=str(_ctx_value(ctx, "backend") or "anthropic"),
        anyllm_provider=_ctx_value(ctx, "anyllm_provider"),
        region=_ctx_value(ctx, "region"),
        memory=bool(_ctx_value(ctx, "memory")),
    )


@init.command("openclaw")
@click.pass_context
def init_openclaw(ctx: click.Context) -> None:
    """Install the durable OpenClaw Headroom plugin."""
    _warn_ignored_anyllm_provider(
        str(_ctx_value(ctx, "backend") or "anthropic"), _ctx_value(ctx, "anyllm_provider")
    )
    _run_init_targets(
        targets=["openclaw"],
        global_scope=bool(_ctx_value(ctx, "global_scope")),
        port=int(_ctx_value(ctx, "port") or 8787),
        backend=str(_ctx_value(ctx, "backend") or "anthropic"),
        anyllm_provider=_ctx_value(ctx, "anyllm_provider"),
        region=_ctx_value(ctx, "region"),
        memory=bool(_ctx_value(ctx, "memory")),
    )


@init.group("hook", hidden=True)
def init_hook() -> None:
    """Internal hook helpers."""


@init_hook.command("ensure")
@click.option("--profile", default=None, help="Explicit deployment profile to ensure.")
@click.option("--marker", default=None, hidden=True)
def init_hook_ensure(profile: str | None, marker: str | None) -> None:
    """Best-effort ensure used by installed agent hooks."""

    def _has_manifest(name: str) -> bool:
        # Best-effort: a corrupt manifest must not crash the session-start hook.
        try:
            return load_manifest(name) is not None
        except ManifestError:
            return False

    profiles: list[str] = []
    if profile:
        profiles.append(profile)
    else:
        local_profile = _local_profile()
        if _has_manifest(local_profile):
            profiles.append(local_profile)
        elif _has_manifest(_GLOBAL_PROFILE):
            profiles.append(_GLOBAL_PROFILE)
    for name in profiles:
        _ensure_profile_running(name)
    _emit_alignment_warning(marker, profiles)


_HOOK_AGENT_BY_MARKER = {_CLAUDE_HOOK_MARKER: "claude", _CODEX_HOOK_MARKER: "codex"}
_HOOK_STDIN_WAIT_SECONDS = 0.5


def _read_hook_event_name() -> str | None:
    """``hook_event_name`` from the hook's stdin JSON, read with a hard time bound.

    Claude Code and Codex pipe a JSON object into command hooks. A reader
    thread keeps a host that never closes stdin from stalling the hook.
    """
    import threading

    try:
        stream = sys.stdin
        if stream is None or stream.isatty():
            return None
    except (AttributeError, ValueError, OSError):
        return None
    box: dict[str, str] = {}

    def _read() -> None:
        try:
            box["raw"] = stream.read(1 << 20)
        except Exception:  # noqa: BLE001 - best effort
            pass

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    reader.join(_HOOK_STDIN_WAIT_SECONDS)
    raw = box.get("raw")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except ValueError:
        return None
    event = payload.get("hook_event_name") if isinstance(payload, dict) else None
    return event if isinstance(event, str) else None


def _claude_configured_base_url(cwd: Path) -> str | None:
    """Effective ``ANTHROPIC_BASE_URL`` from Claude settings (local > project > user)."""
    for path in (
        cwd / ".claude" / "settings.local.json",
        cwd / ".claude" / "settings.json",
        claude_settings_path(),
    ):
        try:
            payload = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        except (OSError, ValueError):
            continue
        env_block = payload.get("env") if isinstance(payload, dict) else None
        if isinstance(env_block, dict) and env_block.get("ANTHROPIC_BASE_URL"):
            return str(env_block["ANTHROPIC_BASE_URL"])
    return os.environ.get("ANTHROPIC_BASE_URL") or None


def _codex_configured_base_url(cwd: Path) -> str | None:
    """Active Codex provider ``base_url`` (project ``.codex`` first, then ``$CODEX_HOME``)."""
    from .doctor import codex_active_base_url

    for path in (codex_project_config_path(cwd), codex_config_path()):
        try:
            text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
        except OSError:
            continue
        if not text:
            continue
        _provider, base_url = codex_active_base_url(text)
        if base_url:
            return base_url
    return None


def alignment_warning(
    agent: str,
    profile: str,
    *,
    cwd: Path | None = None,
    probe: Any = None,
) -> str | None:
    """Message when ``agent``'s configured proxy port differs from ``profile``'s.

    Returns None when aligned, unconfigured, or anything cannot be read.
    """
    from .port_discovery import loopback_port, probe_headroom_proxy

    try:
        manifest = load_manifest(profile)
    except ManifestError:
        return None
    if manifest is None:
        return None
    root = cwd or Path.cwd()
    if agent == "claude":
        base_url = _claude_configured_base_url(root)
    elif agent == "codex":
        base_url = _codex_configured_base_url(root)
    else:
        return None
    configured = loopback_port(base_url or "")
    expected = int(manifest.port)
    if configured is None or configured == expected:
        return None
    check = probe or probe_headroom_proxy
    configured_live = bool(check(configured))
    scope_flag = " -g" if profile == _GLOBAL_PROFILE else ""
    label = "Claude Code" if agent == "claude" else "Codex"
    if configured_live:
        state = f"a Headroom proxy is running on {configured}, not the managed one"
        fix_port = configured
    else:
        state = f"nothing Headroom answers on {configured}, so requests may fail"
        fix_port = expected
    return (
        f"Headroom: {label} is configured for http://127.0.0.1:{configured} but the Headroom "
        f"proxy managed by `headroom init` ({profile}) uses port {expected}; {state}. "
        f"Fix: headroom init{scope_flag} --port {fix_port} {agent}"
    )


def _emit_alignment_warning(marker: str | None, profiles: list[str]) -> None:
    """Surface a base_url/proxy port mismatch through the SessionStart hook channel.

    Emitted only for Claude/Codex SessionStart hooks, as hook JSON
    (``systemMessage`` for the user, ``additionalContext`` for the agent).
    Must never raise or block: any failure silently emits nothing.
    """
    try:
        agent = _HOOK_AGENT_BY_MARKER.get(marker or "")
        if agent is None or not profiles:
            return
        if _read_hook_event_name() != "SessionStart":
            return
        message = alignment_warning(agent, profiles[0])
        if not message:
            return
        sys.stdout.write(
            json.dumps(
                {
                    "systemMessage": message,
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": message,
                    },
                }
            )
            + "\n"
        )
        sys.stdout.flush()
    except Exception:  # noqa: BLE001 - a hook must never break the session
        return
