"""Wrap CLI commands to run through Headroom proxy.

Usage:
    headroom wrap claude                    # Start proxy + claude
    headroom wrap copilot -- --model ...    # Start proxy + launch GitHub Copilot CLI
    headroom wrap vscode                    # Transparently proxy VS Code Copilot
    headroom wrap vscode-claude             # Transparently proxy VS Code Claude Code
    headroom wrap codex                     # Start proxy + OpenAI Codex CLI
    headroom wrap aider                     # Start proxy + aider
    headroom wrap openclaude                # Start proxy + OpenClaude
    headroom wrap vibe                      # Start proxy + Mistral Vibe
    headroom wrap grok                      # Start proxy + Grok CLI
    headroom wrap cursor                    # Start proxy + print Cursor config instructions
    headroom wrap antigravity               # Start proxy + print Antigravity config instructions
    headroom wrap grok-build                # Start proxy + configure Grok Build
    headroom wrap openclaw                  # Install + configure OpenClaw plugin
    headroom wrap hermes                    # Start proxy + Hermes agent
    headroom wrap claude --port 9999        # Custom proxy port
    headroom wrap claude -- --model opus    # Pass args to claude
"""

from __future__ import annotations

import atexit
import errno
import hashlib
import hmac
import importlib.util
import io
import ipaddress
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections.abc import Callable, Collection, Mapping, MutableMapping
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, NamedTuple, cast

import tomllib

from headroom._subprocess import identity_mismatch as _shared_identity_mismatch
from headroom._subprocess import pid_alive, proc_identity, python_child_env, run
from headroom.binaries import which_outside_cwd

# Fix Windows cp1252 encoding — box-drawing characters require UTF-8
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import click

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from headroom import fileperms, fsutil
from headroom._version import __version__ as _HEADROOM_VERSION
from headroom._version import normalize_release_version as _normalize_release_version
from headroom.agent_savings import (
    apply_agent_savings_env_defaults,
)
from headroom.ccr_files import file_retrieval_requested
from headroom.cli.port_discovery import proxy_port_option, warn_codex_provider_port_change
from headroom.cli.proxy import ensure_proxy_dependencies
from headroom.copilot_auth import (
    _API_TOKEN_ENV_VARS,
    _API_TOKEN_EXPIRES_AT_ENV_VAR,
    _COPILOT_OAUTH_TOKEN_ENV_VARS,
    _GENERIC_GITHUB_TOKEN_ENV_VARS,
    _REFRESH_OAUTH_TOKEN_ENV_VAR,
    CopilotSubscriptionTokenResolution,
    fetch_copilot_models,
    has_oauth_auth,
    resolve_client_bearer_token,
    resolve_copilot_api_url,
    resolve_subscription_bearer_token_details,
)
from headroom.providers.aider import build_launch_env as _build_aider_launch_env
from headroom.providers.antigravity import (
    render_setup_lines as _render_antigravity_setup_lines,
)
from headroom.providers.claude import (
    CLAUDE_AUTH_KEYS,
    DEFAULT_1M_MODEL,
    HEADROOM_1M_MODEL_ENV,
    REMOTE_CONTROL_BASE_URL_ENV,
    TOOL_SEARCH_DEFAULT,
    TOOL_SEARCH_ENV,
    VSCODE_CLAUDE_TOOL_SEARCH,
    claude_auth_conflict_message,
    claude_auth_conflict_sources,
    claude_effective_env,
    claude_user_settings_path,
    code_mode_gate_short_message,
    code_mode_requested,
    configure_vscode_claude_settings,
    detect_claude_code_version,
    remote_control_applies_to_auth,
    remote_control_gate_active,
    remote_control_gate_message,
    remote_control_gate_short_message,
    remote_control_sibling_gate_note,
    remove_vscode_claude_settings,
    resolve_1m_model,
    resolve_vscode_claude_model,
    resolve_vscode_claude_model_for_instructions,
    vscode_claude_proxy_url,
)
from headroom.providers.claude import (
    proxy_base_url as _claude_proxy_base_url,
)
from headroom.providers.claude.runtime import TOOL_SEARCH_FOUNDRY_DEFAULT
from headroom.providers.codex import build_launch_env as _build_codex_launch_env
from headroom.providers.codex.config_toml import (
    loads_codex_config,
    root_assignment_lines,
    split_toml_lines,
)
from headroom.providers.codex.install import (
    CodexAuthConfigError,
    build_codex_auth_config,
    cleanup_codex_auth_helper,
    codex_auth_helper_is_referenced,
    codex_auth_helper_path,
    codex_supports_websockets,
    codex_uses_chatgpt_auth,
)
from headroom.providers.codex.threads import retag_to_headroom, retag_to_native
from headroom.providers.copilot import (
    LOCAL_HARNESS_SETTINGS,
    configure_vscode_proxy_settings,
    copilot_harness_settings_enabled,
    remove_vscode_proxy_settings,
    unrouted_vscode_profiles,
    vscode_proxy_url,
    vscode_settings_path,
)
from headroom.providers.copilot import (
    build_launch_env as _build_copilot_launch_env,
)
from headroom.providers.copilot import (
    copilot_model_from_args as _copilot_model_from_args_impl,
)
from headroom.providers.copilot import (
    default_wire_api_for_model as _copilot_default_wire_api_for_model_impl,
)
from headroom.providers.copilot import (
    detect_running_proxy_backend as _copilot_detect_running_proxy_backend,
)
from headroom.providers.copilot import (
    is_auto_model as _is_auto_model,
)
from headroom.providers.copilot import (
    model_configured as _copilot_model_configured_impl,
)
from headroom.providers.copilot import (
    provider_key_source as _copilot_provider_key_source,
)
from headroom.providers.copilot import (
    query_proxy_config as _copilot_query_proxy_config,
)
from headroom.providers.copilot import (
    resolve_provider_type as _copilot_resolve_provider_type,
)
from headroom.providers.copilot import (
    strip_auto_model_args as _strip_auto_model_args,
)
from headroom.providers.copilot import (
    validate_configuration as _validate_copilot_configuration,
)
from headroom.providers.cursor import render_setup_lines as _render_cursor_setup_lines
from headroom.providers.droid import (
    DEFAULT_FACTORY_API_URL,
    canonical_factory_api_url,
    resolve_factory_upstream,
)
from headroom.providers.droid import proxy_base_url as droid_proxy_base_url
from headroom.providers.grok import (
    DEFAULT_API_URL as _GROK_DEFAULT_API_URL,
)
from headroom.providers.grok import (
    build_launch_env as _build_grok_launch_env,
)
from headroom.providers.grok_build import render_setup_lines as _render_grok_build_setup_lines
from headroom.providers.grok_build.config import (
    grok_config_paths,
    inject_grok_provider_config,
    restore_grok_provider_config,
)
from headroom.providers.hermes import build_launch_env as _build_hermes_launch_env
from headroom.providers.hermes import unsupported_provider_error as _hermes_provider_error
from headroom.providers.kimi import build_launch_env as _build_kimi_launch_env
from headroom.providers.mistral_vibe import build_launch_env as _build_mistral_vibe_launch_env
from headroom.providers.mistral_vibe import (
    vibe_args_are_programmatic as _vibe_args_are_programmatic,
)
from headroom.providers.mistral_vibe import (
    vibe_args_request_help_or_version as _vibe_args_request_help_or_version,
)
from headroom.providers.mistral_vibe import vibe_uses_oidc_auth as _vibe_uses_oidc_auth
from headroom.providers.omp import build_launch_env as _build_omp_launch_env
from headroom.providers.omp import inject_models_override as _inject_omp_models_override
from headroom.providers.omp import models_yml_path as _omp_models_yml_path
from headroom.providers.omp import restore_models_override as _restore_omp_models_override
from headroom.providers.openclaw import (
    OPENCLAW_NPM_PACKAGE,
)
from headroom.providers.openclaw import (
    build_plugin_entry as _build_openclaw_plugin_entry_impl,
)
from headroom.providers.openclaw import (
    build_unwrap_entry as _build_openclaw_unwrap_entry_impl,
)
from headroom.providers.openclaw import (
    decode_entry_json as _decode_openclaw_entry_json_impl,
)
from headroom.providers.opencode import build_launch_env as _build_opencode_launch_env
from headroom.providers.opencode.config import (
    _MCP_MARKER_END,  # noqa: F401
    _MCP_MARKER_START,
    _PROVIDER_MARKER_END,  # noqa: F401
    _PROVIDER_MARKER_START,
    _parse_json_loose,
    clear_managed_state,
    extra_models_from_env,
    inject_opencode_provider_config,
    migrate_legacy_opencode_jsonc_backup,
    opencode_config_is_empty,
    opencode_config_paths,
    parse_extra_model_spec,
    read_managed_state,
    record_opencode_config_origin,
    remove_managed_opencode_provider,
    snapshot_opencode_config_if_unwrapped,
    strip_opencode_headroom_blocks,
)
from headroom.providers.opencode.runtime import (
    opencode_major_version,
    with_opencode_standalone,
)
from headroom.providers.wrap_registry import WRAP_TARGETS, WrapTarget
from headroom.providers.wrap_registry import build_launch_env as _build_registry_launch_env
from headroom.providers.zcode import (
    detect_upstream as _detect_zcode_upstream,
)
from headroom.providers.zcode import (
    render_setup_lines as _render_zcode_setup_lines,
)
from headroom.providers.zcode import (
    upstream_to_proxy_urls as _zcode_upstream_to_urls,
)
from headroom.proxy.project_context import with_project_prefix as _with_project_prefix

from .main import main

_COPILOT_PROXY_SEED_ENV_VARS = (
    "GITHUB_COPILOT_API_TOKEN",
    _REFRESH_OAUTH_TOKEN_ENV_VAR,
    _API_TOKEN_EXPIRES_AT_ENV_VAR,
)
_COPILOT_SUBSCRIPTION_LAUNCH_SECRET_ENV_VARS = (
    *_API_TOKEN_ENV_VARS,
    _REFRESH_OAUTH_TOKEN_ENV_VAR,
    _API_TOKEN_EXPIRES_AT_ENV_VAR,
    *_COPILOT_OAUTH_TOKEN_ENV_VARS,
    *_GENERIC_GITHUB_TOKEN_ENV_VARS,
)


def _scrub_copilot_proxy_seed_env(env: dict[str, str]) -> None:
    for key in _COPILOT_PROXY_SEED_ENV_VARS:
        env.pop(key, None)


def _scrub_copilot_subscription_launch_env(env: dict[str, str]) -> None:
    for key in _COPILOT_SUBSCRIPTION_LAUNCH_SECRET_ENV_VARS:
        env.pop(key, None)


def _read_text(path: Path) -> str:
    """Read a text file as UTF-8, falling back to the system locale encoding."""
    return fsutil.read_text(path)


def _project_state_root(path: Path) -> Path | None:
    """Project root for a project-local state path (``<root>/.claude/<file>``).

    Returns ``None`` when the root is the user's home directory, matching the
    shared policy that home/global state keeps dotfile-symlink support.
    """
    parent = path.parent
    root = parent.parent if parent.name == ".claude" else parent
    if fsutil.is_home_path(root):
        return None
    return root


def _prepare_project_memory_db(*, cwd: Path | None = None) -> Path:
    """Create ``<cwd>/.headroom`` safely and validate the memory DB targets.

    The repository can commit ``.headroom`` or the SQLite files as symlinks;
    create the directory through descriptor-anchored, no-follow operations and
    refuse symlinked/escaping DB and graph-DB paths before anything uses them.
    """
    root = Path(os.path.abspath(cwd or Path.cwd()))
    db_path = root / ".headroom" / "memory.db"
    if fsutil.is_home_path(root):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_path
    from headroom.memory.storage_paths import guard_memory_db_path

    return guard_memory_db_path(db_path, create_parent=True, cwd=root)


_AUTO_SCOPE = object()


def _write_text(path: Path, content: str, *, root: Path | None | object = _AUTO_SCOPE) -> None:
    """Write a text file as UTF-8 without translating line endings (preserves CRLF).

    *root* selects the scope: omitted means infer from cwd (project writes are
    confined and never follow symlinks); ``None`` is an explicit user/global
    scope (custom ``CODEX_HOME`` etc. keep dotfile-symlink behavior); a Path is
    that project root, written without following symlinks.
    """
    effective = fsutil.project_root_for(path) if root is _AUTO_SCOPE else root
    if effective is None:
        fsutil.write_text(path, content)
    else:
        assert isinstance(effective, Path)
        fsutil.write_text(path, content, follow_symlinks=False, root=effective)


def _read_settings_for_write(path: Path) -> dict[str, Any]:
    """Read a Claude settings file that is about to be mutated, or refuse to write.

    Callers previously fell back to ``{}`` when the file existed but would not
    parse, then wrote that back — turning a hand-edited typo or a transient read
    error into total loss of the user's ``permissions``/``env``/``hooks``. Abort
    instead, mirroring ``mcp_registry.claude._read_json_for_write``: a malformed
    config is the user's to fix, and no Headroom feature is worth erasing it.

    An **empty** file is the one safe exception and is treated as ``{}``: there
    are no settings in it to lose, and refusing would strand the user behind a
    file they cannot see anything wrong with. A zero-byte settings.json is also
    the classic residue of an interrupted non-atomic write (the failure mode
    :func:`headroom.fsutil.write_text` now prevents), so recovering from it is
    exactly right. Anything non-empty that will not parse is treated as data.
    """
    if not path.exists():
        return {}
    try:
        raw = _read_text(path)
    except OSError as exc:
        raise click.ClickException(
            f"could not read {path} ({exc}). Fix or move it, then re-run — "
            "refusing to overwrite it and lose your settings."
        ) from exc
    if not raw.strip():
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise click.ClickException(
            f"{path} is not valid JSON ({exc}). Fix or move it, then re-run — "
            "refusing to overwrite it and lose your settings."
        ) from exc
    if not isinstance(payload, dict):
        raise click.ClickException(
            f"{path} does not contain a JSON object. Fix or move it, then re-run."
        )
    return cast("dict[str, Any]", payload)


def _claude_settings_env(path: Path) -> dict[str, object]:
    """Read a Claude settings env block for preflight validation."""
    env = _read_settings_for_write(path).get("env")
    return dict(env) if isinstance(env, dict) else {}


def _claude_managed_settings_path() -> Path:
    """Where Claude Code reads its admin-managed settings file.

    Managed policy delivered another way (a macOS MDM profile, the Windows
    registry) is not read here.
    """
    if sys.platform == "darwin":
        return Path("/Library/Application Support/ClaudeCode/managed-settings.json")
    if sys.platform == "win32":
        return Path(r"C:\Program Files\ClaudeCode\managed-settings.json")
    return Path("/etc/claude-code/managed-settings.json")


def _claude_managed_settings_env(path: Path) -> dict[str, object]:
    """The env block of the managed settings; ``{}`` if absent or unreadable.

    The file belongs to an admin and wrap never writes it, so a broken one is
    reported and skipped rather than stopping the launch.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        click.echo(f"  Warning: could not read {path} ({exc}); ignoring it.")
        return {}
    env = payload.get("env") if isinstance(payload, dict) else None
    return dict(env) if isinstance(env, dict) else {}


def _claude_env_layers(
    project_local_settings_path: Path,
) -> list[tuple[str, Mapping[str, object]]]:
    """Claude Code's env sources, lowest precedence first.

    Its settings files outrank the shell, and managed settings outrank
    everything, ``--settings`` included.
    """
    user = claude_user_settings_path()
    project = Path.cwd() / ".claude" / "settings.json"
    managed = _claude_managed_settings_path()
    return [
        ("shell environment", os.environ),
        (str(user), _claude_settings_env(user)),
        (str(project), _claude_settings_env(project)),
        (str(project_local_settings_path), _claude_settings_env(project_local_settings_path)),
        (str(managed), _claude_managed_settings_env(managed)),
    ]


def _raise_on_claude_auth_conflict(layers: list[tuple[str, Mapping[str, object]]]) -> None:
    """Refuse an auth state Claude Code rejects before mutating wrap state."""
    conflict = claude_auth_conflict_sources(*layers)
    if conflict is not None:
        raise click.ClickException(claude_auth_conflict_message(conflict))


_CLAUDE_BEDROCK_ENV = "CLAUDE_CODE_USE_BEDROCK"
# Every cloud mode Claude Code can be in. A routed Bedrock session turns all of
# them off: with any one left on, Claude Code calls that cloud directly.
_CLAUDE_CLOUD_MODE_ENVS = (
    _CLAUDE_BEDROCK_ENV,
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)
# AWS settings a Bedrock user may keep only in a Claude settings env block. The
# proxy calls Bedrock itself, so it needs them in its own environment.
_CLAUDE_BEDROCK_AWS_KEYS = (
    "AWS_PROFILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
)


def _is_env_truthy(value: str) -> bool:
    """Claude Code's reading of a flag env var such as CLAUDE_CODE_USE_BEDROCK."""
    return value.strip().lower() in ("1", "true", "yes", "on")


def _claude_bedrock_bypass_reason(
    claude_env: Mapping[str, tuple[str, str]],
    *,
    managed_source: str,
    backend: str | None,
    no_proxy: bool,
    claude_args: tuple[str, ...],
) -> str | None:
    """Why wrap cannot route this Bedrock-mode session through Headroom, or None."""
    if claude_env[_CLAUDE_BEDROCK_ENV][1] == managed_source:
        return f"it is set in {managed_source}, which outranks wrap; ask your admin to remove it"
    for key in (*_CLAUDE_CLOUD_MODE_ENVS[1:], "ANTHROPIC_BASE_URL"):
        if claude_env.get(key, ("", ""))[1] == managed_source:
            return (
                f"{key} is set in {managed_source}, which outranks wrap; "
                "ask your admin to remove it"
            )
    if "ANTHROPIC_BEDROCK_BASE_URL" in claude_env or _is_env_truthy(
        claude_env.get("CLAUDE_CODE_SKIP_BEDROCK_AUTH", ("", ""))[0]
    ):
        return "it goes through your own Bedrock gateway, which the proxy would skip"
    if no_proxy:
        return "--no-proxy reuses a proxy whose backend wrap does not set"
    if backend not in (None, "bedrock"):
        return f"the proxy backend is '{backend}', not 'bedrock'"
    if any(arg == "--settings" or arg.startswith("--settings=") for arg in claude_args):
        return "your own --settings would replace the override wrap passes to Claude Code"
    return None


def _instruction_write_root(file_path: Path) -> Path | None:
    """Nearest existing ancestor directory to confine a project instruction write.

    Refuses a symlinked/non-directory ancestor so a missing nested path cannot
    be created through a repository-committed symlink. Returns ``None`` when
    that ancestor is ``$HOME`` (user-global state keeps dotfile symlinks).
    """
    root = fsutil.nearest_existing_dir(file_path.parent)
    if fsutil.is_home_path(root):
        return None
    return root


def _append_text(path: Path, content: str, *, root: Path | None | object = _AUTO_SCOPE) -> None:
    """Append to a text file as UTF-8 without translating line endings.

    *root* selects the scope exactly like :func:`_write_text`.
    """
    effective = fsutil.project_root_for(path) if root is _AUTO_SCOPE else root
    if effective is None:
        fsutil.append_text(path, content)
    else:
        assert isinstance(effective, Path)
        fsutil.append_text(path, content, follow_symlinks=False, root=effective)


_WRAP_PROXY_TIMEOUT_ENV = "HEADROOM_WRAP_PROXY_TIMEOUT"
_WRAP_PROXY_TIMEOUT_DEFAULT_SECONDS = 45
_WRAP_PROXY_TIMEOUT_ML_DEFAULT_SECONDS = 90
_WRAP_PROXY_TIMEOUT_ML_MODULES = ("torch", "sentence_transformers", "spacy")
# Issue #746: Claude Code disables on-demand tool loading (deferral) when
# ANTHROPIC_BASE_URL is a custom host and ENABLE_TOOL_SEARCH is unset, which
# inflates the local context window by tens of K tokens. Setting the env var
# when we launch Claude Code keeps deferral on. The generic default stays
# "true" for non-Foundry sessions, while Foundry uses a dedicated compatibility
# default of "false" because its upstream does not support the deferred-tool
# shape. The key/defaults are shared with `init` and `install` via the Claude
# provider package to prevent drift.
_TOOL_SEARCH_ENV = TOOL_SEARCH_ENV
_TOOL_SEARCH_DEFAULT = TOOL_SEARCH_DEFAULT
_TOOL_SEARCH_FOUNDRY_DEFAULT = TOOL_SEARCH_FOUNDRY_DEFAULT
_AGENT_SAVINGS_WRAP_AGENTS = {
    "antigravity",
    "claude",
    "codex",
    "cursor",
    "grok",
    "grok_build",
}
_CLAUDE_PROJECT_SETTINGS_ENV = "HEADROOM_CLAUDE_PROJECT_SETTINGS"

# 1M context window for `wrap claude` (#1158). Claude Code only sends the
# `context-1m` beta header — unlocking the 1M window for entitled subscription
# users — when the model id carries the `[1m]` suffix. Behind a custom
# ANTHROPIC_BASE_URL (the proxy) its `/model` picker selection does not survive,
# so `--1m` forces the suffix via ANTHROPIC_MODEL on the launched process.
_ANTHROPIC_MODEL_ENV = "ANTHROPIC_MODEL"
# Private aliases preserve the standalone wrapper's existing test and import
# surface while the provider runtime owns the 1M selection contract.
_1M_MODEL_ENV = HEADROOM_1M_MODEL_ENV
_DEFAULT_1M_MODEL = DEFAULT_1M_MODEL


_resolve_1m_model = resolve_1m_model


def _apply_1m_to_claude_args(args: tuple[str, ...]) -> tuple[tuple[str, ...], str | None]:
    """Add the ``[1m]`` suffix to an explicit ``--model`` in pass-through args.

    Claude Code gives the ``--model`` CLI flag precedence over the
    ``ANTHROPIC_MODEL`` env var, so when a user passes both ``--1m`` and
    ``--model X`` the env-var suffix is silently shadowed and the session caps at
    200k (#2915). Rewriting the flag's value the same way ``_resolve_1m_model``
    rewrites the env var keeps ``--1m`` effective on the higher-precedence flag.

    Handles ``--model VALUE`` and ``--model=VALUE`` (the first occurrence only, as
    Claude Code honours the first). Idempotent via ``_resolve_1m_model``. Returns
    ``(new_args, rewritten_value)``; ``rewritten_value`` is ``None`` when no
    ``--model`` was present (the env-var path already covers that case).
    """
    out = list(args)
    for i, arg in enumerate(out):
        if arg == "--model" and i + 1 < len(out):
            rewritten = _resolve_1m_model(out[i + 1])
            out[i + 1] = rewritten
            return tuple(out), rewritten
        if arg.startswith("--model="):
            rewritten = _resolve_1m_model(arg.split("=", 1)[1])
            out[i] = f"--model={rewritten}"
            return tuple(out), rewritten
    return tuple(out), None


def _write_claude_session_settings_file(payload: dict[str, Any]) -> Path:
    """Write merged pass-through settings to an owner-only temporary file.

    A file-backed ``--settings`` must stay a path on the command line: inlining
    its JSON would publish any API keys or tokens it holds in process arguments.
    """
    fd, name = tempfile.mkstemp(prefix="headroom-claude-settings-", suffix=".json")
    path = Path(name)
    handle: Any = None
    try:
        os.chmod(path, 0o600)
        handle = os.fdopen(fd, "w", encoding="utf-8")
        fd = -1
        with handle:
            json.dump(payload, handle)
    except BaseException:
        if handle is not None:
            handle.close()
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _merge_route_into_claude_settings_value(
    value: str, *, route_key: str, route_url: str, temp_files: list[Path]
) -> str:
    """Merge *route_key* into a pass-through ``--settings`` value.

    Inline JSON stays inline. A settings file is copied to an owner-only temp
    file with the route merged in, so file-held credentials never become
    process arguments.
    """
    raw = value.strip()
    text: str | None = raw if raw.startswith("{") else None
    file_backed = False
    if text is None:
        try:
            path = Path(raw).expanduser()
            if path.is_file():
                text = _read_text(path)
                file_backed = True
        except OSError as exc:
            raise click.ClickException(
                f"could not read pass-through --settings {value!r} ({exc}); fix or remove it "
                "so wrap can route this session."
            ) from exc
    if text is None:
        raise click.ClickException(
            f"could not merge Headroom's session route into pass-through --settings {value!r}; "
            "pass a JSON object or a readable settings file, or fix project-local settings "
            "persistence."
        )
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise click.ClickException(
            f"pass-through --settings {value!r} is not valid JSON ({exc}); fix it so wrap can "
            "merge the session route."
        ) from exc
    if not isinstance(payload, dict):
        raise click.ClickException(
            f"pass-through --settings {value!r} must be a JSON object so wrap can merge the "
            "session route."
        )
    env = payload.get("env")
    env_map = dict(env) if isinstance(env, dict) else {}
    env_map[route_key] = route_url
    payload["env"] = env_map
    if file_backed:
        temp_path = _write_claude_session_settings_file(payload)
        temp_files.append(temp_path)
        return str(temp_path)
    return json.dumps(payload)


def _claude_session_route_args(
    claude_args: tuple[str, ...],
    *,
    route_key: str,
    route_url: str,
    managed_env: Mapping[str, object],
    managed_source: str,
    temp_files: list[Path],
) -> tuple[str, ...]:
    """Session-scoped ``--settings`` override routing Claude Code through Headroom.

    Used when project-local settings could not be persisted: shell env alone is
    outranked by Claude's settings files. Managed settings outrank ``--settings``,
    so a conflicting managed route is an actionable error; a pass-through
    ``--settings`` value is merged with instead of duplicated. Arguments after
    Claude's own ``--`` separator are literal prompts, not options.
    """
    if route_key in managed_env and str(managed_env.get(route_key) or "").strip() != route_url:
        raise click.ClickException(
            f"{route_key} is set in {managed_source}, which outranks the session "
            f"--settings override wrap needs because project-local settings could not be "
            f"persisted; ask your admin to remove it or set it to {route_url}."
        )
    args = list(claude_args)
    replaced = False
    for index, arg in enumerate(args):
        if arg == "--":
            break
        if arg == "--settings":
            if index + 1 >= len(args):
                raise click.ClickException(
                    "your pass-through --settings is missing its value; fix or remove it so "
                    "wrap can route this session."
                )
            args[index + 1] = _merge_route_into_claude_settings_value(
                args[index + 1], route_key=route_key, route_url=route_url, temp_files=temp_files
            )
            replaced = True
        elif arg.startswith("--settings="):
            args[index] = "--settings=" + _merge_route_into_claude_settings_value(
                arg.split("=", 1)[1],
                route_key=route_key,
                route_url=route_url,
                temp_files=temp_files,
            )
            replaced = True
    if replaced:
        return tuple(args)
    return ("--settings", json.dumps({"env": {route_key: route_url}}), *claude_args)


def _normalize_tool_search_mode(value: str) -> str:
    """Validate an ``ENABLE_TOOL_SEARCH`` value and return it normalized.

    Mirrors the values Claude Code accepts: truthy (``true``/``1``/``yes``/
    ``on``), falsy (``false``/``0``/``no``/``off``), ``auto``, or ``auto:N``
    where ``N`` is 0-100. Raises :class:`click.ClickException` on anything else
    so a typo fails loudly instead of silently leaving deferral off.
    """
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on", "false", "0", "no", "off", "auto"}:
        return normalized
    if normalized.startswith("auto:"):
        suffix = normalized[len("auto:") :]
        if suffix.isdigit() and 0 <= int(suffix) <= 100:
            return normalized
    raise click.ClickException(
        f"--tool-search must be one of: true, false, auto, auto:N (N 0-100); got {value!r}"
    )


def _configure_tool_search_env(env: dict[str, str], flag_value: str | None) -> str | None:
    """Set ``ENABLE_TOOL_SEARCH`` in ``env`` so Claude Code keeps deferring tools.

    Precedence:

    1. explicit ``--tool-search`` flag — wins (the user asked for it on the CLI),
    2. a pre-existing ``ENABLE_TOOL_SEARCH`` in the environment — respected and
       left untouched (the user's own Claude Code knob),
    3. the built-in mode-specific default (``true`` normally, ``false`` on
       Foundry).

    Returns the value written, or ``None`` when an existing environment value
    was deliberately left in place.
    """
    if flag_value is not None:
        value = _normalize_tool_search_mode(flag_value)
        env[_TOOL_SEARCH_ENV] = value
        return value
    # An empty / whitespace value counts as unset: Claude Code treats an empty
    # ENABLE_TOOL_SEARCH as absent (so deferral would stay off), so we override
    # it with the default rather than forwarding a no-op value.
    existing = env.get(_TOOL_SEARCH_ENV)
    if existing is not None and existing.strip():
        return None
    default = (
        _TOOL_SEARCH_FOUNDRY_DEFAULT if env.get("CLAUDE_CODE_USE_FOUNDRY") else _TOOL_SEARCH_DEFAULT
    )
    env[_TOOL_SEARCH_ENV] = default
    return default


# ENABLE_TOOL_SEARCH modes that turn deferral OFF. Everything else Claude Code
# accepts (true/1/yes/on/auto/auto:N) keeps on-demand tool loading active.
_TOOL_SEARCH_FALSY = {"false", "0", "no", "off"}


# Reduce-at-source: CLI tools pad tool_result output with progress bars, pager
# framing, funding/telemetry banners, and version nags — all zero-signal tokens
# the agent never acts on. Setting conservative, SAFE env defaults in the
# launched agent's environment makes those tools emit less AT THE SOURCE, so the
# proxy never has to strip them. Only knobs that can't hide diffs, errors,
# summaries, or search results are set here (no blanket --silent/--quiet).
# Opt out entirely with HEADROOM_WRAP_QUIET=0 (or false/no/off).
_QUIET_CLI_ENV = "HEADROOM_WRAP_QUIET"
_QUIET_CLI_FALSY = {"0", "false", "no", "off"}
# name -> value, injected only when the user has not already set it. Every entry
# here suppresses ONLY zero-signal chatter — telemetry pings, version nags,
# funding/first-run banners, progress bars, pager framing — never diffs, errors,
# summaries, or search results.
_QUIET_CLI_DEFAULTS: dict[str, str] = {
    "GIT_PAGER": "cat",  # never page (keeps full content, drops pager framing)
    "PIP_QUIET": "1",  # drop "Requirement already satisfied"/download chatter
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",  # drop the "new pip available" nag
    "npm_config_fund": "false",  # drop the funding banner
    "npm_config_audit": "false",  # drop the audit summary (not a security scan here)
    "npm_config_progress": "false",  # drop the install progress bar
    "npm_config_update_notifier": "false",  # drop the boxed "update available" notice
    # Cross-tool telemetry opt-out standard (consoledonottrack.com), honored by
    # turbo, netlify, gatsby, and many others to drop telemetry pings/banners.
    "DO_NOT_TRACK": "1",
    # .NET SDK: telemetry ping + the "Welcome to .NET" logo/copyright banner.
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_NOLOGO": "1",
    # JS framework telemetry banners printed on build/dev.
    "NEXT_TELEMETRY_DISABLED": "1",
    "GATSBY_TELEMETRY_DISABLED": "1",
    "ASTRO_TELEMETRY_DISABLED": "1",
    "NG_CLI_ANALYTICS": "false",  # Angular CLI analytics ping + first-run prompt
    # Homebrew's "==> ... hints" chatter (not warnings/errors).
    "HOMEBREW_NO_ENV_HINTS": "1",
}


def _quiet_cli_enabled() -> bool:
    """Quiet-CLI source defaults are on unless HEADROOM_WRAP_QUIET is falsy."""
    return os.environ.get(_QUIET_CLI_ENV, "").strip().lower() not in _QUIET_CLI_FALSY


def _configure_quiet_cli_env(env: dict[str, str]) -> list[str]:
    """Inject SAFE quiet-CLI defaults into ``env`` in place; return names set.

    No-op when ``HEADROOM_WRAP_QUIET`` is falsy. A value the user already set
    always wins (defaults are only filled when absent). ``PYTEST_ADDOPTS`` is
    *augmented* with ``-q`` rather than clobbered, so an existing value survives.
    Nothing RISKY (anything that could suppress diffs/errors/summaries/search
    output) is ever set here.
    """
    if not _quiet_cli_enabled():
        return []
    written: list[str] = []
    for name, value in _QUIET_CLI_DEFAULTS.items():
        if name not in env:
            env[name] = value
            written.append(name)
    existing = env.get("PYTEST_ADDOPTS", "")
    if "-q" not in existing.split():
        env["PYTEST_ADDOPTS"] = f"{existing} -q".strip()
        written.append("PYTEST_ADDOPTS")
    return written


def _resolved_tool_search_mode(flag_value: str | None) -> str:
    """Predict the ``ENABLE_TOOL_SEARCH`` value the launched process will get.

    Runs :func:`_configure_tool_search_env` against a throwaway copy of the
    relevant environment, so messages printed *before* the real injection (the
    Remote Control sibling note, issue #1779) apply the exact same precedence
    (flag > existing non-blank env > default) and can never drift from it.
    """
    probe: dict[str, str] = {}
    existing = os.environ.get(_TOOL_SEARCH_ENV)
    if existing is not None:
        probe[_TOOL_SEARCH_ENV] = existing
    if os.environ.get("CLAUDE_CODE_USE_FOUNDRY"):
        probe["CLAUDE_CODE_USE_FOUNDRY"] = os.environ["CLAUDE_CODE_USE_FOUNDRY"]
    written = _configure_tool_search_env(probe, flag_value)
    return written if written is not None else probe.get(_TOOL_SEARCH_ENV, "")


def _tool_search_mode_is_active(value: str) -> bool:
    """Whether an ``ENABLE_TOOL_SEARCH`` mode keeps tool deferral on (#746)."""
    return value.strip().lower() not in _TOOL_SEARCH_FALSY


def _live_wrap_module() -> Any:
    """Return the current live wrap module instance."""
    return cast(Any, sys.modules[__name__])


def _module_available(module_name: str) -> bool:
    """Return whether an optional module is installed without importing it."""

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _ml_wrap_extras_detected() -> bool:
    """Detect slow optional ML stacks without triggering their import cost."""

    return any(_module_available(module_name) for module_name in _WRAP_PROXY_TIMEOUT_ML_MODULES)


def _wrap_agent_savings_profile(agent_type: str) -> str | None:
    """Return the savings profile required for agent wrappers, if any."""

    if agent_type not in _AGENT_SAVINGS_WRAP_AGENTS:
        return None
    return os.environ.get("HEADROOM_SAVINGS_PROFILE") or None


def _default_wrap_proxy_timeout_seconds() -> int:
    """Return the default wrap proxy startup timeout for this environment."""

    if _ml_wrap_extras_detected():
        return _WRAP_PROXY_TIMEOUT_ML_DEFAULT_SECONDS
    return _WRAP_PROXY_TIMEOUT_DEFAULT_SECONDS


def _resolve_wrap_proxy_timeout_seconds() -> int:
    """Resolve the wrap proxy readiness timeout from env or defaults."""

    raw = os.environ.get(_WRAP_PROXY_TIMEOUT_ENV, "").strip()
    if not raw:
        return _default_wrap_proxy_timeout_seconds()

    try:
        timeout_seconds = int(raw)
    except ValueError:
        raise RuntimeError(
            f"{_WRAP_PROXY_TIMEOUT_ENV} must be a positive integer number of seconds (got {raw!r})"
        ) from None
    if timeout_seconds <= 0:
        raise RuntimeError(
            f"{_WRAP_PROXY_TIMEOUT_ENV} must be a positive integer number of seconds (got {raw!r})"
        )
    return timeout_seconds


def _print_telemetry_notice() -> None:
    """Print a telemetry notice when anonymous telemetry is enabled.

    Respects the HEADROOM_TELEMETRY and HEADROOM_TELEMETRY_WARN feature flags.
    Does nothing when telemetry or warnings are disabled.
    """
    from headroom.telemetry.beacon import format_telemetry_notice

    notice = format_telemetry_notice(prefix="  ")
    if notice:
        click.echo(notice)


# Proxy health check (reused from evals/suite_runner.py pattern)


def _check_proxy(port: int) -> bool:
    """Check if Headroom proxy is running on given port."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(1)
            s.connect(("127.0.0.1", port))
            return True
    except (TimeoutError, ConnectionRefusedError, OSError):
        return False


def _foreign_listener(port: int) -> bool:
    """True when something accepts TCP on ``port`` but is not a Headroom proxy.

    ``_check_proxy`` is a bare TCP connect, so any service squatting the port
    (observed: a caveman gateway on 8787) satisfies it. Only a ``/health``
    payload that ``_is_headroom_health`` recognizes proves Headroom identity —
    generic JSON such as ``{"status": "ok"}`` does not. A listener without it
    must never be reused, restarted, or trusted as a live wrapped session.
    """
    if not _check_proxy(port):
        return False
    if _is_headroom_health(_query_proxy_health(port)):
        return False
    return _query_proxy_config(port) is None


def _port_bind_error(port: int) -> OSError | None:
    """Return the bind error for a local proxy port, or None when it is usable."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", port))
    except OSError as exc:
        return exc
    except OverflowError:
        return OSError(errno.EADDRNOTAVAIL, f"Port {port} out of range (0-65535)")
    return None


def _find_available_port(start_port: int, max_attempts: int = 100) -> int:
    """Find first available port >= start_port via socket.bind probe.

    Skips ports with EADDRINUSE (busy) and EACCES (reserved on Windows,
    privileged on Linux) — both indicate the port can't be bound here.
    Other OS errors (EADDRNOTAVAIL) propagate immediately.
    Raises RuntimeError when no port is found in range.
    """
    end_port = min(start_port + max_attempts, 65536)
    for port in range(start_port, end_port):
        error = _port_bind_error(port)
        if error is None:
            return port
        if error.errno not in (errno.EADDRINUSE, errno.EACCES):
            raise error
    raise RuntimeError(f"No available port found in range {start_port}-{end_port - 1}")


def _get_log_path(port: int | None = None) -> Path:
    """Get path for the proxy runtime log file.

    Per-port (``proxy-<port>.log``) so concurrent wrap sessions on different
    ports do not rotate a single shared log away; the legacy ``proxy.log``
    name is used when *port* is omitted.
    """
    from headroom import paths as _paths

    log_dir = _paths.log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    return _paths.proxy_log_path(port)


def _get_proxy_stdio_log_path(port: int | None = None) -> Path:
    """Get path for dedicated proxy stdio capture (per-port when *port* given).

    The filename comes from :func:`headroom.paths.proxy_stdio_log_path` (the
    single source of truth) while the directory comes from :func:`_get_log_path`,
    so a caller (or test) that redirects the log directory via that helper
    redirects the stdio capture with it.
    """
    from headroom import paths as _paths

    return _get_log_path(port).with_name(_paths.proxy_stdio_log_path(port).name)


# A proxy that dies during startup logs its shutdown summary after the error,
# so the end of the log is the summary box, not the cause. Quote from the first
# error-looking line instead.
# Click's own failures (``click.ClickException``) print ``Error: ...`` at the
# start of a line.
_PROXY_STARTUP_ERROR_RE = re.compile(
    r"\b(?:ERROR|CRITICAL)\b|Traceback \(most recent call last\)|^Error: ", re.MULTILINE
)
_PROXY_STARTUP_EXCERPT_CHARS = 500
# Never read a runaway log whole: look at most at the first and the last 64 KiB
# of this run's output. The error usually comes early, before the shutdown
# summary; the tail catches one that follows a long burst of startup output.
_PROXY_STARTUP_READ_BYTES = 64 * 1024


def _proxy_startup_failure_excerpt(stdio_log_path: Path, start: int) -> str:
    """Return the part of this run's stdio log that best explains a startup exit.

    Reads only what was written after byte offset ``start`` (the log is shared
    across runs): the first ``_PROXY_STARTUP_READ_BYTES`` of it and, when the run
    wrote more and the head has no error, the last ``_PROXY_STARTUP_READ_BYTES``.
    Prefers the first ERROR/CRITICAL/Traceback/``Error:`` line onwards, and falls
    back to the last few hundred characters of the first non-blank window.
    """
    try:
        with open(stdio_log_path, "rb") as fh:
            fh.seek(start)
            windows = [fh.read(_PROXY_STARTUP_READ_BYTES)]
            end = fh.seek(0, os.SEEK_END)
            tail_start = max(start + _PROXY_STARTUP_READ_BYTES, end - _PROXY_STARTUP_READ_BYTES)
            if end > tail_start and not _PROXY_STARTUP_ERROR_RE.search(
                windows[0].decode("utf-8", errors="replace")
            ):
                fh.seek(tail_start)
                windows.append(fh.read(_PROXY_STARTUP_READ_BYTES))
    except OSError:
        return "(no log output)"
    texts = [raw.decode("utf-8", errors="replace").strip() for raw in windows]
    for output in texts:
        match = _PROXY_STARTUP_ERROR_RE.search(output)
        if match is not None:
            line_start = output.rfind("\n", 0, match.start()) + 1
            return output[line_start : line_start + _PROXY_STARTUP_EXCERPT_CHARS]
    # No recognised error: quote the end of the first non-blank window, the head
    # when it has text (the startup output), otherwise the tail.
    for output in texts:
        if output:
            return output[-_PROXY_STARTUP_EXCERPT_CHARS:]
    return "(no log output)"


def _start_proxy(
    port: int,
    *,
    learn: bool = False,
    memory: bool = False,
    agent_type: str = "unknown",
    code_graph: bool = False,
    backend: str | None = None,
    anyllm_provider: str | None = None,
    region: str | None = None,
    openai_api_url: str | None = None,
    anthropic_api_url: str | None = None,
    vertex_api_url: str | None = None,
    clear_vertex_api_url: bool = False,
    copilot_api_token: str | None = None,
    copilot_refresh_oauth_token: str | None = None,
    copilot_api_token_expires_at: float | None = None,
    factory_api_url: str | None = None,
    proxy_extensions: list[str] | None = None,
) -> subprocess.Popen:
    """Start Headroom proxy as a background subprocess.

    Stdout and stderr are written to a dedicated per-port sibling file,
    `~/.headroom/logs/proxy-stdio-<port>.log`, to avoid pipe deadlock risk
    without competing with the rotating `proxy-<port>.log` runtime log.

    The caller is responsible for ensuring *port* is available
    (see ``_find_available_port``).
    """

    cmd = [
        sys.executable,
        "-P",
        "-m",
        "headroom.cli",
        "proxy",
        "--port",
        str(port),
        "--workers",
        "1",
    ]

    # Forward HEADROOM_MODE env var so the proxy respects the user's mode choice
    headroom_mode = os.environ.get("HEADROOM_MODE")
    if headroom_mode:
        cmd.extend(["--mode", headroom_mode])

    # Forward --learn flag to proxy subprocess
    if learn:
        cmd.append("--learn")

    # Forward --memory flag to proxy subprocess
    if memory:
        cmd.append("--memory")

    # Forward --code-graph flag to proxy subprocess (live file watcher)
    if code_graph:
        cmd.append("--code-graph")

    # Forward backend configuration to proxy subprocess
    _backend = backend or os.environ.get("HEADROOM_BACKEND")
    if _backend:
        cmd.extend(["--backend", _backend])

    _anyllm = anyllm_provider or os.environ.get("HEADROOM_ANYLLM_PROVIDER")
    if _anyllm:
        cmd.extend(["--anyllm-provider", _anyllm])

    _region = region or os.environ.get("HEADROOM_REGION")
    if _region:
        cmd.extend(["--region", _region])

    if openai_api_url:
        cmd.extend(["--openai-api-url", openai_api_url])

    if anthropic_api_url:
        cmd.extend(["--anthropic-api-url", anthropic_api_url])

    if vertex_api_url:
        cmd.extend(["--vertex-api-url", vertex_api_url])

    if factory_api_url:
        cmd.extend(["--factory-api-url", factory_api_url])
    # Extensions carried over from the proxy this one replaces (see
    # ``_dedicated_proxy_extensions``). The flag outranks the envvar in click,
    # so callers must not pass this when HEADROOM_PROXY_EXTENSIONS is set;
    # ``_ensure_proxy_unlocked`` checks that before asking.
    if proxy_extensions:
        cmd.extend(["--proxy-extension", ",".join(proxy_extensions)])

    timeout_seconds = _resolve_wrap_proxy_timeout_seconds()
    log_path = _get_log_path(port)
    stdio_log_path = _get_proxy_stdio_log_path(port)
    # The stdio log is appended to across runs; remember where this run starts
    # so a startup failure quotes this run's output, not an earlier one.
    try:
        stdio_log_start = stdio_log_path.stat().st_size
    except OSError:
        stdio_log_start = 0
    stdio_log_file = open(stdio_log_path, "a", encoding="utf-8")  # noqa: SIM115

    # Ensure proxy subprocess uses UTF-8 (Windows defaults to cp1252)
    proxy_env = python_child_env()
    _scrub_copilot_proxy_seed_env(proxy_env)
    # A wrap-owned proxy must be a single authoritative process so its orphan
    # watchdog can observe all activity before deciding to self-terminate.
    proxy_env.pop("HEADROOM_WORKERS", None)
    proxy_env.pop("HEADROOM_PROXY_CONFIG_JSON", None)
    proxy_env["PYTHONIOENCODING"] = "utf-8"
    # `python -m headroom.cli` prepends the launch cwd to sys.path, so running
    # `wrap` from a directory that contains a `headroom/` folder (most commonly a
    # clone of this repo, whose package lives at <root>/headroom/) shadows the
    # installed wheel with the raw source tree, which has no compiled
    # `headroom._core`. The proxy then dies with "No module named 'headroom._core'"
    # and wrap silently falls back to launching the client unwrapped (#2793).
    # PYTHONSAFEPATH disables that cwd prepend (Python 3.11+; a harmless no-op on
    # 3.10) so the subprocess always resolves the installed package.
    proxy_env["PYTHONSAFEPATH"] = "1"
    # Vertex AI RST_STREAMs HTTP/2 connections (error_code:2). Force HTTP/1.1
    # when wrapping a Vertex-mode client so upstream requests succeed.
    if os.environ.get("CLAUDE_CODE_USE_VERTEX") or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID"):
        proxy_env.setdefault("HEADROOM_HTTP2", "false")
    # Tell the proxy which agent is being wrapped (for traffic learning output)
    if agent_type != "unknown":
        proxy_env["HEADROOM_AGENT_TYPE"] = agent_type
        proxy_env.setdefault("HEADROOM_STACK", f"wrap_{agent_type}")
    # Mark the proxy as wrap-spawned so its orphan watchdog (proxy side) stops
    # it once no live wrap clients remain. Standalone `headroom proxy` and
    # persistent installs never get this flag and never self-exit. The proxy
    # is detached (setsid / breakaway flags), so without this a crashed or
    # killed wrapper leaks the proxy forever and later wraps silently reuse it.
    proxy_env["HEADROOM_WRAP_OWNED"] = "1"
    savings_profile = _wrap_agent_savings_profile(agent_type)
    if savings_profile is not None:
        apply_agent_savings_env_defaults(proxy_env, savings_profile)
    if openai_api_url:
        proxy_env["OPENAI_TARGET_API_URL"] = openai_api_url
    if anthropic_api_url:
        proxy_env["ANTHROPIC_TARGET_API_URL"] = anthropic_api_url
    if clear_vertex_api_url:
        proxy_env.pop("VERTEX_TARGET_API_URL", None)
    if vertex_api_url:
        proxy_env["VERTEX_TARGET_API_URL"] = vertex_api_url
    if factory_api_url:
        proxy_env["FACTORY_TARGET_API_URL"] = factory_api_url
    # Pin the wrapper-validated Copilot token for this proxy instance only.
    # Injected into the subprocess env here (not the parent's os.environ) so it
    # never leaks into shared state. The proxy's CopilotTokenProvider honours
    # GITHUB_COPILOT_API_TOKEN directly, making upstream auth deterministic.
    if copilot_api_token:
        proxy_env["GITHUB_COPILOT_API_TOKEN"] = copilot_api_token
        if openai_api_url:
            proxy_env["GITHUB_COPILOT_API_URL"] = openai_api_url
    if copilot_refresh_oauth_token:
        proxy_env["GITHUB_COPILOT_REFRESH_OAUTH_TOKEN"] = copilot_refresh_oauth_token
    if copilot_api_token_expires_at is not None:
        proxy_env["GITHUB_COPILOT_API_TOKEN_EXPIRES_AT"] = str(copilot_api_token_expires_at)

    # Detach the proxy from the launching console on Windows so an ungraceful
    # close of the owning agent (closing the terminal window, taskkill, or a
    # crash) cannot tree-kill the shared proxy out from under other live
    # clients. Without this the proxy stays in the owner's console + Job
    # object; closing that window terminates the whole tree, bypassing the
    # marker-based reference counting in ``_make_cleanup`` and breaking every
    # other ``headroom wrap`` instance routed through the same port.
    #   CREATE_NO_WINDOW         — give the proxy its OWN, invisible console.
    #                              A separate console means the parent's
    #                              CTRL_CLOSE_EVENT never reaches it, and no
    #                              stray console window pops up. DETACHED_PROCESS
    #                              also isolates the console, but for a console
    #                              subsystem exe (python.exe) it leaves the proxy
    #                              consoleless and Windows surfaces a visible
    #                              console window — closing that window killed
    #                              the proxy, defeating the whole point.
    #   CREATE_NEW_PROCESS_GROUP — isolate from the parent's Ctrl-C
    #   CREATE_BREAKAWAY_FROM_JOB— survive Job kill-on-close (Windows Terminal,
    #                              VS Code integrated terminal, conhost)
    # CREATE_NO_WINDOW / DETACHED_PROCESS / CREATE_NEW_CONSOLE are mutually
    # exclusive — pick exactly one. On POSIX, ``start_new_session`` already
    # detaches via setsid(). ``sys.platform == "win32"`` (not ``os.name ==
    # "nt"``) so mypy narrows the platform and resolves the Windows-only
    # ``subprocess`` constants below.
    _CREATE_BREAKAWAY_FROM_JOB = 0x01000000
    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            subprocess.CREATE_NO_WINDOW
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | _CREATE_BREAKAWAY_FROM_JOB
        )

    popen_kwargs: dict[str, Any] = {
        "stdout": stdio_log_file,
        "stderr": stdio_log_file,
        "env": proxy_env,
        "start_new_session": os.name == "posix",
        "creationflags": creationflags,
    }
    # Close the parent's copy of the stdio log handle on every exit path,
    # including when BOTH spawn attempts raise. The child keeps its own
    # inherited duplicate, so closing here never starves the proxy's logging.
    try:
        try:
            proc = subprocess.Popen(cmd, **popen_kwargs)
        except OSError:
            # The launcher's Job object forbids breakaway. Retry without that flag;
            # CREATE_NO_WINDOW still spares the proxy from console-close events.
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = creationflags & ~_CREATE_BREAKAWAY_FROM_JOB
            proc = subprocess.Popen(cmd, **popen_kwargs)

        # Wait for proxy to be ready.
        # ML components (Kompress, Magika, Tree-sitter) load synchronously before
        # uvicorn binds the port. On slower machines this can take 20-30 seconds.
        for _i in range(timeout_seconds):
            time.sleep(1)
            if _check_proxy(port):
                click.echo(f"  Logs: {log_path}")
                return proc
            # Check if process died
            if proc.poll() is not None:
                excerpt = _proxy_startup_failure_excerpt(stdio_log_path, stdio_log_start)
                raise RuntimeError(
                    f"Proxy exited with code {proc.returncode}: {excerpt}\n"
                    f"  Full log: {stdio_log_path}"
                )

        proc.kill()
        raise RuntimeError(
            f"Proxy failed to start on port {port} within {timeout_seconds} seconds. "
            f"Set {_WRAP_PROXY_TIMEOUT_ENV} to a larger number of seconds for slow startup.\n"
            f"  Full log: {stdio_log_path}"
        )
    finally:
        stdio_log_file.close()


# CLI context tools (rtk, lean-ctx) were removed from Headroom. The selector is
# kept only long enough to fail loudly: it lives in shell profiles, scripts and
# CI jobs, and silently ignoring it would look like Headroom had stopped working.
# See :mod:`headroom.context_tool_cleanup`, which uninstalls what they left behind.
_RETIRED_CONTEXT_TOOL_ENV = "HEADROOM_CONTEXT_TOOL"
_RETIRED_CONTEXT_TOOL_MESSAGE = (
    "CLI context tools (rtk, lean-ctx) have been removed from Headroom: they "
    "rewrote shell commands through a third-party binary Headroom no longer "
    "manages. Drop --context-tool / --no-context-tool and unset "
    f"{_RETIRED_CONTEXT_TOOL_ENV}; `headroom wrap` uninstalls what they left "
    "behind automatically."
)


def _retired_context_tool_callback(ctx: Any, param: Any, value: str | None) -> str | None:
    """Click eager callback: reject any surviving context-tool selection.

    Also checks the env var (the callback runs on every wrap subcommand, flag
    passed or not), so an exported ``HEADROOM_CONTEXT_TOOL`` fails with the same
    message instead of silently doing nothing.
    """
    if value is not None or os.environ.get(_RETIRED_CONTEXT_TOOL_ENV, "").strip():
        raise click.ClickException(_RETIRED_CONTEXT_TOOL_MESSAGE)
    return value


# Applied to every ``wrap`` subcommand. ``expose_value=False`` so no subcommand
# signature carries it; both spellings the flag ever had are accepted and
# rejected with one message.
_retired_context_tool_option = click.option(
    "--context-tool",
    "--no-context-tool",
    default=None,
    is_flag=False,
    flag_value="",
    metavar="TOOL",
    expose_value=False,
    is_eager=True,
    hidden=True,
    callback=_retired_context_tool_callback,
    help="Removed: CLI context tools (rtk, lean-ctx) are no longer supported.",
)


def _should_purge_context_tools(ctx: click.Context) -> bool:
    """Whether this invocation should run the retired-context-tool cleanup.

    Two exemptions, both about not doing filesystem surgery from a command the
    caller expects to be inert:

    * ``wrap selfheal`` — runs from a SessionStart hook on every new
      conversation, where rewriting ``~/.claude.json`` would race Claude Code's
      own writer for no benefit.
    * any ``--help`` invocation — help must stay read-only. Click resolves a
      subcommand's help *after* this group callback, so it cannot be detected
      from ``ctx``; scanning argv is blunt but correct, and a false positive only
      defers the cleanup to the next real run.
    """
    if ctx.invoked_subcommand == "selfheal":
        return False
    return not any(arg in ("--help", "-h") for arg in sys.argv[1:])


def _report_context_tool_purge() -> None:
    """Uninstall leftover rtk / lean-ctx state, reporting anything removed.

    Removing the integration code cannot help a machine that already ran the old
    default: the Claude ``PreToolUse`` hook, the vendored binaries and the
    injected hint-file guidance are all durable on disk. Running this once per
    ``wrap`` / ``unwrap`` invocation is what actually makes the tools go away.
    Silent when there is nothing to do — the common case once the machine-global
    half is stamped done, though the project- and config-directory-scoped half
    still runs every launch — and never fatal: a cleanup failure must not block
    launching the tool.

    Reports on **stderr**: some subcommands (``wrap/unwrap openclaw
    --prepare-only``) emit machine-readable JSON on stdout as their entire
    contract, and a human cleanup line prepended to it breaks every
    ``json.loads(stdout)`` consumer on the one run that has something to remove.
    """
    from headroom.context_tool_cleanup import purge_context_tool_artifacts

    try:
        removed = purge_context_tool_artifacts()
    except Exception as exc:  # pragma: no cover - defensive, cleanup is best-effort
        click.echo(f"Warning: could not finish removing retired CLI context tools: {exc}", err=True)
        return
    for line in removed:
        click.echo(f"Retired CLI context tool cleanup: {line}", err=True)


def _serena_instructions_opt_in() -> bool:
    """Whether Serena instruction injection into the agent's hint file is enabled.

    Injecting "prefer Serena symbol tools" guidance rewrites the user's
    ``CLAUDE.md``/``AGENTS.md``, so it is opt-in (off by default): turn it on
    with ``--serena-instructions`` (which sets ``HEADROOM_SERENA_INSTRUCTIONS=1``)
    or by exporting ``HEADROOM_SERENA_INSTRUCTIONS=1``. Serena's ``.serena/``-only
    setup (language scoping, pre-indexing) stays on by default regardless.
    """
    return os.environ.get("HEADROOM_SERENA_INSTRUCTIONS", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _serena_instructions_flag_callback(ctx: Any, param: Any, value: bool) -> bool:
    """Click eager callback: ``--serena-instructions`` sets
    HEADROOM_SERENA_INSTRUCTIONS so the central gate
    (:func:`_serena_instructions_opt_in`) sees the opt-in without threading a
    param through every wrap subcommand."""
    if value:
        os.environ["HEADROOM_SERENA_INSTRUCTIONS"] = "1"
    return value


# Shared opt-in flag for Serena instruction injection, applied to the wrap
# subcommands that set up Serena. ``expose_value=False`` so no subcommand
# signature changes; it works purely through HEADROOM_SERENA_INSTRUCTIONS. Same
# approach as _code_memory_option below — set via the callback with NO ``envvar=`` so the
# settings_store drift guard doesn't flag it.
_serena_instructions_option = click.option(
    "--serena-instructions",
    is_flag=True,
    default=False,
    expose_value=False,
    is_eager=True,
    callback=_serena_instructions_flag_callback,
    help="Inject 'prefer Serena symbol tools' guidance into the agent's hint file (opt-in; off by default).",
)


# --- Code-memory MCP selection ------------------------------------------------
# No code-memory MCP is registered by default; opt into Serena with --code-memory serena.
# Selection flows through HEADROOM_CODE_MEMORY (set by the eager --code-memory
# callback) so it works the same on every agent without threading a param
# through each subcommand — the same approach as _serena_instructions_option above.
_CODE_MEMORY_ENV = "HEADROOM_CODE_MEMORY"
_CODE_MEMORY_SERENA = "serena"
_CODE_MEMORY_NONE = "none"
_VALID_CODE_MEMORY = {_CODE_MEMORY_SERENA, _CODE_MEMORY_NONE}


def _resolve_code_memory(kwargs: dict[str, Any]) -> str:
    """Resolve which code-memory MCP to register.

    Precedence: the explicit selector (``--code-memory`` / ``HEADROOM_CODE_MEMORY``)
    wins; otherwise the deprecated ``--serena`` / ``--no-serena`` flags map into
    it; otherwise the default is ``none``. Serena adds ~6K tokens of tool
    definitions to every request where tools are not deferred, plus launch-time
    indexing, so it is opt-in. The retired ``tokensave`` option is accepted
    gracefully: an explicit ``tokensave`` selector resolves to Serena.
    """
    env = os.environ.get(_CODE_MEMORY_ENV, "").strip().lower()
    if env == "tokensave":
        click.echo("  Note: the tokensave code-memory option was retired — using Serena instead.")
        return _CODE_MEMORY_SERENA
    if env:
        if env not in _VALID_CODE_MEMORY:
            raise click.ClickException(
                f"{_CODE_MEMORY_ENV} must be one of: {', '.join(sorted(_VALID_CODE_MEMORY))}"
            )
        return env
    if kwargs.get("serena") and not kwargs.get("no_serena"):
        return _CODE_MEMORY_SERENA
    return _CODE_MEMORY_NONE


def _code_memory_flag_callback(ctx: Any, param: Any, value: str | None) -> str | None:
    """Click eager callback: ``--code-memory X`` sets HEADROOM_CODE_MEMORY so the
    central resolver (:func:`_resolve_code_memory`) sees the choice without
    threading a param through every wrap subcommand."""
    if value:
        os.environ[_CODE_MEMORY_ENV] = value
    return value


# Shared selector applied to code-memory-capable subcommands (claude/codex/grok/opencode).
# ``expose_value=False`` so no subcommand signature changes; it flows purely
# through HEADROOM_CODE_MEMORY.
_code_memory_option = click.option(
    "--code-memory",
    type=click.Choice([_CODE_MEMORY_SERENA, _CODE_MEMORY_NONE]),
    default=None,
    expose_value=False,
    is_eager=True,
    callback=_code_memory_flag_callback,
    help=(
        "Code-memory MCP to register: 'none' (default) or 'serena'. "
        "Also set by HEADROOM_CODE_MEMORY. Replaces --serena/--no-serena."
    ),
)


# --- Code-memory MCP scope (Claude Code only) --------------------------------
# Where the code-memory MCP entry is written. Claude Code is the only agent we
# wrap that has scopes: 'project' keeps the entry in ``projects[<cwd>]`` of
# ~/.claude.json, 'user' puts it in the machine-wide map. Project is the default
# because a code-memory server that fails to start at user scope degrades every
# Claude Code session on the machine, including projects Headroom never touched
# (#2787). Flows through an env var for the same reason as _code_memory_option.
_CODE_MEMORY_SCOPE_ENV = "HEADROOM_CODE_MEMORY_SCOPE"
_CODE_MEMORY_SCOPE_PROJECT = "project"
_CODE_MEMORY_SCOPE_USER = "user"
_VALID_CODE_MEMORY_SCOPES = {_CODE_MEMORY_SCOPE_PROJECT, _CODE_MEMORY_SCOPE_USER}


def _resolve_code_memory_scope() -> str:
    """Resolve the requested code-memory scope ('project' by default)."""
    env = os.environ.get(_CODE_MEMORY_SCOPE_ENV, "").strip().lower()
    if env:
        if env not in _VALID_CODE_MEMORY_SCOPES:
            raise click.ClickException(
                f"{_CODE_MEMORY_SCOPE_ENV} must be one of: "
                f"{', '.join(sorted(_VALID_CODE_MEMORY_SCOPES))}"
            )
        return env
    return _CODE_MEMORY_SCOPE_PROJECT


def _claude_code_memory_scope() -> str:
    """Translate the requested scope into Claude Code's own scope name."""
    from headroom.mcp_registry.claude import SCOPE_LOCAL, SCOPE_USER

    if _resolve_code_memory_scope() == _CODE_MEMORY_SCOPE_USER:
        return SCOPE_USER
    return SCOPE_LOCAL


def _code_memory_scope_flag_callback(ctx: Any, param: Any, value: str | None) -> str | None:
    """Click eager callback: mirror ``--code-memory-scope`` into the env var the
    resolver reads, so no subcommand signature changes."""
    if value:
        os.environ[_CODE_MEMORY_SCOPE_ENV] = value
    return value


_code_memory_scope_option = click.option(
    "--code-memory-scope",
    type=click.Choice([_CODE_MEMORY_SCOPE_PROJECT, _CODE_MEMORY_SCOPE_USER]),
    default=None,
    expose_value=False,
    is_eager=True,
    callback=_code_memory_scope_flag_callback,
    help=(
        "Where to register the code-memory MCP: 'project' (default, this "
        "directory only) or 'user' (every Claude Code session on the machine). "
        "Also set by HEADROOM_CODE_MEMORY_SCOPE."
    ),
)


def _legacy_code_memory_options(command: Any) -> Any:
    """Hidden pre-``--code-memory`` flags, still accepted by claude/codex/grok."""
    for decorator in (
        click.option(
            "--no-serena",
            is_flag=True,
            hidden=True,
            help="Deprecated: use --code-memory none. Register no code-memory MCP.",
        ),
        click.option(
            "--serena",
            is_flag=True,
            hidden=True,
            help="Deprecated: use --code-memory serena. Force the Serena MCP compressor on.",
        ),
        click.option(
            "--no-tokensave",
            is_flag=True,
            hidden=True,
            help="Deprecated and ignored: tokensave was retired.",
        ),
    ):
        command = decorator(command)
    return command


def _require_binary(*names: str, install_hint: str) -> str:
    """Return the first of ``names`` on PATH, or fail with how to install it.

    Uses :func:`which_outside_cwd` so a same-named file in the project being
    worked on (or a relative PATH entry) is never launched as the agent CLI.
    """
    for name in names:
        found = which_outside_cwd(name)
        if found:
            return str(found)
    shown = f"'{names[0]}'" + "".join(f" (or '{name}')" for name in names[1:])
    raise click.ClickException(f"{shown} not found in PATH.\n{install_hint}")


# Hook-command markers Headroom manages in Claude settings.json. unwrap drops
# any hook entry whose command contains one of these. (Retired rtk / lean-ctx
# hooks are removed separately, by
# headroom.context_tool_cleanup.purge_context_tool_artifacts.)
_HEADROOM_HOOK_MARKERS = ("headroom-init-claude",)

# Env vars Headroom's init injects into Claude settings.json; unwrap removes
# them only when the value matches what init writes. ENABLE_TOOL_SEARCH keeps
# Claude Code's tool deferral on behind the proxy (GH #746).
_HEADROOM_ENV_KEYS = ("ANTHROPIC_BASE_URL", "ENABLE_TOOL_SEARCH")
_LOCAL_PROXY_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_PROXY_PORT = 8787

# Stable marker embedded in the SessionStart self-heal hook that ``wrap claude``
# installs (issue #2221). Lets that hook be found (idempotent install) and
# removed (unwrap) by its command string.
_WRAP_SELFHEAL_HOOK_MARKER = "headroom-wrap-selfheal"


def _claude_init_hook_command(payload: dict[str, Any]) -> str | None:
    """Return the first Headroom init hook command in ``payload``, if any."""
    hooks = payload.get("hooks")
    if not isinstance(hooks, dict):
        return None
    for entries in hooks.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            items = entry.get("hooks")
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                command = str(item.get("command", ""))
                if any(marker in command.lower() for marker in _HEADROOM_HOOK_MARKERS):
                    return command
    return None


def _recorded_claude_init_port(settings_path: Path | None = None) -> int | None:
    """Return the proxy port a recorded Headroom init route points at, if any."""
    import urllib.parse

    path = settings_path or claude_user_settings_path()
    try:
        payload = json.loads(_read_text(path))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or _claude_init_hook_command(payload) is None:
        return None
    env = payload.get("env")
    url = env.get("ANTHROPIC_BASE_URL") if isinstance(env, dict) else None
    if not isinstance(url, str):
        return None
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or (parsed.hostname or "") != "127.0.0.1"
        or port is None
        or parsed.path
        or parsed.query
        or parsed.fragment
        or parsed.username
        or parsed.password
    ):
        return None
    return port


def _pending_claude_route_port() -> int | None:
    """Port of a deferred (pending-confirmation) route still present in user settings."""
    from headroom.cli.init import (
        _GLOBAL_PROFILE,
        _LEGACY_ROUTING_PENDING,
        _claude_proxy_url,
        _claude_routing_evidence,
        _claude_routing_records,
    )
    from headroom.cli.port_discovery import loopback_port

    path = claude_user_settings_path()
    payload = _read_settings_dict(path)
    if payload is None:
        return None
    env = payload.get("env")
    url = env.get("ANTHROPIC_BASE_URL") if isinstance(env, dict) else None
    if not isinstance(url, str):
        return None
    records = _claude_routing_records(_GLOBAL_PROFILE)
    kind, recorded = _claude_routing_evidence(records, path)
    if kind != "canonical" or not recorded or not recorded.startswith(_LEGACY_ROUTING_PENDING):
        return None
    deferred = recorded[len(_LEGACY_ROUTING_PENDING) :]
    port = loopback_port(deferred)
    if deferred != url or port is None or deferred != _claude_proxy_url(port):
        return None
    return port


def _strip_claude_managed_payload(
    payload: dict[str, Any], *, env_keys: tuple[str, ...] = _HEADROOM_ENV_KEYS
) -> bool:
    """Remove Headroom-managed hooks and *env_keys* from a Claude settings payload."""
    changed = False

    hooks = payload.get("hooks")
    if isinstance(hooks, dict):
        for event, entries in list(hooks.items()):
            if not isinstance(entries, list):
                continue
            retained_entries: list[Any] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    retained_entries.append(entry)
                    continue
                hook_items = entry.get("hooks")
                if not isinstance(hook_items, list):
                    retained_entries.append(entry)
                    continue
                retained_hooks = [
                    item
                    for item in hook_items
                    if not (
                        isinstance(item, dict)
                        and any(
                            marker in str(item.get("command", "")).lower()
                            for marker in _HEADROOM_HOOK_MARKERS
                        )
                    )
                ]
                if len(retained_hooks) != len(hook_items):
                    changed = True
                if retained_hooks:
                    retained_entries.append({**entry, "hooks": retained_hooks})
                elif len(retained_hooks) == len(hook_items):
                    retained_entries.append(entry)
                else:
                    changed = True
            if retained_entries:
                hooks[event] = retained_entries
            else:
                del hooks[event]
                changed = True

        if hooks:
            payload["hooks"] = hooks
        else:
            payload.pop("hooks", None)

    # Remove the proxy-routing env that init/wrap injected, even when no hooks
    # remain (the early-return bug skipped this). List-comp, not any(), so every
    # key is popped (no short-circuit).
    env = payload.get("env")
    if isinstance(env, dict):
        removed_keys = [k for k in env_keys if env.pop(k, None) is not None]
        if removed_keys:
            changed = True
            if env:
                payload["env"] = env
            else:
                payload.pop("env", None)
    return changed


def _payload_has_claude_init_hook(payload: Mapping[str, Any]) -> bool:
    hooks = payload.get("hooks")
    if not isinstance(hooks, dict):
        return False
    for entries in hooks.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            items = entry.get("hooks")
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and any(
                    marker in str(item.get("command", "")).lower()
                    for marker in _HEADROOM_HOOK_MARKERS
                ):
                    return True
    return False


def _claude_route_record_items(
    settings_path: Path, records: Mapping[str, str | None]
) -> list[tuple[str, str | None]]:
    """``(key, value)`` entries naming *settings_path* (alias-safe)."""
    from headroom.cli.init import _claude_routing_key

    target = _claude_routing_key(settings_path)
    return [
        (key, value)
        for key, value in records.items()
        if key == target or os.path.realpath(key) == target
    ]


def _claude_user_route_records(settings_path: Path, base_url: str) -> list[Path]:
    """Paths under which global init recorded writing *base_url* to this same file."""
    from headroom.cli.init import _GLOBAL_PROFILE, _claude_routing_records

    records = _claude_routing_records(_GLOBAL_PROFILE) or {}
    return [
        Path(key)
        for key, url in _claude_route_record_items(settings_path, records)
        if url == base_url
    ]


def _headroom_owns_claude_user_route(
    settings_path: Path, base_url: str, port: int, *, hookless_port_fallback: bool = True
) -> bool:
    """Whether init or a provider-scope install wrote *base_url* to user settings.

    Only an unambiguous canonical record (or verified manifest/provider install)
    grants automatic removal; conflicting or alias-only legacy records do not.
    """
    from headroom.cli.init import (
        _GLOBAL_PROFILE,
        _claude_proxy_url,
        _claude_routing_evidence,
        _claude_routing_records,
        _load_manifest_quietly,
    )
    from headroom.install.state import list_manifests

    records = _claude_routing_records(_GLOBAL_PROFILE)
    kind, recorded = _claude_routing_evidence(records, settings_path)
    if kind == "canonical" and recorded == base_url:
        return True
    if kind == "conflict":
        return False
    for manifest in list_manifests():
        tool_env = manifest.tool_envs.get("claude")
        written = tool_env.get("ANTHROPIC_BASE_URL") if isinstance(tool_env, dict) else None
        if written == base_url and _manifest_owns_claude_settings(manifest, settings_path):
            return True
    if records is not None or not hookless_port_fallback or kind != "none":
        return False
    init_manifest = _load_manifest_quietly(_GLOBAL_PROFILE)
    ports = {port} if init_manifest is None else {port, init_manifest.port}
    return base_url in {_claude_proxy_url(known) for known in ports}


def _recorded_claude_tool_search_owned(settings_path: Path, env: Mapping[str, Any]) -> bool:
    """Whether init's explicit ``owned_env`` record claims this ``ENABLE_TOOL_SEARCH``."""
    from headroom.cli.init import _read_claude_init_owned_env

    current = env.get(_TOOL_SEARCH_ENV)
    return (
        isinstance(current, str)
        and _read_claude_init_owned_env(settings_path).get(_TOOL_SEARCH_ENV) == current
    )


def _owns_claude_tool_search_value(settings_path: Path, env: Mapping[str, Any]) -> bool:
    """Whether unwrap may remove ``ENABLE_TOOL_SEARCH`` beside an owned route."""
    from headroom.cli.init import _GLOBAL_PROFILE, _claude_routing_records

    if _recorded_claude_tool_search_owned(settings_path, env):
        return True
    if _claude_routing_records(_GLOBAL_PROFILE) is not None:
        return False
    current = env.get(_TOOL_SEARCH_ENV)
    if not isinstance(current, str):
        return False
    expected = (
        _TOOL_SEARCH_FOUNDRY_DEFAULT
        if os.environ.get("CLAUDE_CODE_USE_FOUNDRY")
        else _TOOL_SEARCH_DEFAULT
    )
    return current.strip() == expected


def _confirm_legacy_claude_route(url: str, path: Path, payload: Mapping[str, Any]) -> bool | None:
    """Confirm removal of a pre-record loopback route; ``None`` if not eligible."""
    from headroom.cli.init import (
        _GLOBAL_PROFILE,
        _LEGACY_ROUTING_PENDING,
        _claude_proxy_url,
        _claude_routing_records,
        _legacy_routing_removal_confirmed,
    )
    from headroom.cli.port_discovery import loopback_port

    port = loopback_port(url)
    if port is None or url != _claude_proxy_url(port):
        return None
    records = _claude_routing_records(_GLOBAL_PROFILE)
    pending_match = False
    if records is not None:
        from headroom.cli.init import _claude_routing_evidence

        kind, recorded = _claude_routing_evidence(records, path)
        if kind == "canonical":
            pending_match = bool(
                recorded
                and recorded.startswith(_LEGACY_ROUTING_PENDING)
                and recorded.removeprefix(_LEGACY_ROUTING_PENDING) == url
            )
            if not pending_match:
                return None
        elif kind == "alias_only":
            pending_match = recorded == url
            if not pending_match:
                return None
        elif kind == "conflict":
            return None
    if not pending_match and not _payload_has_claude_init_hook(payload):
        return None
    if not sys.stdin or not sys.stdin.isatty():
        return False
    return _legacy_routing_removal_confirmed(url, path)


def _read_settings_dict(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(_read_text(path))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _remove_claude_managed_hooks(
    settings_path: Path | None = None, *, port: int = 8787, allow_port_fallback: bool = True
) -> bool:
    """Remove Headroom-managed entries from Claude settings.json.

    Reverses what ``headroom init claude`` adds:
      * PreToolUse / SessionStart hooks whose command contains a Headroom marker
        (``headroom-init-claude``), and
      * the ``ANTHROPIC_BASE_URL`` proxy-routing env var, if Headroom wrote it.
    Unrelated settings and user-authored hooks are left untouched. A base URL
    Headroom did not write is kept and reported.
    """
    from headroom.cli.init import (
        _GLOBAL_PROFILE,
        _url_origin,
        _write_claude_init_owned_env,
    )

    path = settings_path or claude_user_settings_path()
    root = _project_state_root(path) if settings_path is not None else None
    if root is not None:
        try:
            fsutil.check_write_path(path, root=root)
        except OSError:
            return False
    if not path.exists():
        return False

    payload = _read_settings_dict(path)
    if payload is None:
        return False

    env = payload.get("env")
    env_map = env if isinstance(env, dict) else {}
    current_url = env_map.get("ANTHROPIC_BASE_URL")
    # Ownership must not be checked against a port guessed from the current URL
    # itself: only consult the selected/saved proxy port and the init manifest.
    owns_route = isinstance(current_url, str) and _headroom_owns_claude_user_route(
        path, current_url, port, hookless_port_fallback=allow_port_fallback
    )
    remove_url = owns_route
    legacy_offer: bool | None = None
    if not owns_route and isinstance(current_url, str):
        offered_url = current_url
        legacy_offer = _confirm_legacy_claude_route(current_url, path, payload)
        if legacy_offer is False:
            # Persist deferred URL so an interactive rerun can offer it.
            from headroom.cli.init import _LEGACY_ROUTING_PENDING, _record_claude_routing

            try:
                _record_claude_routing(
                    _GLOBAL_PROFILE, path, f"{_LEGACY_ROUTING_PENDING}{offered_url}"
                )
            except OSError as exc:
                click.echo(
                    f"  Could not record the deferred Claude route for {path}: {exc}", err=True
                )
        if legacy_offer is not None:
            # Reload after prompting so concurrent edits survive.
            fresh = _read_settings_dict(path)
            if fresh is None:
                return False
            payload = fresh
            env_map = payload.get("env") if isinstance(payload.get("env"), dict) else {}
            current_url = env_map.get("ANTHROPIC_BASE_URL")
            remove_url = legacy_offer is True and current_url == offered_url

    # URL confirmation removes only the URL; tool search needs its own record.
    remove_tool_search = (
        _owns_claude_tool_search_value(path, env_map)
        if remove_url and legacy_offer is None
        else _recorded_claude_tool_search_owned(path, env_map)
    )
    env_keys = tuple(
        (["ANTHROPIC_BASE_URL"] if remove_url else [])
        + ([_TOOL_SEARCH_ENV] if remove_tool_search else [])
    )

    if not remove_url and current_url:
        legacy_hint = (
            " If this is an earlier Headroom route, rerun `headroom unwrap claude` "
            "in an interactive terminal to confirm removal."
            if legacy_offer is False
            else ""
        )
        click.echo(
            f"  Kept ANTHROPIC_BASE_URL={_url_origin(str(current_url))} in {path}: "
            "`headroom init` and `headroom install` have no record of writing it. "
            "If `headroom wrap vscode-claude` set it, run `headroom unwrap vscode-claude`, "
            f"then `headroom unwrap claude` again.{legacy_hint}"
        )

    if isinstance(env_map.get(_TOOL_SEARCH_ENV), str) and not remove_tool_search:
        click.echo(
            f"  Kept unrecorded {_TOOL_SEARCH_ENV}={env_map.get(_TOOL_SEARCH_ENV)} in {path}. "
            "If an earlier Headroom setup wrote it (e.g. Foundry's false), "
            "rerun with `--reset-tool-search` to remove it."
        )
    if not _strip_claude_managed_payload(payload, env_keys=env_keys):
        return False

    _write_text(path, json.dumps(payload, indent=2) + "\n", root=root)
    if remove_url:
        _write_claude_init_owned_env(path, {})
        # Retire only records of the route just removed.
        from headroom.cli.init import _LEGACY_ROUTING_PENDING, _claude_routing_records

        records = _claude_routing_records(_GLOBAL_PROFILE) or {}
        pending_url = f"{_LEGACY_ROUTING_PENDING}{current_url}"
        for key, recorded in _claude_route_record_items(path, records):
            if recorded and recorded in (current_url, pending_url):
                _retire_claude_routing_record(Path(key), _GLOBAL_PROFILE)
    return True


def _reset_unrecorded_claude_tool_search() -> None:
    """Clear ``ENABLE_TOOL_SEARCH`` in user settings after provider rollback."""
    path = claude_user_settings_path()
    payload = _read_settings_dict(path)
    if payload is None:
        return
    env = payload.get("env")
    if not isinstance(env, dict) or _TOOL_SEARCH_ENV not in env:
        return
    env.pop(_TOOL_SEARCH_ENV)
    if env:
        payload["env"] = env
    else:
        payload.pop("env", None)
    _write_text(path, json.dumps(payload, indent=2) + "\n", root=None)


def _manifest_owns_claude_settings(manifest: Any, settings_path: Path) -> bool:
    """Whether *manifest* is evidenced as owning *settings_path*'s Claude route.

    Port and Claude target alone are not ownership: another project's same-port
    deployment must not justify deleting this project's route. Accept a
    deployment whose local-init profile hashes this project root, or one whose
    recorded mutations include this exact settings file.
    """
    if not _manifest_targets_claude(manifest):
        return False
    try:
        resolved_settings = settings_path.resolve()
    except OSError:
        resolved_settings = settings_path
    mutations = getattr(manifest, "mutations", None)
    if isinstance(mutations, list):
        for mutation in mutations:
            raw_path = getattr(mutation, "path", None)
            if not isinstance(raw_path, str) or not raw_path:
                continue
            try:
                if Path(raw_path).expanduser().resolve() == resolved_settings:
                    return True
            except (OSError, RuntimeError):
                continue
    root = settings_path.parent.parent if settings_path.parent.name == ".claude" else Path.cwd()
    try:
        from headroom.cli.init import _local_profile

        local_profile = _local_profile(root)
    except Exception:  # noqa: BLE001 - odd cwd names must not crash unwrap
        return False
    return getattr(manifest, "profile", None) == local_profile


def _claude_init_disowns_route(settings_path: Path, base_url: str) -> bool:
    """Whether init's routing records say *base_url* here is not init's (#4950).

    ``init claude --no-routing`` installs the hooks without a route, so hooks
    alone no longer prove ownership. A profile without records predates them.
    """
    from headroom.cli.init import _claude_routing_records, _local_profile

    records = _claude_routing_records(_local_profile(settings_path.parent.parent))
    return records is not None and records.get(str(settings_path)) != base_url


def _claude_project_managed_route(settings_path: Path, port: int) -> str | None:
    """Expected base URL when project settings are managed for ``port``.

    Recognizes ``headroom init --port N claude`` (local scope) and a matching
    Claude-targeted deployment manifest linked to this project or settings
    file. The current URL must still equal the expected route for that port;
    an arbitrary user-configured loopback gateway is never treated as managed
    merely because its port matches the CLI arg.
    """
    if _wrap_state_unsafe_path(settings_path) is not None or not settings_path.exists():
        return None
    try:
        payload = json.loads(_read_text(settings_path))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    env = payload.get("env")
    if not isinstance(env, dict):
        return None
    expected = f"http://127.0.0.1:{port}"
    if env.get("ANTHROPIC_BASE_URL") != expected:
        return None
    if _claude_init_disowns_route(settings_path, expected):
        return None
    if _payload_has_claude_init_hook(payload):
        return expected
    manifest = _find_persistent_manifest(port)
    if manifest is not None and _manifest_owns_claude_settings(manifest, settings_path):
        return expected
    return None


def _claude_managed_env_keys(settings_path: Path, env: Mapping[str, Any]) -> tuple[str, ...]:
    """Env keys Headroom may remove from *settings_path*'s project settings.

    ANTHROPIC_BASE_URL is init's route. ENABLE_TOOL_SEARCH is removed only when
    init recorded inserting it and the current value still matches that record;
    a pre-existing or later user preference is preserved.
    """
    keys = ["ANTHROPIC_BASE_URL"]
    if _recorded_claude_tool_search_owned(settings_path, env):
        keys.append(_TOOL_SEARCH_ENV)
    return tuple(keys)


def _retire_claude_routing_record(settings_path: Path, profile: str) -> None:
    from headroom.cli.init import _claude_routing_records, _record_claude_routing

    if _claude_routing_records(profile) is None:
        return
    try:
        _record_claude_routing(profile, settings_path, None)
    except OSError as exc:
        click.echo(
            f"  Could not retire the Claude routing record for {settings_path}: {exc}", err=True
        )


def _remove_claude_project_init_config(settings_path: Path, managed_route: str | None) -> bool:
    """Remove local-scope init hooks and the env init owns.

    A route that is neither *managed_route* nor disowned by init's records
    belongs to another deployment, so nothing is removed. A disowned route is
    the user's: it stays, and only the hook-only setup beside it goes.
    """
    from headroom.cli.init import _local_profile, _write_claude_init_owned_env

    if not _guard_wrap_state(settings_path):
        return False
    with _wrap_settings_lock(settings_path):
        if _wrap_state_unsafe_path(settings_path) is not None:
            return False
        if not settings_path.exists():
            return False
        try:
            payload = json.loads(_read_text(settings_path))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        env = payload.get("env")
        env_map = env if isinstance(env, dict) else {}
        current_url = env_map.get("ANTHROPIC_BASE_URL")
        env_keys = _claude_managed_env_keys(settings_path, env_map)
        keep_route = current_url is not None and _claude_init_disowns_route(
            settings_path, current_url
        )
        if current_url is None or keep_route:
            if not _payload_has_claude_init_hook(payload):
                return False
            env_keys = tuple(key for key in env_keys if key != "ANTHROPIC_BASE_URL")
        elif current_url != managed_route:
            return False
        if not _strip_claude_managed_payload(payload, env_keys=env_keys):
            return False
        _write_wrap_state(settings_path, json.dumps(payload, indent=2) + "\n")
        _write_claude_init_owned_env(settings_path, {})
        if not keep_route:
            _retire_claude_routing_record(
                settings_path, _local_profile(settings_path.parent.parent)
            )
        return True


def _foundry_upstream_url(resource: str) -> str:
    """Derive the Azure AI Foundry endpoint URL from a resource name.

    When CLAUDE_CODE_USE_FOUNDRY=1 is set, Claude Code routes requests to the
    Azure AI Services endpoint it constructs from ANTHROPIC_FOUNDRY_RESOURCE.
    If ANTHROPIC_FOUNDRY_BASE_URL is not already set in the environment,
    we derive it here so the proxy knows where to forward compressed requests.

    Azure AI Foundry (AI Services) hosts the Anthropic-format Claude API at:
      https://{resource}.services.ai.azure.com/anthropic
    This matches the URL Claude Code constructs internally from ANTHROPIC_FOUNDRY_RESOURCE,
    and what ANTHROPIC_FOUNDRY_BASE_URL must point to for the Anthropic SDK to reach Claude.
    """
    return f"https://{resource.strip()}.services.ai.azure.com/anthropic"


def _foundry_proxy_url(proxy_url: str) -> str:
    """Return the local proxy URL that Claude Code should use in Foundry mode.

    ANTHROPIC_FOUNDRY_BASE_URL is the full base URL the Anthropic SDK appends
    /v1/messages to, so it must include the /anthropic path component to match
    the Azure AI Foundry endpoint structure.  _claude_proxy_base_url() returns
    the bare http://127.0.0.1:<port> — this helper appends /anthropic so the
    proxy URL Claude Code receives mirrors the real Foundry URL shape.
    """
    return proxy_url.rstrip("/") + "/anthropic"


def _claude_project_settings_enabled(project_settings: bool) -> bool:
    """Return whether wrap claude should write project-local Claude settings."""
    env_enabled = _env_bool_value(os.environ.get(_CLAUDE_PROJECT_SETTINGS_ENV, ""))
    return project_settings or env_enabled


def _claude_project_settings_skip_reason() -> str:
    return f"use --project-settings or {_CLAUDE_PROJECT_SETTINGS_ENV}=1 to persist proxy routing"


def _vertex_target_api_url_from_claude_env(proxy_url: str) -> str | None:
    """Return the Vertex upstream that the proxy should use for Claude Code."""
    explicit_target = os.environ.get("VERTEX_TARGET_API_URL", "").strip()
    if explicit_target:
        return (
            None
            if _normalize_proxy_api_url(explicit_target) == _normalize_proxy_api_url(proxy_url)
            else explicit_target
        )

    vertex_url = os.environ.get("ANTHROPIC_VERTEX_BASE_URL", "").strip()
    if not vertex_url:
        return None

    from headroom.providers.registry import DEFAULT_VERTEX_API_URL

    normalized_vertex_url = _normalize_proxy_api_url(vertex_url)
    if normalized_vertex_url == _normalize_proxy_api_url(DEFAULT_VERTEX_API_URL):
        return None
    if normalized_vertex_url == _normalize_proxy_api_url(proxy_url):
        return None
    return vertex_url


def _claude_wrap_base_url_env_key(*, foundry_mode: bool = False, vertex_mode: bool = False) -> str:
    if vertex_mode:
        return "ANTHROPIC_VERTEX_BASE_URL"
    if foundry_mode:
        return "ANTHROPIC_FOUNDRY_BASE_URL"
    return "ANTHROPIC_BASE_URL"


def _wrap_marker_path(settings_path: Path) -> Path:
    """Sidecar marker path for a given settings.local.json path.

    Kept out of settings.local.json itself so Headroom's own bookkeeping never
    shows up as a stray key inside a file Claude Code's config loader parses.
    """
    return settings_path.parent / ".headroom_wrap_marker.json"


def _wrap_owners_path(settings_path: Path) -> Path:
    """Sidecar recording which live wrap sessions own each settings env key.

    Separate from ``.headroom_wrap_marker.json`` on purpose: that marker
    describes a single writer and is consumed by doctor, unwrap and the
    staleness checks. Concurrency ownership is additive state, so it lives in
    its own file rather than changing a shape those readers depend on.
    """
    return settings_path.parent / ".headroom_wrap_owners.json"


def _wrap_settings_lock_path(settings_path: Path) -> Path:
    return settings_path.parent / ".headroom_wrap_settings.lock"


def _is_symlink_no_follow(path: Path) -> bool:
    """True if *path* itself is a symlink, checked with lstat and never followed."""
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode)
    except OSError:
        return False


def _wrap_state_unsafe_path(settings_path: Path) -> Path | None:
    """Return the first symlinked component of project-local wrap state, if any.

    ``.claude/`` lives in a repository, so any of wrap's project-local files
    being a symlink is repo-controlled provenance or a way to redirect a
    settings rewrite outside the project (G2-1). Refuse every one of them, plus
    a symlinked ``.claude`` directory itself, before reading or writing.
    """
    from headroom.cli.init import _claude_init_state_path

    candidates = (
        settings_path.parent,
        settings_path,
        _wrap_marker_path(settings_path),
        _wrap_owners_path(settings_path),
        _wrap_settings_lock_path(settings_path),
        _claude_init_state_path(settings_path),
    )
    for candidate in candidates:
        if _is_symlink_no_follow(candidate):
            return candidate
    return None


def _make_wrap_state_dir(settings_path: Path) -> None:
    """Create the settings directory, never through a symlink inside a project."""
    root = _project_state_root(settings_path)
    if root is None:
        settings_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        fsutil.makedirs_confined(settings_path.parent, root=root)


def _write_wrap_state(path: Path, content: str) -> None:
    """Write a project wrap-state file (settings, marker or owners), confined to its project."""
    _write_text(path, content, root=_project_state_root(path))


def _warn_unsafe_wrap_state(offending: Path) -> None:
    click.echo(
        f"headroom: skipping project Claude settings: {offending} is a symlink; "
        "refusing to follow symlinks for project wrap state.",
        err=True,
    )


def _guard_wrap_state(settings_path: Path) -> bool:
    """Warn and return False when any project-local wrap state path is a symlink."""
    unsafe = _wrap_state_unsafe_path(settings_path)
    if unsafe is not None:
        _warn_unsafe_wrap_state(unsafe)
        return False
    return True


_WRAP_STATE_KEY_FILE = "wrap_state.key"
_WRAP_STATE_KEY_HEX_LEN = 64
_CLAUDE_WRAP_URL_KEYS = frozenset(
    {"ANTHROPIC_BASE_URL", "ANTHROPIC_FOUNDRY_BASE_URL", "ANTHROPIC_VERTEX_BASE_URL"}
)


def _wrap_state_key_path() -> Path:
    from headroom.paths import workspace_dir

    return workspace_dir() / _WRAP_STATE_KEY_FILE


_WRAP_STATE_SIG_RE = re.compile(r"^[0-9a-f]{64}$")


def _wrap_state_key_stat_trusted(st: os.stat_result, path: Path) -> bool:
    if not stat.S_ISREG(st.st_mode):
        return False
    if os.name == "posix" and fileperms.OWNER_ONLY_SUPPORTED:
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            return False
        return True
    return fileperms.verify_owner_only(path)


def _read_wrap_state_key_file() -> bytes | None:
    path = _wrap_state_key_path()
    try:
        if not _wrap_state_key_stat_trusted(os.lstat(path), path):
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not _wrap_state_key_stat_trusted(os.fstat(fd), path):
            return None
        raw = os.read(fd, _WRAP_STATE_KEY_HEX_LEN + 2)
    except OSError:
        return None
    finally:
        os.close(fd)
    try:
        text = raw.decode("ascii").strip()
    except UnicodeDecodeError:
        return None
    if len(text) != _WRAP_STATE_KEY_HEX_LEN or not all(char in "0123456789abcdef" for char in text):
        return None
    try:
        return bytes.fromhex(text)
    except ValueError:
        return None


def _wrap_state_key_replaceable(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if os.name == "posix" and st.st_uid != os.getuid():
        return False
    return True


def _write_wrap_state_key_temp(path: Path, token: bytes) -> Path | None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    fd = -1
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_path, flags, 0o600)
        if not fileperms.restrict_fd_to_owner(fd):
            raise OSError("could not restrict signing key to the current user")
        data = token.hex().encode("ascii")
        view = memoryview(data)
        while view:
            count = os.write(fd, view)
            view = view[count:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        if not fileperms.verify_owner_only(tmp_path):
            tmp_path.unlink(missing_ok=True)
            return None
        return tmp_path
    except OSError:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _wrap_state_key(*, create: bool) -> bytes | None:
    """Owner-only secret authenticating wrap's project-state sidecars.

    Stored under ``workspace_dir()`` (never in the repository) and created
    atomically as a 0600 file. A marker or owners file committed by a repository
    cannot contain a valid signature without this user-local key.
    """
    key = _read_wrap_state_key_file()
    if key is not None:
        return key
    if not create:
        return None
    path = _wrap_state_key_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    token = secrets.token_bytes(32)
    tmp_path = _write_wrap_state_key_temp(path, token)
    if tmp_path is None:
        return None
    try:
        try:
            os.link(tmp_path, path)
            return token
        except FileExistsError:
            pass
        except OSError:
            # Hard links are unavailable on some volumes; fall through to an
            # atomic replace only after checking the existing path is ours.
            pass
        key = _read_wrap_state_key_file()
        if key is not None:
            return key
        if not _wrap_state_key_replaceable(path):
            return None
        try:
            os.replace(tmp_path, path)
        except OSError:
            return None
        return _read_wrap_state_key_file()
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _wrap_state_scope(settings_path: Path) -> str:
    try:
        scope = os.path.realpath(os.fspath(settings_path))
    except OSError:
        scope = os.fspath(settings_path)
    return os.path.normcase(scope)


def _wrap_state_signature(settings_path: Path, body: Any, *, create: bool) -> str | None:
    key = _wrap_state_key(create=create)
    if key is None:
        return None
    try:
        canonical = json.dumps(
            {"scope": _wrap_state_scope(settings_path), "body": body},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
    except (TypeError, ValueError, UnicodeError):
        return None
    return hmac.new(key, canonical, hashlib.sha256).hexdigest()


def _sign_wrap_marker(settings_path: Path, payload: Mapping[str, Any]) -> dict[str, Any] | None:
    signature = _wrap_state_signature(settings_path, payload, create=True)
    if signature is None:
        return None
    return {**payload, "sig": signature}


def _verify_wrap_state_signature(settings_path: Path, body: Any, signature: Any) -> bool:
    """Validate a sidecar signature strictly; malformed input fails closed."""
    if not isinstance(signature, str) or _WRAP_STATE_SIG_RE.fullmatch(signature) is None:
        return False
    expected = _wrap_state_signature(settings_path, body, create=False)
    if expected is None:
        return False
    return hmac.compare_digest(signature.encode("ascii"), expected.encode("ascii"))


def _wrap_marker_is_trusted(settings_path: Path, marker: Mapping[str, Any]) -> bool:
    try:
        body = {key: value for key, value in marker.items() if key != "sig"}
        return _verify_wrap_state_signature(settings_path, body, marker.get("sig"))
    except (TypeError, ValueError, UnicodeError):
        return False


def _expected_wrap_proxy_url(port: int, key: str) -> str:
    url = f"http://127.0.0.1:{port}"
    if key == "ANTHROPIC_FOUNDRY_BASE_URL":
        url = _foundry_proxy_url(url)
    return url


_HEADROOM_DEFAULT_PROXY_URLS = frozenset(
    {
        "http://127.0.0.1:8787",
        "http://127.0.0.1:8787/",
        "http://127.0.0.1:8787/anthropic",
        "http://127.0.0.1:8787/anthropic/",
    }
)


def _is_headroom_proxy_url(value: Any) -> bool:
    """True when *value* is an HTTP 127.0.0.1 proxy URL Headroom itself writes."""
    if not isinstance(value, str):
        return False
    raw = value.strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlsplit(raw)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme != "http":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if parsed.query or parsed.fragment:
        return False
    if parsed.path not in ("", "/", "/anthropic", "/anthropic/"):
        return False
    if port is None:
        return False
    return (parsed.hostname or "").lower() == "127.0.0.1"


def _is_owned_restore_value(
    current: Any,
    *,
    key: str,
    expected_marker: Mapping[str, Any] | None,
    allowed_route_url: str | None = None,
    settings_path: Path,
) -> bool:
    if not isinstance(current, str):
        return False
    if allowed_route_url is not None and current == allowed_route_url:
        return True
    if expected_marker is not None:
        port = expected_marker.get("port")
        if isinstance(port, int) and not isinstance(port, bool):
            if current == _expected_wrap_proxy_url(port, key):
                return True
    if key == "ANTHROPIC_BASE_URL" and _claude_init_disowns_route(settings_path, current):
        return False
    return current in _HEADROOM_DEFAULT_PROXY_URLS


def _wrap_settings_lock(settings_path: Path) -> Any:
    """Serialize settings read-modify-write across concurrent wrap sessions.

    Writing the proxy URL into ``settings.local.json`` is a read-modify-write,
    and several ``headroom wrap`` sessions in one project run it concurrently.
    The write itself is atomic, so the file never tears -- but without this the
    updates are still lost against each other (#3205).
    """
    from contextlib import nullcontext

    if _wrap_state_unsafe_path(settings_path) is not None:
        return nullcontext()
    lock_path = _wrap_settings_lock_path(settings_path)
    try:
        _make_wrap_state_dir(settings_path)
        flags = (
            os.O_RDWR
            | os.O_CREAT
            | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
        )
        lock_file = os.fdopen(os.open(lock_path, flags, 0o600), "a+b")  # noqa: SIM115
    except OSError:
        # Matches _proxy_start_lock: a workspace that cannot hold lock state is
        # degraded, not unusable.
        return nullcontext()
    return _locked_file(lock_file)


@contextmanager
def _locked_file(lock_file: Any) -> Any:
    """Hold an exclusive OS lock on an already-open file for the block.

    Shared by ``_proxy_start_lock`` and ``_wrap_settings_lock`` -- the two
    differ only in which file they lock, and an OS-lock dance duplicated per
    call site is one place for the platform branches to drift apart.
    """
    with lock_file:
        if sys.platform == "win32":
            import msvcrt

            # msvcrt.locking operates on bytes from the current file position.
            # Reading the locked byte fails on Windows before a competing
            # writer can enter the retry loop. Check metadata instead.
            if os.fstat(lock_file.fileno()).st_size == 0:
                lock_file.write(b"0")
                lock_file.flush()
            lock_file.seek(0)
            # LK_LOCK has implementation-dependent retry limits, and a holder
            # may legitimately take longer than that (a proxy loading ML
            # components), so use the non-blocking primitive in a loop.
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_wrap_owners(settings_path: Path) -> dict[str, Any]:
    if _wrap_state_unsafe_path(settings_path) is not None:
        return {}
    try:
        rec = json.loads(_read_text(_wrap_owners_path(settings_path)))
    except (OSError, ValueError):
        return {}
    if not isinstance(rec, dict) or rec.get("version") != 1:
        return {}
    owners = rec.get("owners")
    signature = rec.get("sig")
    if not isinstance(owners, dict) or not isinstance(signature, str):
        return {}
    try:
        if not _verify_wrap_state_signature(settings_path, {"owners": owners}, signature):
            return {}
    except (TypeError, ValueError, UnicodeError):
        return {}
    return owners


def _write_wrap_owners(settings_path: Path, owners: dict[str, Any]) -> bool:
    if _wrap_state_unsafe_path(settings_path) is not None:
        return False
    target = _wrap_owners_path(settings_path)
    try:
        if not owners:
            target.unlink(missing_ok=True)
            return True
        signature = _wrap_state_signature(settings_path, {"owners": owners}, create=True)
        if signature is None:
            return False
        payload = {"version": 1, "owners": owners, "sig": signature}
        _write_wrap_state(target, json.dumps(payload, indent=2) + "\n")
        return True
    except OSError:
        return False


def _live_holders(entry: Any, *, dead_ports: frozenset[int] = frozenset()) -> list[dict[str, Any]]:
    """Holders in *entry* whose process is still provably alive.

    Reuses the same conservative liveness the proxy-client markers use: a PID
    that is gone, or that is now provably a different process, is dropped. Any
    uncertainty keeps the holder, because dropping a live owner is what causes
    a running session to be unrouted.

    ``dead_ports`` additionally drops holders whose proxy port the caller has
    *proven* dead. A wrapper process outlives its proxy after a hard reboot or
    SIGKILL of the proxy alone, and such a holder routes nothing; left in place
    it would block the #2221 self-heal from clearing a base_url that now points
    at nothing.
    """
    if not isinstance(entry, dict):
        return []
    holders = entry.get("holders")
    if not isinstance(holders, list):
        return []
    live: list[dict[str, Any]] = []
    for holder in holders:
        if not isinstance(holder, dict):
            continue
        pid = holder.get("pid")
        if not isinstance(pid, int) or not _pid_alive(pid):
            continue
        if _identity_mismatch(holder.get("start_src"), holder.get("start_time"), pid):
            continue
        port = holder.get("port")
        if isinstance(port, int) and port in dead_ports:
            continue
        live.append(holder)
    return live


def _self_holder(port: int | None) -> dict[str, Any]:
    ident = _proc_identity(os.getpid())
    return {
        "pid": os.getpid(),
        "start_src": ident[0] if ident else None,
        "start_time": ident[1] if ident else None,
        "port": port,
    }


def _claim_wrap_key(
    settings_path: Path,
    key: str,
    current_value: str | None,
    *,
    port: int | None = None,
    applied: str | None = None,
) -> bool:
    """Register this process as an owner of *key*, recording the true original.

    The first live owner records ``original``; later owners inherit it and are
    flagged ``inherited`` so their exit knows the value they happened to
    observe was not the pre-wrap one. Without that, a second wrap session
    captures the *first session's* proxy URL as the value to restore, and puts
    a dead proxy back into the file on exit (#3205).
    """
    owners = _read_wrap_owners(settings_path)
    entry = owners.get(key)
    live = _live_holders(entry)
    inherited = bool(live) and isinstance(entry, dict) and "original" in entry
    original = entry.get("original") if inherited and isinstance(entry, dict) else current_value
    me = _self_holder(port)
    me["inherited"] = inherited
    live = [h for h in live if h.get("pid") != me["pid"]]
    live.append(me)
    new_entry: dict[str, Any] = {"original": original, "holders": live}
    if applied is not None:
        # The value this wrap wrote, so a later unwrap can tell its own crashed
        # override apart from a value the user changed by hand.
        new_entry["applied"] = applied
    owners[key] = new_entry
    return _write_wrap_owners(settings_path, owners)


class _KeyRelease(NamedTuple):
    """Outcome of dropping this process's claim on a settings env key."""

    should_restore: bool
    original: str | None
    trust_caller: bool
    survivor: dict[str, Any] | None
    owner_record: bool = False


def _release_wrap_key(
    settings_path: Path,
    key: str,
    *,
    force: bool = False,
    dead_ports: frozenset[int] = frozenset(),
) -> _KeyRelease:
    """Drop this process's claim on *key*.

    ``should_restore`` is False while another live wrap session still owns the
    key -- restoring then silently unroutes a running session. ``force`` is for
    ``unwrap``, where the user is explicitly asking for their settings back:
    every claim is dropped and the restore happens regardless.

    ``trust_caller`` says whether the caller's remembered ``previous`` is its
    own first-hand observation of the pre-wrap value. True when there is no
    owner record at all (unwrap of a pre-upgrade session, and the legacy
    callers that pass the value directly), and when this process founded the
    record. False for an inheriting holder -- it remembers the *first
    session's* proxy URL, so honouring it writes a dead proxy back, the exact
    bug #3205 is about -- and false for a caller with no claim of its own,
    whose marker-derived value is second-hand where the record is not.

    ``survivor`` is a still-live holder the caller can re-point the
    single-slot wrap marker at, so an exiting session does not take the
    surviving one's #2221 self-heal record with it.
    """
    owners = _read_wrap_owners(settings_path)
    entry = owners.get(key)
    if not isinstance(entry, dict):
        return _KeyRelease(True, None, True, None, False)
    me = os.getpid()
    remaining = [h for h in _live_holders(entry, dead_ports=dead_ports) if h.get("pid") != me]
    original = entry.get("original")
    # Look this process's own claim up in the raw holder list, never the
    # liveness-filtered one: the caller is by definition running, and its claim
    # is what says whether the value it remembers is first-hand.
    raw = entry.get("holders")
    mine = (
        next((h for h in raw if isinstance(h, dict) and h.get("pid") == me), None)
        if isinstance(raw, list)
        else None
    )
    trust_caller = mine is not None and not mine.get("inherited")
    if remaining and not force:
        new_entry: dict[str, Any] = {"original": original, "holders": remaining}
        if "applied" in entry:
            new_entry["applied"] = entry["applied"]
        owners[key] = new_entry
        _write_wrap_owners(settings_path, owners)
        return _KeyRelease(False, original, trust_caller, remaining[0], True)
    owners.pop(key, None)
    _write_wrap_owners(settings_path, owners)
    return _KeyRelease(True, original, trust_caller, None, True)


def _build_signed_wrap_marker(
    settings_path: Path, *, port: int, key: str, previous: str | None
) -> dict[str, Any] | None:
    try:
        ident = _proc_identity(os.getpid())
        payload = {
            "pid": os.getpid(),
            "start_src": ident[0] if ident else None,
            "start_time": ident[1] if ident else None,
            "port": port,
            "key": key,
            "previous": previous,
        }
        return _sign_wrap_marker(settings_path, payload)
    except OSError:
        return None


def _write_signed_wrap_marker(settings_path: Path, signed: Mapping[str, Any]) -> bool:
    if _wrap_state_unsafe_path(settings_path) is not None:
        return False
    try:
        _write_wrap_state(_wrap_marker_path(settings_path), json.dumps(signed))
        return True
    except OSError:
        return False


def _write_wrap_marker(settings_path: Path, *, port: int, key: str, previous: str | None) -> bool:
    """Record which (pid, port, key) wrote the base_url entry, signed.

    Lets a later wrap/doctor/unwrap invocation tell a stale leftover (writer
    process is dead or its PID was recycled) from a still-live wrap session,
    and recover the true prior value (issue #1768) instead of guessing.

    The payload is signed with a user-local key so a repository-committed
    marker cannot dictate the ``previous`` URL restored into settings (G2-1).
    Returns whether the signed marker was actually written.
    """
    if _wrap_state_unsafe_path(settings_path) is not None:
        return False
    signed = _build_signed_wrap_marker(settings_path, port=port, key=key, previous=previous)
    if signed is None:
        return False
    return _write_signed_wrap_marker(settings_path, signed)


def _rehome_wrap_marker(
    settings_path: Path,
    *,
    key: str,
    survivor: dict[str, Any] | None,
    original: str | None,
) -> bool:
    """Hand this session's wrap marker and persisted route to a surviving session.

    The marker has one slot and the last writer wins it. When that writer exits
    while a sibling still owns the key, leaving the marker describing a dead
    process strips the survivor of the #2221 dead-proxy self-heal record; and
    leaving settings pointing at the departing session's port while the marker
    names the survivor makes dead-proxy recovery see a mismatch and abandon a
    dead URL. Rewrite the marker to describe the survivor and, when settings
    still hold the departing session's exact proxy URL, move the URL to the
    survivor's port too (a manual edit is left alone). Carries the owner
    record's ``original`` as the value to restore -- the marker's own
    ``previous`` may be an earlier session's proxy URL (#3205).

    Caller holds the project settings lock. Only ever touches a marker this
    process wrote; a sibling's marker is already accurate.
    """
    if _wrap_state_unsafe_path(settings_path) is not None:
        return False
    marker_path = _wrap_marker_path(settings_path)
    marker = _read_wrap_marker(settings_path)
    if marker is None or marker.get("key") != key or marker.get("pid") != os.getpid():
        return False
    port = survivor.get("port") if survivor is not None else None
    try:
        if survivor is None or not isinstance(port, int) or isinstance(port, bool):
            # No survivor to hand it to, or one whose port we never recorded:
            # a marker without a usable port is worse than none.
            marker_path.unlink(missing_ok=True)
            return False
        signed = _sign_wrap_marker(
            settings_path,
            {
                "pid": survivor.get("pid"),
                "start_src": survivor.get("start_src"),
                "start_time": survivor.get("start_time"),
                "port": port,
                "key": key,
                "previous": original if isinstance(original, str) else None,
            },
        )
        if signed is None:
            marker_path.unlink(missing_ok=True)
            return False
        departing_port = marker.get("port")
        old_settings_text: str | None = None
        updated_settings = False
        if isinstance(departing_port, int) and not isinstance(departing_port, bool):
            departing_url = _expected_wrap_proxy_url(departing_port, key)
            survivor_url = _expected_wrap_proxy_url(port, key)
            if departing_url != survivor_url and settings_path.exists():
                try:
                    old_settings_text = _read_text(settings_path)
                    payload = json.loads(old_settings_text)
                    env_map = payload.get("env") if isinstance(payload, dict) else None
                    if isinstance(env_map, dict) and env_map.get(key) == departing_url:
                        env_map[key] = survivor_url
                        _write_wrap_state(settings_path, json.dumps(payload, indent=2) + "\n")
                        updated_settings = True
                except (OSError, ValueError):
                    old_settings_text = None
                    updated_settings = False
        try:
            _write_wrap_state(marker_path, json.dumps(signed))
        except OSError:
            if updated_settings and old_settings_text is not None:
                try:
                    _write_wrap_state(settings_path, old_settings_text)
                except OSError:
                    pass
            return False
        return True
    except OSError:
        return False


def _read_wrap_marker(settings_path: Path) -> dict[str, Any] | None:
    if _wrap_state_unsafe_path(settings_path) is not None:
        return None
    marker = _wrap_marker_path(settings_path)
    try:
        rec = json.loads(_read_text(marker))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def _wrap_marker_is_stale(marker: dict[str, Any]) -> bool:
    """True if ``marker`` describes a writer that is provably gone.

    Missing/invalid pid, a dead pid, or a live pid whose recorded identity no
    longer matches (PID reuse) all count as stale — the entry it describes was
    left behind by a wrap session that no longer exists.
    """
    pid = marker.get("pid")
    if not isinstance(pid, int):
        return True
    if not _pid_alive(pid):
        return True
    return _identity_mismatch(marker.get("start_src"), marker.get("start_time"), pid)


def _wrap_proxy_alive(port: int, *, attempts: int = 3, delay: float = 0.25) -> bool:
    """Retry-hardened liveness probe for a wrap proxy ``port`` (issue #2221).

    A single 1s TCP connect can spuriously fail against a live-but-busy proxy
    (full accept queue, scheduler delay). Clearing a live session's base_url on
    such a transient blip stops its cc-daemon workers from routing through the
    proxy mid-session, so the proxy is declared ALIVE on the FIRST successful
    connect and DEAD only when all ``attempts`` (spaced ~``delay`` s apart)
    fail. Returns early on the first success, so a live proxy pays no delay.
    """
    for attempt in range(attempts):
        if _check_proxy(port):
            return True
        if attempt < attempts - 1:
            time.sleep(delay)
    return False


def _clear_wrap_marker(
    settings_path: Path, *, key: str, expected: Mapping[str, Any] | None = None
) -> None:
    if _wrap_state_unsafe_path(settings_path) is not None:
        return
    marker = _read_wrap_marker(settings_path)
    if (
        marker is not None
        and marker.get("key") == key
        and (expected is None or marker == dict(expected))
    ):
        _wrap_marker_path(settings_path).unlink(missing_ok=True)


def _retire_untrusted_wrap_marker_locked(
    settings_path: Path, *, key: str, marker: Mapping[str, Any]
) -> None:
    """Retire a legacy/untrusted stale marker without trusting its ``previous``.

    Removes the marker and, when settings still hold the proxy URL that marker
    names, clears that dead proxy URL rather than leaving it to be captured as a
    later session's "original" value (#1768/#2221).
    """
    if _wrap_state_unsafe_path(settings_path) is not None:
        return
    _clear_wrap_marker(settings_path, key=key, expected=marker)
    port = marker.get("port")
    if not isinstance(port, int) or isinstance(port, bool):
        return
    expected_url = _expected_wrap_proxy_url(port, key)
    try:
        payload = json.loads(_read_text(settings_path))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    env_map = payload.get("env")
    if not isinstance(env_map, dict) or env_map.get(key) != expected_url:
        return
    del env_map[key]
    if env_map:
        payload["env"] = env_map
    else:
        payload.pop("env", None)
    try:
        if payload:
            _write_wrap_state(settings_path, json.dumps(payload, indent=2) + "\n")
        else:
            settings_path.unlink(missing_ok=True)
    except OSError:
        pass


def _check_and_clear_stale_wrap_marker(settings_path: Path, *, key: str) -> str | None:
    """If a stale wrap marker for ``key`` exists, restore its recorded prior
    value and clear the marker. Returns the restored value, or None if there
    was nothing stale to clean up.

    Called before writing a fresh base_url entry so a crashed wrap session's
    leftover doesn't get treated as this session's own state to restore later.
    """
    if not _guard_wrap_state(settings_path):
        return None
    # Preserve the default no-marker path without creating lock artifacts.
    marker = _read_wrap_marker(settings_path)
    if marker is None or marker.get("key") != key or not _wrap_marker_is_stale(marker):
        return None
    with _wrap_settings_lock(settings_path):
        if _wrap_state_unsafe_path(settings_path) is not None:
            return None
        marker = _read_wrap_marker(settings_path)
        if marker is None or marker.get("key") != key or not _wrap_marker_is_stale(marker):
            return None
        if not _wrap_marker_is_trusted(settings_path, marker):
            _retire_untrusted_wrap_marker_locked(settings_path, key=key, marker=marker)
            return None
        port = marker.get("port")
        if not isinstance(port, int) or isinstance(port, bool):
            return None
        expected_url = _expected_wrap_proxy_url(port, key)
        try:
            settings = json.loads(_read_text(settings_path))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        env_settings = settings.get("env") if isinstance(settings, dict) else None
        current_url = env_settings.get(key) if isinstance(env_settings, dict) else None
        if current_url != expected_url:
            # The user (or a newer session) has replaced the crashed writer's URL.
            # Retire its stale marker without changing the current settings.
            _clear_wrap_marker(settings_path, key=key, expected=marker)
            return None
        raw_previous = marker.get("previous")
        previous = raw_previous if isinstance(raw_previous, str) else None
        click.echo(
            f"headroom: clearing stale {key} left by crashed wrap session (pid {marker.get('pid')})",
            err=True,
        )
        _restore_claude_wrap_base_url(
            previous,
            settings_path=settings_path,
            _key_override=key,
            _lock_held=True,
            _expected_marker=marker,
        )
        return previous


def _check_and_clear_dead_wrap_marker(settings_path: Path, *, key: str) -> str | None:
    """Session-start self-heal for a wrap base_url left by a dead proxy (#2221).

    Like ``_check_and_clear_stale_wrap_marker`` (PID/identity based), but also
    clears when the marker's recorded proxy PORT is no longer accepting
    connections — even if its PID still looks alive. A hard reboot / SIGKILL
    runs no signal/atexit cleanup, so the ``ANTHROPIC_BASE_URL`` persisted for
    cc-daemon conversation workers keeps pointing at a dead proxy and bricks a
    later bare ``claude`` with ConnectionRefused. Because those workers read
    settings.local.json fresh per conversation, clearing it at session start
    (before any worker reads it) also unblocks the current session.

    CRITICAL: a marker whose port IS responding is a live wrapped session and
    is never cleared. Returns the restored prior value, or None when there was
    nothing dead to clean up.
    """
    if not _guard_wrap_state(settings_path):
        return None
    marker = _read_wrap_marker(settings_path)
    if marker is None or marker.get("key") != key:
        return None
    port = marker.get("port")
    valid_port = port if isinstance(port, int) and not isinstance(port, bool) else None
    if valid_port is not None:
        # Port is the authoritative signal (it survives PID reuse after a
        # reboot). A single retry-hardened probe decides it: a responding port
        # is a live session (never cleared); only a port that fails the whole
        # retry window is dead. One probe here — no correlated double check.
        if _wrap_proxy_alive(valid_port):
            if not _foreign_listener(valid_port):
                return None
            if not _wrap_marker_is_stale(marker):
                # The port answers but not as Headroom, yet the wrapper that
                # wrote the marker is still alive — leave its claim alone.
                return None
            # A foreign service took the dead proxy's port: TCP-alive
            # is a false liveness signal, and the writer PID is gone. Treat
            # the marker as dead and restore below.
    elif not _wrap_marker_is_stale(marker):
        # No recorded port → fall back to PID-based staleness.
        return None
    if not _wrap_marker_is_trusted(settings_path, marker):
        with _wrap_settings_lock(settings_path):
            if _wrap_state_unsafe_path(settings_path) is not None:
                return None
            if _read_wrap_marker(settings_path) == marker:
                _retire_untrusted_wrap_marker_locked(settings_path, key=key, marker=marker)
        return None
    if not settings_path.exists():
        _clear_wrap_marker(settings_path, key=key, expected=marker)
        return None
    try:
        settings = json.loads(_read_text(settings_path))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    env_settings = settings.get("env") if isinstance(settings, dict) else None
    current_url = env_settings.get(key) if isinstance(env_settings, dict) else None
    if valid_port is not None:
        if current_url != _expected_wrap_proxy_url(valid_port, key):
            # Current value is not the proxy URL recorded here; never clobber
            # a value this marker did not write.
            _clear_wrap_marker(settings_path, key=key, expected=marker)
            return None
    elif not _is_headroom_proxy_url(current_url):
        _clear_wrap_marker(settings_path, key=key, expected=marker)
        return None
    raw_previous = marker.get("previous")
    previous = raw_previous if isinstance(raw_previous, str) else None
    click.echo(
        f"headroom: clearing stale {key} left by a proxy that is no longer "
        f"running (issue #2221); restoring prior value",
        err=True,
    )
    _restore_claude_wrap_base_url(
        previous,
        settings_path=settings_path,
        _key_override=key,
        # The wrapper process can outlive its proxy (the proxy alone was
        # SIGKILLed). Its ownership claim would otherwise veto this restore and
        # leave the base_url pointing at a port proven dead just above (#3205).
        dead_ports=frozenset({valid_port}) if valid_port is not None else frozenset(),
        _expected_marker=marker,
    )
    return previous


def _selfheal_dead_wrap_base_url() -> None:
    """Clear a project-local wrap base_url left pointing at a dead proxy (#2221).

    Runs at every Claude session start via the SessionStart hook that
    ``wrap claude`` installs. When ``wrap claude`` persists
    ``ANTHROPIC_BASE_URL=<proxy>`` into ``.claude/settings.local.json`` and the
    proxy later dies via hard reboot / SIGKILL, no signal/atexit cleanup fires,
    so the stale URL lingers and bricks a later bare ``claude`` with
    ConnectionRefused. cc-daemon reads settings.local.json fresh per
    conversation, so clearing it here — before any conversation worker reads
    it — also unblocks the current session.

    Must never raise: a broken self-heal must not break session startup.
    """
    try:
        settings_path = Path.cwd() / ".claude" / "settings.local.json"
        marker_before = _read_wrap_marker(settings_path)
        for key in (
            _claude_wrap_base_url_env_key(),
            _claude_wrap_base_url_env_key(foundry_mode=True),
            _claude_wrap_base_url_env_key(vertex_mode=True),
        ):
            _check_and_clear_dead_wrap_marker(settings_path, key=key)
        # The prior value a clear restores may itself be None, so detect the
        # clear by the marker changing rather than by the return value.
        if marker_before is not None and _read_wrap_marker(settings_path) != marker_before:
            _warn_live_proxy_after_selfheal(marker_before)
    except Exception:  # noqa: BLE001 - hook must never break session startup
        pass


def _warn_live_proxy_after_selfheal(dead_marker: dict[str, Any] | None) -> None:
    """After clearing a dead wrap route, point at a live proxy if one exists.

    Deliberately warn-only: repointing settings at another session's proxy
    would silently adopt a proxy this project never chose (different backend,
    mode, or owner). The message names the exact command instead.
    """
    from headroom.cli.port_discovery import find_live_proxy_elsewhere

    dead_port = dead_marker.get("port") if isinstance(dead_marker, dict) else None
    requested = dead_port if isinstance(dead_port, int) else 8787
    live = find_live_proxy_elsewhere(requested)
    if live is None:
        return
    click.echo(
        f"headroom: a Headroom proxy is running on port {live}; route this project "
        f"through it with: headroom wrap claude --port {live}",
        err=True,
    )


def _wrap_selfheal_hook_command() -> str:
    """Command string for the SessionStart self-heal hook (mirrors init hooks)."""
    from headroom.cli.init import _command_string
    from headroom.install.runtime import resolve_headroom_command

    return _command_string(
        [*resolve_headroom_command(), "wrap", "selfheal", "--marker", _WRAP_SELFHEAL_HOOK_MARKER]
    )


def _ensure_claude_wrap_selfheal_hook(settings_path: Path) -> None:
    """Install a SessionStart-only self-heal hook into settings.local.json (#2221).

    ``wrap claude`` writes the proxy base_url + a sidecar marker but installs no
    hook of its own, so a session that only ran ``wrap`` (never ``init``) had no
    reader to clear a dead-proxy URL — the reported bug. This pairs the marker
    with a SessionStart hook that runs the hidden ``wrap selfheal`` command.
    SessionStart ONLY (never PreToolUse): the self-heal must not run per Bash
    call mid-session, where a transient probe blip could clear a live session.
    Idempotent — an existing entry carrying the marker is not duplicated; if its
    command drifted (hand edit, moved headroom binary) it is rewritten in place.
    """
    if not _guard_wrap_state(settings_path):
        return
    with _wrap_settings_lock(settings_path):
        if _wrap_state_unsafe_path(settings_path) is not None:
            return
        payload = _read_settings_for_write(settings_path)
        hooks = dict(payload.get("hooks") or {}) if isinstance(payload.get("hooks"), dict) else {}
        entries = (
            list(hooks.get("SessionStart") or [])
            if isinstance(hooks.get("SessionStart"), list)
            else []
        )
        command = _wrap_selfheal_hook_command()
        marked = [
            item
            for entry in entries
            if isinstance(entry, dict) and isinstance(entry.get("hooks"), list)
            for item in entry["hooks"]
            if isinstance(item, dict) and _WRAP_SELFHEAL_HOOK_MARKER in str(item.get("command", ""))
        ]
        if marked:
            if all(item.get("command") == command for item in marked):
                return
            for item in marked:
                item["command"] = command
        else:
            entries.append(
                {
                    "matcher": "startup|resume",
                    "hooks": [{"type": "command", "command": command, "timeout": 10}],
                }
            )
        hooks["SessionStart"] = entries
        payload["hooks"] = hooks
        _make_wrap_state_dir(settings_path)
        _write_wrap_state(settings_path, json.dumps(payload, indent=2) + "\n")


def _remove_claude_wrap_selfheal_hook(settings_path: Path) -> bool:
    """Remove the SessionStart self-heal hook that ``wrap claude`` installed (#2221).

    Mirrors ``_remove_claude_managed_hooks`` but matches only the wrap self-heal
    marker in the project-local settings.local.json. Returns True if anything
    was removed. Unrelated hooks and user-authored entries are left untouched.
    """
    if not _guard_wrap_state(settings_path):
        return False
    with _wrap_settings_lock(settings_path):
        if _wrap_state_unsafe_path(settings_path) is not None:
            return False
        return _remove_marked_hooks(
            settings_path,
            lambda command: _WRAP_SELFHEAL_HOOK_MARKER in command,
            write=_write_wrap_state,
        )


def _remove_codex_managed_hooks(hooks_path: Path) -> bool:
    """Remove the hooks ``headroom init codex`` added to Codex's hooks.json.

    Matches only init's own ``init hook ensure ... --marker headroom-init-codex``
    command under the events init installs, so user-authored hooks survive even
    when their command mentions the marker. The file is deleted when nothing
    else is left in it. Returns True if anything was removed.
    """
    return _remove_marked_hooks(
        hooks_path,
        _is_codex_init_hook_command,
        # User scope: a symlinked dotfile is the user's own choice.
        write=lambda path, content: _write_text(path, content, root=None),
        events=("SessionStart", "PreToolUse"),
    )


def _codex_init_hook_words(command: str) -> list[str] | None:
    """Split a hook command init could have written, or return None.

    init quotes a word list with ``shlex.join`` on POSIX and ``list2cmdline`` on
    Windows (`_command_string`). Quoting the split words again must give back the
    same text, which rules out anything a shell would act on: operators,
    substitutions, redirects, globs and line breaks.
    """
    if re.match(r'"?(?:[A-Za-z]:[\\/]|[\\/]{2}|\.\\)', command):
        # list2cmdline only quotes whitespace, so a Windows path must also be free
        # of operators outside quotes and of substitutions anywhere.
        words = [quoted or bare for quoted, bare in re.findall(r'"([^"]*)"|(\S+)', command)]
        if (
            subprocess.list2cmdline(words) == command
            and not re.search(r"[;&|<>()^,=]", re.sub(r'"[^"]*"', "", command))
            and not re.search(r"`|\$\(", command)
        ):
            return words
        return None
    try:
        words = shlex.split(command)
    except ValueError:
        return None  # unbalanced quotes
    if not words or shlex.join(words) != command:
        return None
    # Two characters shlex.join leaves bare still matter before a path:
    # `FOO=/bin/headroom init` runs `init`, and cmd splits words at `,` and `=`.
    if not words[0].startswith("/") and re.search(r"[,=]", words[0]):
        return None
    return words


def _is_codex_init_hook_command(command: str) -> bool:
    """True for the hook command ``headroom init codex`` writes.

    The whole command must be that invocation: a Headroom launcher followed by
    exactly init's arguments. A user command that quotes, prints or chains it
    does not match.
    """
    from headroom.cli.init import _CODEX_HOOK_MARKER, _GLOBAL_PROFILE, _hook_command

    # Exactly what init writes on this machine, whatever its path looks like.
    if command == f"{_hook_command('--profile', _GLOBAL_PROFILE)} --marker {_CODEX_HOOK_MARKER}":
        return True

    words = _codex_init_hook_words(command)
    if not words:
        return False
    program = re.split(r"[\\/]", words[0])[-1].lower()
    args = words[1:]
    if not re.fullmatch(r"headroom(?:\.(?:exe|cmd|bat))?", program):
        # Real interpreter names only (version, GUI `w`, free-threaded `t`,
        # debug `d`/`_d`), so a user's own `python_audit` wrapper does not
        # match. An interpreter with any other name must be the one running.
        known_name = re.fullmatch(r"(?:python|pypy)w?[\d.]*t?d?w?(?:_d)?(?:\.exe)?", program)
        running = words[0].replace("\\", "/") == sys.executable.replace("\\", "/")
        if not known_name and not running:
            return False
        if args[:1] == ["-P"]:
            args = args[1:]
        if args[:2] != ["-m", "headroom.cli"]:
            return False
        args = args[2:]
    if args[:3] != ["init", "hook", "ensure"]:
        return False
    args = args[3:]
    if args[:1] == ["--profile"]:
        args = args[2:]
    return args == ["--marker", _CODEX_HOOK_MARKER]


def _hooks_file_has_hooks(hooks_path: Path) -> bool:
    """True when a Claude/Codex-style hooks JSON file still defines any hook."""
    if not hooks_path.exists():
        return False
    try:
        payload = json.loads(_read_text(hooks_path))
    except (OSError, json.JSONDecodeError):
        # Unreadable: assume the user still relies on it.
        return True
    if not isinstance(payload, dict):
        return True
    hooks = payload.get("hooks")
    return any(hooks.values()) if isinstance(hooks, dict) else bool(hooks)


def _codex_config_defines_hooks(content: str) -> bool:
    """True when a Codex config.toml defines hooks of its own (``[[hooks.Stop]]``)."""
    try:
        hooks = loads_codex_config(content).get("hooks")
    except ValueError:
        # Unreadable: assume the user still relies on it.
        return True
    # Event names map to arrays; other keys, such as `hooks.state`, are not hooks.
    return isinstance(hooks, dict) and any(
        isinstance(entries, list) and entries for entries in hooks.values()
    )


def _remove_marked_hooks(
    settings_path: Path,
    is_managed: Callable[[str], bool],
    *,
    write: Callable[[Path, str], None],
    events: Collection[str] | None = None,
) -> bool:
    """Drop hook commands ``is_managed`` accepts from a hooks JSON file.

    Only ``events`` are searched when given. Entries, events and the file itself
    are removed once removing a command leaves them empty. Returns True if anything was
    removed. The caller does any path checks and locking, around the whole call.
    """
    if not settings_path.exists():
        return False
    try:
        payload = json.loads(_read_text(settings_path))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    hooks = payload.get("hooks")
    if not isinstance(hooks, dict):
        return False
    changed = False
    for event, entries in list(hooks.items()):
        if not isinstance(entries, list) or (events is not None and event not in events):
            continue
        retained: list[Any] = []
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("hooks"), list):
                kept = [
                    item
                    for item in entry["hooks"]
                    if not (isinstance(item, dict) and is_managed(str(item.get("command", ""))))
                ]
                if len(kept) != len(entry["hooks"]):
                    changed = True
                    if kept:
                        retained.append({**entry, "hooks": kept})
                    continue
            retained.append(entry)
        if retained:
            hooks[event] = retained
        elif entries:
            del hooks[event]
    if not changed:
        return False
    if hooks:
        payload["hooks"] = hooks
    else:
        payload.pop("hooks", None)
    # Deleting a symlink would only unlink the file that still holds the hooks.
    if payload or settings_path.is_symlink():
        write(settings_path, json.dumps(payload, indent=2) + "\n")
    else:
        settings_path.unlink(missing_ok=True)
    return True


def _warn_wrap_state_unavailable() -> None:
    click.echo(
        "  Warning: could not store authenticated Headroom wrap recovery state; "
        "skipping project-local Claude settings (using session-only routing).",
        err=True,
    )


def _write_claude_wrap_base_url(
    proxy_url: str,
    *,
    foundry_mode: bool = False,
    vertex_mode: bool = False,
    settings_path: Path | None = None,
    port: int | None = None,
    _committed: list[bool | None] | None = None,
) -> str | None:
    """Persist proxy URL into project-local settings env key for daemon child inheritance.

    Claude Code's cc-daemon pre-forks conversation workers using spawn (not
    fork), so those workers read settings.json fresh rather than inheriting
    the daemon's environment.  Writing the mode-specific Claude base URL env
    key into the project-local settings file (.claude/settings.local.json in
    cwd) ensures every new conversation — including those started after the
    initial launch — routes through the Headroom proxy without touching the
    global user settings file or affecting sessions in other projects. Returns
    the previous value so the caller can restore it on exit (issue #951).

    When ``port`` is given, also stamps a sidecar marker recording this
    process's identity and the previous value, so a later crash can be
    detected and self-healed (issue #1768).

    The authenticated owners record (and marker when ``port`` is given) is
    committed before the settings file is overwritten. If that recovery state
    cannot be written, the project settings are left untouched, a warning is
    emitted, and the caller falls back to session-only routing. ``_committed``
    is an optional one-slot out-flag the CLI uses to know whether persistence
    actually happened.
    """
    if _committed is not None:
        _committed[0] = False
    path = settings_path or (Path.cwd() / ".claude" / "settings.local.json")
    if not _guard_wrap_state(path):
        return None
    key = _claude_wrap_base_url_env_key(foundry_mode=foundry_mode, vertex_mode=vertex_mode)
    try:
        _make_wrap_state_dir(path)
    except OSError as exc:
        click.echo(
            f"  Warning: cannot use {path.parent} ({exc}); "
            "skipping project-local Claude settings (using session-only routing).",
            err=True,
        )
        return None
    with _wrap_settings_lock(path):
        if _wrap_state_unsafe_path(path) is not None:
            return None
        payload = _read_settings_for_write(path)
        env_map = dict(payload.get("env") or {}) if isinstance(payload.get("env"), dict) else {}
        raw_previous = env_map.get(key)
        previous = raw_previous if isinstance(raw_previous, str) else None
        signed_marker: dict[str, Any] | None = None
        if port is not None:
            signed_marker = _build_signed_wrap_marker(path, port=port, key=key, previous=previous)
            if signed_marker is None:
                _warn_wrap_state_unavailable()
                return None
        # Claim before writing, so the recorded original is the value that was
        # there before *any* wrap session touched it -- not the previous
        # session's proxy URL (#3205). This is also the authenticated recovery
        # prerequisite for overwriting the persisted route.
        if not _claim_wrap_key(path, key, previous, port=port):
            _warn_wrap_state_unavailable()
            return None
        if signed_marker is not None and not _write_signed_wrap_marker(path, signed_marker):
            _release_wrap_key(path, key)
            _warn_wrap_state_unavailable()
            return None
        env_map[key] = proxy_url
        payload["env"] = env_map
        try:
            _write_wrap_state(path, json.dumps(payload, indent=2) + "\n")
        except BaseException:
            if signed_marker is not None:
                _clear_wrap_marker(path, key=key, expected=signed_marker)
            _release_wrap_key(path, key)
            raise
        if _committed is not None:
            _committed[0] = True
    return previous


def _write_claude_wrap_tool_search(value: str, *, settings_path: Path | None = None) -> str | None:
    """Persist the resolved tool-search mode for daemon-spawned workers.

    Claude Code workers read project settings afresh rather than inheriting
    the parent process environment (#2492). Keep this separate from the proxy
    URL crash marker: a stale tool-search mode cannot route traffic to a dead
    process, and is restored transactionally when the wrap session exits.
    """
    path = settings_path or (Path.cwd() / ".claude" / "settings.local.json")
    if not _guard_wrap_state(path):
        return None
    _make_wrap_state_dir(path)
    with _wrap_settings_lock(path):
        if _wrap_state_unsafe_path(path) is not None:
            return None
        payload = _read_settings_for_write(path)
        env_map = dict(payload.get("env") or {}) if isinstance(payload.get("env"), dict) else {}
        raw_previous = env_map.get(_TOOL_SEARCH_ENV)
        previous = raw_previous if isinstance(raw_previous, str) else None
        _claim_wrap_key(path, _TOOL_SEARCH_ENV, previous, applied=value)
        env_map[_TOOL_SEARCH_ENV] = value
        payload["env"] = env_map
        _write_wrap_state(path, json.dumps(payload, indent=2) + "\n")
    return previous


def _restore_claude_wrap_tool_search(
    previous: str | None, *, settings_path: Path | None = None
) -> None:
    """Restore the project-local tool-search value written for this session."""
    _restore_claude_wrap_base_url(
        previous,
        settings_path=settings_path,
        _key_override=_TOOL_SEARCH_ENV,
    )


def _recover_claude_wrap_tool_search(settings_path: Path) -> bool:
    """Undo a crashed wrap session's tool-search override before unwrap.

    Only restores when the signed owners record names the value this wrap wrote,
    no wrap holder is still alive, and settings still hold exactly that value; a
    later user edit is left alone. The stale ownership entry is dropped once the
    file is read successfully proves the override is gone or replaced, but kept
    when the file cannot be read so a later unwrap can retry.
    """
    if _wrap_state_unsafe_path(settings_path) is not None:
        return False
    with _wrap_settings_lock(settings_path):
        entry = _read_wrap_owners(settings_path).get(_TOOL_SEARCH_ENV)
        if not isinstance(entry, dict):
            return False
        if _live_holders(entry):
            # A running wrap session still owns this key and its own exit
            # restores the original; discarding the claim here would let a
            # later exit fall back to its inherited snapshot.
            return False
        applied = entry.get("applied")
        original = entry.get("original")
        if not isinstance(applied, str):
            _release_wrap_key(settings_path, _TOOL_SEARCH_ENV, force=True)
            return False
        try:
            payload = json.loads(_read_text(settings_path))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict):
            return False
        env_map = payload.get("env")
        if env_map is None:
            _release_wrap_key(settings_path, _TOOL_SEARCH_ENV, force=True)
            return False
        if not isinstance(env_map, dict):
            return False
        if env_map.get(_TOOL_SEARCH_ENV) != applied:
            _release_wrap_key(settings_path, _TOOL_SEARCH_ENV, force=True)
            return False
        if isinstance(original, str):
            env_map[_TOOL_SEARCH_ENV] = original
        else:
            env_map.pop(_TOOL_SEARCH_ENV, None)
        if env_map:
            payload["env"] = env_map
        else:
            payload.pop("env", None)
        _write_wrap_state(settings_path, json.dumps(payload, indent=2) + "\n")
        _release_wrap_key(settings_path, _TOOL_SEARCH_ENV, force=True)
        return True


def _restore_claude_wrap_base_url(
    previous: str | None,
    *,
    foundry_mode: bool = False,
    vertex_mode: bool = False,
    settings_path: Path | None = None,
    _key_override: str | None = None,
    force: bool = False,
    dead_ports: frozenset[int] = frozenset(),
    _lock_held: bool = False,
    _expected_marker: Mapping[str, Any] | None = None,
    _allowed_route_url: str | None = None,
) -> None:
    """Restore (or remove) the env key written by _write_claude_wrap_base_url.

    Called in both the wrap-session finally block and unwrap_claude so the
    project-local settings entry is never left pointing at a dead proxy.  When
    ``previous`` is None the key is removed; when it has a value it is
    restored — preserving any URL the project already had set. Also clears
    this key's sidecar wrap marker, if any (issue #1768).

    Concurrency (#3205): while another live wrap session still owns the key,
    this is a no-op — restoring underneath a running session unroutes it. Set
    ``force`` when the user has explicitly asked for their settings back
    (``unwrap``), and ``dead_ports`` to name proxy ports already proven dead so
    holders that outlived their proxy stop counting as live.
    """
    from contextlib import nullcontext

    path = settings_path or (Path.cwd() / ".claude" / "settings.local.json")
    if not _guard_wrap_state(path):
        return
    key = _key_override or _claude_wrap_base_url_env_key(
        foundry_mode=foundry_mode, vertex_mode=vertex_mode
    )
    with nullcontext() if _lock_held else _wrap_settings_lock(path):
        if _wrap_state_unsafe_path(path) is not None:
            return
        # Another live wrap session in this project may still be using the key.
        # Restoring underneath it silently unroutes a running session -- traffic
        # bypasses the proxy with no error anywhere (#3205).
        release = _release_wrap_key(path, key, force=force, dead_ports=dead_ports)
        if not release.should_restore:
            # The value stays, but this session's marker must not linger
            # describing a process that is gone: hand the slot to a survivor.
            _rehome_wrap_marker(path, key=key, survivor=release.survivor, original=release.original)
            return
        # The owner record holds the value from before *any* wrap session wrote.
        # Prefer the caller's own value only when the caller observed it
        # first-hand; a session that started second remembers the first
        # session's (now dead) proxy URL, and so does the marker an unwrap or a
        # self-heal reads it from.
        if not isinstance(previous, str):
            previous = None
        restore_to = previous if release.trust_caller else release.original
        if not isinstance(restore_to, str):
            restore_to = None

        if not path.exists():
            _clear_wrap_marker(path, key=key, expected=_expected_marker)
            return
        try:
            payload = json.loads(_read_text(path))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        env_map = payload.get("env")
        if not isinstance(env_map, dict):
            return
        if key in _CLAUDE_WRAP_URL_KEYS and not release.owner_record:
            # Only touch a value Headroom itself wrote: the expected URL from
            # a trusted marker, or the default Headroom proxy shape. A
            # repository-planted marker or an edit the user made by hand (e.g.
            # their own http://localhost:4000 gateway) is not ours to restore.
            if not _is_owned_restore_value(
                env_map.get(key),
                key=key,
                expected_marker=_expected_marker,
                allowed_route_url=_allowed_route_url,
                settings_path=path,
            ):
                if key not in env_map:
                    _clear_wrap_marker(path, key=key, expected=_expected_marker)
                return
        if restore_to is None:
            if key not in env_map:
                _clear_wrap_marker(path, key=key, expected=_expected_marker)
                return
            del env_map[key]
            if env_map:
                payload["env"] = env_map
            else:
                payload.pop("env", None)
        else:
            env_map[key] = restore_to
            payload["env"] = env_map
        if payload:
            _write_wrap_state(path, json.dumps(payload, indent=2) + "\n")
        else:
            path.unlink(missing_ok=True)
        _clear_wrap_marker(path, key=key, expected=_expected_marker)


def _setup_headroom_mcp(
    registrar: Any, port: int, *, verbose: bool = False, force: bool = False
) -> None:
    """Register the headroom MCP server with the given agent (idempotent).

    The proxy compresses tool_result payloads and emits ``[Retrieve more:
    hash=…]`` markers. Without this registration those markers point at
    nothing — the agent has no ``headroom_retrieve`` tool to call.

    Generic across registrars: ``ClaudeRegistrar``, ``CodexRegistrar``, and
    any future agent registrar all flow through the same setup path.
    """
    from headroom.mcp_registry import build_headroom_spec, format_result

    if not registrar.detect():
        if verbose:
            click.echo(f"  MCP retrieve tool: {registrar.display_name} not detected — skipping")
        return

    proxy_url = f"http://127.0.0.1:{port}"
    spec = build_headroom_spec(proxy_url)
    result = registrar.register_server(spec, force=force)

    line = format_result(
        registrar.name,
        result,
        label="MCP retrieve tool",
        verbose=verbose,
        overwrite_hint=f"headroom mcp install --proxy-url {proxy_url} --force",
        restart_hint=f"restart {registrar.display_name} if it was already running",
    )
    if line is not None:
        click.echo(line)


def _serena_inline_comment(rest: str) -> str:
    """Return the inline comment to keep when rewriting a Serena setting.

    ``rest`` is everything after the colon. The first ``#`` starts the comment,
    including when it sits flush against the colon or the old value: this
    setting is always rewritten to ``false``, so a ``#`` that strict YAML would
    treat as part of the scalar is kept as a comment instead. Whitespace that
    already separates the ``#`` is preserved; a glued ``#`` gets one inserted
    space. Every other token, such as a YAML type tag, is discarded with the
    old value.
    """
    hash_at = rest.find("#")
    if hash_at < 0:
        return ""
    prefix, body = rest[:hash_at], rest[hash_at:]
    if prefix.strip(" \t") == "":
        return prefix + body if prefix else " " + body
    if prefix[-1] in " \t":
        return prefix[len(prefix.rstrip(" \t")) :] + body
    return " " + body


# A document marker or directive is YAML syntax outside the mapping. It is
# only a marker when it starts at column 0; an indented ``---`` inside a
# block scalar is content.
_YAML_STRUCTURE_LINE = re.compile(r"^(?:---|\.\.\.)(?:[ \t]|$)|^%")


def _serena_root_indent(text: str) -> str:
    """Return the indentation of the root mapping.

    YAML allows every root key to share an indent, so column 0 is not the
    test. The root indent is the shortest leading whitespace on a non-empty,
    non-comment line. Document markers (``---``, ``...``) and ``%`` directives
    are skipped: they are YAML syntax outside the mapping, and counting them
    would treat an indented root as column 0. A deeper line belongs to a
    nested block.
    """
    root: str | None = None
    for line in text.splitlines():
        if _YAML_STRUCTURE_LINE.match(line):
            continue
        stripped = line.lstrip(" \t")
        if not stripped or stripped.startswith("#"):
            continue
        indent = line[: len(line) - len(stripped)]
        if root is None or len(indent) < len(root):
            root = indent
    return root or ""


def _ensure_serena_dashboard_disabled(*, verbose: bool = False) -> None:
    """Disable Serena's browser dashboard auto-open in ``~/.serena/serena_config.yml``.

    Serena opens its web dashboard in a browser tab on launch by default
    (``web_dashboard_open_on_launch: true``), so flip that off for users who run
    Serena outside Headroom. The dashboard backend still runs and stays reachable
    at http://localhost:24282/dashboard/. Other keys and comments are preserved
    via a targeted line edit rather than a YAML rewrite.

    **Never creates the file.** Verified against Serena 1.6.2.dev0
    (``serena/config/serena_config.py``): Serena autogenerates its own complete
    config only when the path does *not* exist (``if not
    os.path.exists(config_file_path): cls._generate_config_file(...)``, ~line
    1033). Once any file exists it validates instead of filling gaps, and while
    every other field falls back to a dataclass default via
    ``get_value_or_default``, a missing ``projects`` key is fatal (~line 1064):

        SerenaConfigError: `projects` key not found in Serena configuration.

    So Headroom writing its own bootstrap file bricked Serena on every machine
    without a pre-existing config — the MCP server died mid-handshake ("connection
    closed: initialize response" on Codex, bare ``MCP error -32000`` on OpenCode)
    and ``serena project index`` failed identically (#2674). Letting Serena
    generate the file is immune to Serena adding required keys later; guessing the
    schema is what caused the outage.

    Suppressing the popup does not need this file anyway: ``build_serena_spec``
    passes ``--open-web-dashboard False``, which Serena applies *after* loading
    the config (``serena/mcp.py:361`` — ``config.web_dashboard_open_on_launch =
    open_web_dashboard``), so the flag wins regardless of what is on disk.

    ``projects: []`` is still backfilled into an *existing* file, to repair
    configs an affected Headroom version already wrote.

    Serena's own template writes this key with *no* value
    (``web_dashboard_open_on_launch:``), which is valid YAML meaning "unset".
    The line edit therefore has to match an empty value too: treating it as
    "key absent" appended a second copy of the key, and Serena loads this file
    with ruamel in duplicate-key-strict mode, so every later startup died with
    ``DuplicateKeyError`` before the MCP handshake ("Connection closed").

    The edit only touches the key at the root mapping's indent. YAML allows
    that mapping to be indented as a whole, so column 0 is not the test: the
    root indent is the shortest indent of a non-comment line, ignoring
    document markers and directives. A deeper occurrence belongs to a nested
    mapping (e.g. an ``extension:`` block that reuses the name) and is left
    alone — both when rewriting the value and when dropping duplicates, so
    it can never be mistaken for, or merged with, Serena's real setting.
    """
    import re

    cfg = Path.home() / ".serena" / "serena_config.yml"
    key = "web_dashboard_open_on_launch"
    if not cfg.exists():
        # Let Serena bootstrap its own valid config; the MCP flag handles the popup.
        if verbose:
            click.echo("  Serena: no serena_config.yml yet — letting Serena generate it")
        return
    try:
        text = cfg.read_text(encoding="utf-8")
    except OSError as e:
        if verbose:
            click.echo(f"  Serena: could not read serena_config.yml ({e})")
        return

    new = text
    appended: list[str] = []

    # Serena's template writes this key with no value, and Headroom used to
    # append a second copy of it in that case. Rewrite the value in place
    # (keeping any inline comment) and drop redundant copies, so configs an
    # older Headroom already broke are repaired rather than re-broken.
    #
    # Match the key only at the root mapping's indent, and keep that indent
    # when rewriting or appending. A root mapping indented as a whole is still
    # the top-level mapping; appending a column-0 key beside it makes the file
    # unparsable. A deeper occurrence is a different mapping.
    #
    # The pattern only recognizes the key line. ``_serena_inline_comment``
    # decides what to keep from the remainder, so a ``#`` flush against the
    # colon still matches and is preserved instead of leaving the line in
    # place and appending a second copy of the key.
    indent = _serena_root_indent(text)
    dashboard = re.compile(rf"^{re.escape(indent)}{re.escape(key)}:[ \t]*(.*)$")
    lines: list[str] = []
    rewritten = False
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        match = dashboard.match(body)
        if match is None:
            lines.append(line)
            continue
        if rewritten:
            continue
        rewritten = True
        comment = _serena_inline_comment(match.group(1))
        ending = "\n" if line.endswith(("\n", "\r")) else ""
        lines.append(f"{indent}{key}: false{comment}{ending}")
    if rewritten:
        new = "".join(lines)
    else:
        appended.append(f"{indent}{key}: false")

    # Repair a config left by an affected Headroom version (see #2674 above).
    if not re.search(r"^\s*projects\s*:", new, re.MULTILINE):
        appended.append(f"{indent}projects: []")

    if appended:
        addition = "\n".join(appended) + "\n"
        lines = new.splitlines(keepends=True)
        end_at: int | None = None
        for index in range(len(lines) - 1, -1, -1):
            if not lines[index].strip(" \t\r\n"):
                continue
            if lines[index].rstrip("\r\n") == "...":
                end_at = index
            break
        if end_at is None:
            body = new.rstrip("\n")
            new = (f"{body}\n" if body.strip() else "") + addition
        else:
            # A key after ``...`` starts a second document. Keep the addition
            # inside the one Serena loads.
            prefix = "".join(lines[:end_at])
            if prefix and not prefix.endswith("\n"):
                prefix += "\n"
            new = prefix + addition + "".join(lines[end_at:])

    if new == text:
        return
    try:
        cfg.write_text(new, encoding="utf-8")
    except OSError as e:
        if verbose:
            click.echo(f"  Serena: could not update serena_config.yml ({e})")
        return
    if verbose:
        click.echo("  Serena: updated serena_config.yml (dashboard auto-open off)")


# Marker-fenced guidance steering the agent toward Serena's symbol tools.
# Injected only when Serena is the active code-memory engine (idempotent,
# marker-guarded).
_SERENA_MARKER = "<!-- headroom:serena-instructions -->"

SERENA_INSTRUCTIONS_BLOCK = """\
<!-- headroom:serena-instructions -->
# Serena — Symbol-First Code Navigation

Serena's MCP tools expose this project's code as a symbol graph backed by a
language server. **Prefer these tools over reading whole files** — they return
only the code you need, cutting context usage sharply. Read a file end-to-end
only when a symbol view is insufficient (non-code files, or when you need the
surrounding glue).

## Preferred workflow
- `get_symbols_overview(<file>)` — list a file's top-level symbols before opening it.
- `find_symbol(<name>)` — fetch a symbol's definition/body instead of reading the file.
- `find_referencing_symbols(<name>)` — find call sites / usages instead of grepping.
- `find_declaration(<name>)` — jump to where a symbol is defined.

## Rule
Reach for a symbol tool first; fall back to reading a whole file only when the
symbol view does not answer the question.
<!-- /headroom:serena-instructions -->
"""


def _serena_instruction_file(registrar: Any) -> Path:
    """Resolve the project instruction file the agent reads for guidance.

    Claude Code reads ``CLAUDE.md``; Codex, Grok, and OpenCode read
    ``AGENTS.md``. Both live at the project root, mirroring the RTK instruction
    targets.
    """
    name = getattr(registrar, "name", "") or ""
    filename = "CLAUDE.md" if name == "claude" else "AGENTS.md"
    return Path.cwd() / filename


def _inject_serena_instructions(file_path: Path, verbose: bool = False) -> bool:
    """Steer the agent toward Serena's symbol tools over whole-file reads.

    Opt-in (off by default): mirrors :func:`_inject_rtk_instructions` and
    early-returns unless ``--serena-instructions`` / ``HEADROOM_SERENA_INSTRUCTIONS``
    is set, so the user's hint file is left untouched by default.

    Idempotent — skips if the marker is already present. Appends to an existing
    instruction file, or creates one. Returns True once the guidance is in place.
    """
    if not _serena_instructions_opt_in():
        return False
    try:
        root = _instruction_write_root(file_path)
        if root is not None:
            fsutil.check_write_path(file_path, root=root)
    except OSError as exc:
        click.echo(f"  Warning: refusing to update {file_path}: {exc}", err=True)
        return False
    try:
        if file_path.exists():
            existing = _read_text(file_path)
            if _SERENA_MARKER in existing:
                if verbose:
                    click.echo(f"  Serena instructions already in {file_path.name}")
                return True
            _append_text(file_path, "\n\n" + SERENA_INSTRUCTIONS_BLOCK, root=root)
        else:
            if root is not None:
                fsutil.makedirs_confined(file_path.parent, root=root)
            else:
                file_path.parent.mkdir(parents=True, exist_ok=True)
            _write_text(file_path, SERENA_INSTRUCTIONS_BLOCK, root=root)
    except OSError as exc:
        click.echo(f"  Warning: refusing to update {file_path}: {exc}", err=True)
        return False

    click.echo(f"  Serena instructions injected into {file_path}")
    return True


def _serena_project_skip_reason(root: Path) -> str | None:
    """Why Serena's per-project setup must not run for *root* (None = proceed).

    ``$HOME`` is never a project: scanning it walks every unrelated tree
    (Downloads, VM images, network mounts) and would write ``project.yml`` into
    Serena's own ``~/.serena`` config directory. A linked git worktree (its
    top-level ``.git`` is a file, not a directory) is an ephemeral checkout that
    would pay for its own index at a path that soon disappears.

    A project with no ``.serena/project.yml`` is skipped because the pre-index
    cannot succeed there (#2938). ``serena project index`` auto-creates the file
    when it is missing, and that auto-creation calls
    ``ProjectConfig.autogenerate(interactive=True)``, which asks one ``[y/N]``
    question per additionally-detected language server. The CLI has no
    non-interactive switch; the only way to reach the silent branch is to pass
    ``--ls/--language`` explicitly, which means Headroom guessing the project's
    languages again — exactly the hand-maintained map removed below. Serena's
    MCP server generates that file itself (non-interactively) on first start and
    indexes lazily on demand, so the pre-index simply resumes from the next
    wrap onwards.
    """
    try:
        resolved = root.resolve()
        home = Path.home().resolve()
    except OSError:
        return None
    if resolved == home:
        return "$HOME is not a project"
    if (resolved / ".git").is_file():
        return "linked git worktree"
    if not (resolved / ".serena" / "project.yml").is_file():
        return "no .serena/project.yml yet — Serena will create it and index on demand"
    return None


#: Env knob for the launch-blocking pre-index. Unset (the default) means the
#: wrap does not wait at all: ``serena project index`` runs in the background
#: while the agent starts (#3436). A positive integer restores the pre-#3436
#: behaviour of blocking the launch for at most that many seconds.
_SERENA_INDEX_TIMEOUT_ENV = "HEADROOM_SERENA_INDEX_TIMEOUT"


def _resolve_serena_index_wait_seconds() -> int:
    """Seconds the launch may block on the pre-index (0 = do not wait).

    The pre-index used to be synchronous, so this knob sized a stall budget
    (#3093). On a directory holding several repositories no budget is big
    enough — the index cannot finish, so every launch waited the whole budget
    out and then threw the partial work away (#3436). The default is therefore
    now 0: the index runs in the background and the agent starts immediately.

    Setting the variable to a positive integer opts back into a blocking
    pre-index with that budget, which is the escape hatch for anyone who wants
    a warm cache before the first prompt (and the way to get the old behaviour
    back).

    A bad value is not fatal: the pre-index is best-effort, so an unusable
    setting falls back to the background default rather than aborting a launch
    that would otherwise succeed. It is reported unconditionally, because a
    knob that looks applied but is not is the failure #3093 was about.
    """
    raw = os.environ.get(_SERENA_INDEX_TIMEOUT_ENV, "").strip()
    if not raw:
        return 0

    wait_seconds: int | None
    try:
        wait_seconds = int(raw)
    except ValueError:
        wait_seconds = None
    if wait_seconds is None or wait_seconds <= 0:
        click.echo(
            f"  Serena: ignoring {_SERENA_INDEX_TIMEOUT_ENV}={raw!r} "
            f"(want a positive integer number of seconds) "
            "— indexing in the background instead"
        )
        return 0
    return wait_seconds


def _kill_serena_index_tree(proc: subprocess.Popen) -> None:
    """Kill *proc* and everything it spawned (best-effort, never raises).

    ``uvx`` is a launcher: it resolves the environment and then runs the real
    ``serena`` executable as a grandchild. Killing only the direct child leaves
    that grandchild alive and reparented to PID 1, so every timed-out pre-index
    leaked one process that never exits (#2938 — the same failure mode as #615
    and #880). The child is started in its own process group precisely so the
    whole tree can be signalled here.
    """
    if sys.platform == "win32":
        # Windows has no process groups to signal for an already-wedged child;
        # ``taskkill /T`` walks the tree by parent PID instead. ``/F`` because a
        # process blocked in a read will not act on a graceful close request.
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    # Backstop: if the tree kill above did not land, at least the direct child
    # goes. Then reap so the parent does not leave a zombie behind, and close
    # the capture pipes we opened so the wrap does not carry stray fds into the
    # agent it is about to exec.
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass
    for stream in (proc.stdout, proc.stderr, proc.stdin):
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass


#: Handle on the background ``serena project index`` child, so the wrap can
#: stop it when the session ends instead of leaving it to grind on unowned.
_SERENA_INDEX_PROC: subprocess.Popen | None = None


def _stop_background_serena_index() -> None:
    """Stop the background pre-index when the wrap exits (best-effort).

    Registered with :mod:`atexit` rather than plumbed into ``_launch_tool``'s
    cleanup: the wrap stays alive as the agent's parent for the whole session,
    Ctrl-C is swallowed by ``_ignore_child_sigint``, and SIGTERM/SIGHUP raise
    ``SystemExit`` through ``_exit_on_signal`` (#3205), so every ordinary exit
    path unwinds normally and runs this.

    Killing a half-finished index is cheap: ``serena project index`` flushes
    its caches every 30s while it runs, and ``request_document_symbols`` skips
    files whose content hash it has already cached, so the next wrap resumes
    roughly where this one stopped instead of starting over.
    """
    global _SERENA_INDEX_PROC

    proc, _SERENA_INDEX_PROC = _SERENA_INDEX_PROC, None
    if proc is None:
        return
    try:
        if proc.poll() is not None:  # already finished — nothing to kill
            return
    except Exception:
        return
    _kill_serena_index_tree(proc)


def _index_serena_project(*, verbose: bool = False) -> None:
    """Warm Serena's symbol cache for the current project (non-fatal).

    Runs ``serena project index`` (the same ``uvx --from serena-agent`` launch
    used to start the MCP server) in the project directory so the first symbol
    query is not paying for a cold index. Serena also indexes lazily on demand,
    so any failure here is survivable.

    This does **not** block the launch (#3436). The index used to run
    synchronously, which meant a directory holding several repositories waited
    out the whole stall budget on every single launch and then threw the
    partial work away — no budget is large enough there, because the per-file
    cost is a language server rebuilding its workspace view for a root it
    cannot resolve. The child is started and left to run alongside the agent;
    Serena's MCP server serves symbol queries from whatever is cached, and
    indexes the rest on demand, while it warms.
    ``HEADROOM_SERENA_INDEX_TIMEOUT`` opts back into a bounded blocking wait.

    Three guards keep the child harmless:

    * ``stdin`` is ``DEVNULL``. Serena prompts when it has to auto-create
      ``project.yml``, and because its output is redirected the question never
      reaches the terminal — an inherited stdin turned that into a silent hang
      (#2938). EOF makes it fail in about a second instead.
      ``_serena_project_skip_reason`` already keeps us out of that state; this
      is the belt-and-braces half, and it covers any future Serena prompt too.
    * ``stdout``/``stderr`` are ``DEVNULL`` rather than pipes. Nothing drains
      them once the wrap stops waiting, and the indexer writes a progress line
      per file, so a pipe would fill its buffer and wedge the child for good.
      Serena records its own failures in ``.serena/logs/indexing.txt``.
    * The child gets its own process group, both so a terminal Ctrl-C aimed at
      the agent does not reach it and so ``_kill_serena_index_tree`` can take
      out the ``uvx`` grandchild rather than orphaning it (#2938).
    """
    global _SERENA_INDEX_PROC

    uvx_bin = which_outside_cwd("uvx")
    if uvx_bin is None:
        if verbose:
            click.echo("  Serena: uvx not found — skipping pre-index")
        return

    wait_seconds = _resolve_serena_index_wait_seconds()

    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
        "cwd": str(Path.cwd()),
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(
            [
                str(uvx_bin),
                # PyPI (prebuilt wheels), not the git source that fails to build
                # under proot-based filesystems (#2871).
                "--from",
                "serena-agent",
                "serena",
                "project",
                "index",
            ],
            **popen_kwargs,
        )
    except Exception as e:
        if verbose:
            click.echo(f"  Serena: pre-index skipped ({e})")
        return

    if wait_seconds <= 0:
        _SERENA_INDEX_PROC = proc
        atexit.register(_stop_background_serena_index)
        click.echo("  Serena: indexing project in the background (symbol tools work meanwhile)")
        return

    # Opted back into a blocking pre-index. Announce the wait: indexing a large
    # repo legitimately takes minutes and the output is redirected, so without
    # this line the wrap looks hung.
    click.echo(f"  Serena: pre-indexing project (waiting up to {wait_seconds}s)…")
    try:
        proc.wait(timeout=wait_seconds)
    except subprocess.TimeoutExpired:
        _kill_serena_index_tree(proc)
        click.echo("  Serena: pre-index timed out (will index on demand)")
        return
    except Exception as e:
        _kill_serena_index_tree(proc)
        if verbose:
            click.echo(f"  Serena: pre-index skipped ({e})")
        return

    if proc.returncode == 0:
        click.echo("  Serena: project pre-indexed (symbol cache warmed)")
    elif verbose:
        click.echo(
            f"  Serena: pre-index failed (exit {proc.returncode}; "
            f"see .serena/logs/ for Serena's own log)"
        )


def _setup_serena_mcp(
    registrar: Any, *, context: str, verbose: bool = False, force: bool = False
) -> None:
    """Register Serena MCP with the given agent (idempotent).

    A prior ``headroom wrap`` may have persisted a Serena entry built from an
    older spec — e.g. before ``--open-web-dashboard False`` was added to
    suppress the dashboard popup (#1003). ``register_server`` returns
    ``MISMATCH`` and refuses to overwrite a differing entry unless forced, so
    on its own a re-wrap leaves already-wrapped users stuck on the stale spec
    (and the popup) forever. When the ledger proves the entry currently in the
    config is one Headroom installed, force-update it to the current spec. A
    user-managed Serena (absent from our ledger) is left untouched and the
    mismatch is reported as before.
    """
    from headroom.mcp_registry import build_serena_spec, format_result
    from headroom.mcp_registry.base import RegisterStatus
    from headroom.mcp_registry.ledger import headroom_installed_matching, record_install

    ownership_key = getattr(registrar, "ownership_key", lambda name: name)("serena")

    if not registrar.detect():
        if verbose:
            click.echo(f"  Serena MCP: {registrar.display_name} not detected — skipping")
        return

    if which_outside_cwd("uvx") is None:
        click.echo("  Serena MCP: uvx not found — install uv/uvx to enable Serena; skipping")
        return

    # Serena is a real launch now — make sure it won't pop a browser tab.
    _ensure_serena_dashboard_disabled(verbose=verbose)

    spec = build_serena_spec(context)
    result = registrar.register_server(spec, force=force)
    owned_drift = (
        result.status == RegisterStatus.MISMATCH
        and not force
        and headroom_installed_matching(
            registrar.name, registrar.get_server("serena"), ownership_key=ownership_key
        )
    )

    # Migrate a stale Headroom-installed entry. register_server won't overwrite
    # a differing spec without force, so an older Headroom Serena entry would
    # otherwise persist across re-wraps. Force-update it only when the ledger
    # proves Headroom installed the entry that's currently on disk — never a
    # user-managed Serena.
    if result.status == RegisterStatus.MISMATCH and not force and owned_drift:
        result = registrar.register_server(spec, force=True)
        if result.status == RegisterStatus.REGISTERED:
            click.echo("  Serena MCP: migrated previously-installed entry to current spec")

    # Retire the machine-wide entry once the project-scoped one is in place.
    # Must run before record_install below: the ledger still holds the
    # fingerprint of the entry that was installed globally, which is how we
    # recognise it as ours.
    if result.ok:
        _retire_user_scope_serena(registrar)

    if result.status == RegisterStatus.REGISTERED:
        record_install(registrar.name, spec, ownership_key=ownership_key)

    line = format_result(
        registrar.name,
        result,
        label="Serena MCP",
        verbose=verbose,
        overwrite_hint=(
            "run headroom wrap again"
            if owned_drift
            else "run headroom mcp reconcile --adopt"
            if registrar.name == "claude"
            else "update or remove the existing serena MCP entry, then rerun headroom wrap"
        ),
        restart_hint=f"restart {registrar.display_name} if it was already running",
    )
    if line is not None:
        click.echo(line)

    # Say where it landed, so the scope is discoverable without reading docs.
    # Only on an actual write (or in verbose): re-wraps should stay quiet.
    if result.status == RegisterStatus.REGISTERED or verbose:
        _echo_serena_scope_note(registrar)

    # Serena is the active engine here (we passed the detect/uvx guards): steer
    # the agent toward symbol-level tools, then warm the symbol cache. Both are
    # best-effort and non-fatal, and neither blocks the launch: the pre-index
    # runs alongside the agent and is stopped when the wrap exits (#3436). See
    # ``_index_serena_project`` for the guards on that child process.
    #
    # Headroom no longer writes ``.serena/project.yml`` language scoping. Serena
    # determines the project's languages itself during
    # ``ProjectConfig.autogenerate`` (``_determine_project_language_servers``),
    # and it records them under ``language_servers`` — ``languages`` is a legacy
    # name it migrates via ``RENAMED_FIELDS``. Our scoping therefore no-op'd on
    # any Serena-generated project.yml (wrong key, block-style list) and only did
    # anything when it created the file itself, which is the same partial-config
    # trap as #2674 — and skipped the ``project.local.yml`` sidecar Serena writes
    # alongside. Letting Serena own that file removes a hand-maintained ext→
    # language map that duplicated its detection.
    _inject_serena_instructions(_serena_instruction_file(registrar), verbose=verbose)
    skip_reason = _serena_project_skip_reason(Path.cwd())
    if skip_reason is not None:
        if verbose:
            click.echo(f"  Serena: skipping pre-index ({skip_reason})")
        return
    _index_serena_project(verbose=verbose)


def _echo_serena_scope_note(registrar: Any) -> None:
    """Tell the user which sessions the Serena entry will load in."""
    from headroom.mcp_registry.claude import SCOPE_LOCAL, SCOPE_USER

    scope = getattr(registrar, "scope", None)
    if scope == SCOPE_LOCAL:
        click.echo(
            "    scoped to this project — pass --code-memory-scope user to register it "
            "for every Claude Code session"
        )
    elif scope == SCOPE_USER:
        click.echo(
            "    registered for every Claude Code session on this machine "
            "(--code-memory-scope user)"
        )


def _retire_user_scope_serena(registrar: Any) -> None:
    """Remove a machine-wide Serena entry left by a pre-#2787 wrap.

    Headroom used to register Serena at Claude Code's user scope, where a
    Serena that fails to start breaks *every* Claude Code session on the
    machine — including projects that were never wrapped (#2783). Now that the
    entry is written per project, the global one is redundant, so an upgrading
    user gets it cleaned up on their next wrap instead of carrying the blast
    radius forever.

    Only entries the ledger proves Headroom installed are removed; a Serena the
    user registered globally themselves is left exactly where it is. No-ops for
    registrars without scopes (Codex, Grok, OpenCode) and when the user asked
    for user scope explicitly.
    """
    from headroom.mcp_registry.claude import SCOPE_LOCAL, SCOPE_USER
    from headroom.mcp_registry.ledger import clear_install, headroom_installed_matching

    if getattr(registrar, "scope", None) != SCOPE_LOCAL:
        return
    try:
        global_entry = registrar.get_server("serena", scope=SCOPE_USER)
    except TypeError:  # registrar predates scoped reads
        return
    if not headroom_installed_matching(registrar.name, global_entry):
        return
    if registrar.unregister_server("serena", scope=SCOPE_USER):
        # Clear the legacy ledger record along with the config entry it
        # authorized — otherwise its fingerprint outlives the migration and
        # can later be mistaken for proof that Headroom owns a same-named
        # entry the user installs globally themselves.
        clear_install(registrar.name, "serena")
        click.echo(
            "  Serena MCP: removed the machine-wide entry an earlier wrap installed "
            "(it now loads only in this project)"
        )


def _remove_headroom_installed_serena_mcp(registrar: Any) -> str:
    """Remove Serena MCP only if the ledger proves Headroom installed it."""
    from headroom.mcp_registry.ledger import clear_install, headroom_installed_matching

    # Claude can own one Serena entry per project plus a legacy user entry.
    # Examine each relevant scope independently: an unscoped delete would
    # remove entries whose scope-specific ledger record did not authorize it.
    if hasattr(registrar, "ownership_key"):
        from headroom.mcp_registry.claude import SCOPE_LOCAL, SCOPE_USER

        found_owned = False
        for scope in (SCOPE_LOCAL, SCOPE_USER):
            current = registrar.get_server("serena", scope=scope)
            ownership_key = registrar.ownership_key("serena", scope=scope)
            if current is None:
                # Nothing left to protect — an ownership record must not
                # outlive the entry it authorized.
                clear_install(registrar.name, "serena", ownership_key=ownership_key)
                continue
            if not headroom_installed_matching(
                registrar.name, current, ownership_key=ownership_key
            ):
                continue
            found_owned = True
            if not registrar.unregister_server("serena", scope=scope):
                return "failed"
            clear_install(registrar.name, "serena", ownership_key=ownership_key)
        return "removed" if found_owned else "not_headroom_owned"

    current = registrar.get_server("serena")
    if not headroom_installed_matching(registrar.name, current):
        return "not_headroom_owned"
    if registrar.unregister_server("serena"):
        clear_install(registrar.name, "serena")
        return "removed"
    return "failed"


def _disable_serena_mcp(registrar: Any, *, verbose: bool = False, explicit: bool = True) -> None:
    """Actively disable a Headroom-installed Serena entry, not merely skip it.

    Serena used to be registered by default, so a prior ``headroom wrap``
    persists a ``serena`` entry into the agent's MCP config; the agent then
    keeps launching Serena on startup. Just *skipping* registration on a later
    run leaves that stale entry in place — so this removes the entry Headroom
    installed. A user-managed Serena (absent from our ledger) is left
    untouched, and only reported when the user opted out (``explicit``) or
    asked for ``verbose`` output — otherwise every default wrap would say so.
    """
    reason = (
        "--code-memory none / HEADROOM_CODE_MEMORY=none"
        if explicit
        else "Serena is now off by default; pass --code-memory serena to keep it"
    )
    if not registrar.detect():
        if verbose:
            click.echo(f"  Serena MCP: {registrar.display_name} not detected — skipping")
        return

    if registrar.get_server("serena") is None:
        if verbose:
            click.echo(f"  Skipping Serena MCP ({reason})")
        return

    status = _remove_headroom_installed_serena_mcp(registrar)
    if status == "removed":
        click.echo(f"  Removed previously-installed Serena MCP ({reason})")
        click.echo(f"    restart {registrar.display_name} if it was already running")
    elif status == "not_headroom_owned":
        if explicit or verbose:
            click.echo(
                "  Serena MCP is present but user-managed — leaving it in place "
                "(Headroom only removes entries it installed)"
            )
    else:  # "failed"
        click.echo(
            "  Serena MCP: removal failed — remove the 'serena' entry from your MCP config manually"
        )


# ======================================================================# tokensave — retired; Serena replaced it. The helpers below only clean up a
# tokensave entry a prior release installed, so upgrading users stop launching it.
# ======================================================================


def _remove_headroom_installed_tokensave_mcp(registrar: Any) -> str:
    """Remove the tokensave MCP entry only if the ledger proves Headroom installed it."""
    from headroom.mcp_registry.ledger import clear_install, headroom_installed_matching

    # Headroom only ever installed tokensave machine-wide: it was retired before
    # #2787 introduced project scope, so its ledger key is the pre-scope (user
    # scope) one. Pin the ownership check and the delete to that scope — an
    # unscoped delete now also takes the project entry, which no ledger record
    # authorizes, and an unscoped read lets a project entry shadow ours.
    at_user_scope: dict[str, Any] = {}
    if hasattr(registrar, "ownership_key"):  # Claude; the others have no scopes
        from headroom.mcp_registry.claude import SCOPE_USER

        at_user_scope = {"scope": SCOPE_USER}

    current = registrar.get_server("tokensave", **at_user_scope)
    if not headroom_installed_matching(registrar.name, current):
        return "not_headroom_owned"
    if registrar.unregister_server("tokensave", **at_user_scope):
        clear_install(registrar.name, "tokensave")
        return "removed"
    return "failed"


def _disable_tokensave_mcp(registrar: Any, *, verbose: bool = False) -> None:
    """Remove a Headroom-installed tokensave MCP entry left by a prior release.

    tokensave was retired in favour of Serena. On upgrade we actively remove the
    stale ``tokensave`` entry so the agent stops launching it, and point the user
    at the leftover on-disk artifacts (we never delete files for them). A
    user-managed entry (absent from our ledger) is reported but left in place.
    """
    if not registrar.detect():
        if verbose:
            click.echo(f"  tokensave MCP: {registrar.display_name} not detected — skipping")
        return

    if registrar.get_server("tokensave") is None:
        return

    status = _remove_headroom_installed_tokensave_mcp(registrar)
    if status == "removed":
        click.echo("  Removed retired tokensave MCP (replaced by Serena)")
        click.echo(f"    restart {registrar.display_name} if it was already running")
        click.echo(
            "    leftover files are safe to delete: the 'tokensave' binary in "
            "~/.local/bin and any '.tokensave/' folder in your projects"
        )
    elif status == "not_headroom_owned":
        click.echo(
            "  tokensave MCP is present but user-managed — leaving it in place "
            "(Headroom only removes entries it installed)"
        )
    else:  # "failed"
        click.echo(
            "  tokensave MCP: removal failed — remove the 'tokensave' entry "
            "from your MCP config manually"
        )


def _code_memory_opted_out(kwargs: dict[str, Any]) -> bool:
    """Whether 'none' was chosen explicitly rather than reached by default."""
    return bool(os.environ.get(_CODE_MEMORY_ENV, "").strip() or kwargs.get("no_serena"))


def _setup_coding_compressor(registrar: Any, *, serena_context: str, **kwargs: Any) -> None:
    """Set up the code-memory MCP, selected via ``--code-memory`` (default none).

    Selection (see :func:`_resolve_code_memory`):

    * ``none`` (default) — register nothing; remove a Serena entry Headroom installed.
    * ``serena`` — register Serena (offline, symbol-level).

    Either way, any Headroom-installed ``tokensave`` entry from a prior release
    is removed (tokensave was retired in favour of Serena). The deprecated
    ``--serena`` / ``--no-serena`` flags map into the selector; user-managed MCP
    entries are always left untouched (ledger).
    """
    force = bool(kwargs.get("force"))
    verbose = bool(kwargs.get("verbose"))
    selection = _resolve_code_memory(kwargs)

    # Retire any tokensave entry a prior release installed, whatever the selection.
    _disable_tokensave_mcp(registrar, verbose=verbose)

    if selection == _CODE_MEMORY_NONE:
        _disable_serena_mcp(registrar, verbose=verbose, explicit=_code_memory_opted_out(kwargs))
        return

    _setup_serena_mcp(registrar, context=serena_context, verbose=verbose, force=force)


_CBM_MCP_SERVER_NAME = "codebase-memory-mcp"


# Memory MCP markers
_MEMORY_MCP_MARKER = "# --- Headroom memory MCP (auto-injected) ---"
_MEMORY_MCP_END = "# --- end Headroom memory ---"
_MEMORY_AGENTS_MARKER = "<!-- headroom:memory-instructions -->"

# Codex config injection markers
_CODEX_TOP_LEVEL_MARKER = "# --- Headroom proxy (auto-injected by headroom wrap codex) ---"
_CODEX_END_MARKER = "# --- end Headroom ---"
_CODEX_MCP_MARKER = "# --- Headroom MCP server ---"
_CODEX_MCP_END = "# --- end Headroom MCP server ---"
# File name used for the pre-wrap snapshot of the Codex config file.  The
# snapshot lets `headroom unwrap codex` restore the exact prior state, even
# if the user had their own `model_provider` / `[model_providers.*]` config
# before running wrap.
_CODEX_CONFIG_BACKUP_SUFFIX = ".headroom-backup"


def _codex_home_dir() -> Path:
    """Return Codex's config directory, respecting ``CODEX_HOME`` when set."""
    from headroom.install.paths import codex_home_dir

    return codex_home_dir()


def _codex_profile_from_args(codex_args: tuple[str, ...]) -> str | None:
    """Return the profile selected by Codex CLI arguments, if any."""
    for index, argument in enumerate(codex_args):
        if argument.startswith("--profile="):
            return argument.partition("=")[2]
        if argument in {"--profile", "-p"} and index + 1 < len(codex_args):
            return codex_args[index + 1]
    return None


def _codex_model_provider_from_args(codex_args: tuple[str, ...]) -> str | None:
    """Return the last top-level model_provider CLI override, if present."""
    provider: str | None = None
    for index, argument in enumerate(codex_args):
        override: str | None = None
        if argument.startswith("--config=") or argument.startswith("-c="):
            override = argument.partition("=")[2]
        elif argument in {"--config", "-c"} and index + 1 < len(codex_args):
            override = codex_args[index + 1]
        if override is None:
            continue
        key, separator, value = override.partition("=")
        if separator and key.strip() == "model_provider":
            provider = value.strip().strip("\"'")
    return provider


def _codex_toml_value(value: Any) -> str:
    """Serialize values accepted by Codex's TOML command-line overrides."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    raise TypeError(f"unsupported Codex config override: {type(value).__name__}")


_CODEX_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _codex_dotted_key(*parts: str) -> str:
    """Dotted ``--config`` key with segments bare wherever possible.

    Codex's override parser (observed on 0.144.x) matches dotted segments
    literally and silently ignores quoted ones, so quoting every segment made
    the whole override a no-op and traffic bypassed the proxy (#2358). Quote
    only segments that are not valid TOML bare keys (e.g. a provider name
    containing a dot), where bare emission would corrupt the path.
    """
    return ".".join(
        part if _CODEX_BARE_KEY_RE.fullmatch(part) else json.dumps(part) for part in parts
    )


_CODEX_EMBEDDED_MODE_NOTE = (
    "Note: session-scoped routing runs Codex without its shared background server "
    "(embedded mode). To keep the shared server, route through Codex config instead: "
    "run `headroom init codex` (or `headroom init -g codex`) once, then start `codex` directly."
)


def _codex_session_launch_settings(
    *, port: int, codex_args: tuple[str, ...], environ: dict[str, str]
) -> tuple[tuple[str, ...], dict[str, str], list[str]]:
    """Build process-local routing while preserving the selected provider id."""
    config_file, _ = _codex_config_paths()
    try:
        config = loads_codex_config(_read_text(config_file)) if config_file.exists() else {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise click.ClickException(
            f"could not read Codex config for session routing: {exc}"
        ) from exc

    profile_name = _codex_profile_from_args(codex_args)
    profiles = config.get("profiles", {})
    profile = profiles.get(profile_name, {}) if profile_name and isinstance(profiles, dict) else {}
    provider = _codex_model_provider_from_args(codex_args) or (
        profile.get("model_provider")
        if isinstance(profile, dict) and profile.get("model_provider")
        else config.get("model_provider", "openai")
    )
    provider = str(provider)

    project = _project_name_from_cwd()
    proxy_url = _with_project_prefix(f"http://127.0.0.1:{port}/v1", project)
    overrides: list[str] = []
    env = dict(environ)
    display = [f"OPENAI_BASE_URL={proxy_url}"]
    env["OPENAI_BASE_URL"] = proxy_url

    if provider == "openai":
        overrides.append(f"openai_base_url={_codex_toml_value(proxy_url)}")
    else:
        providers = config.get("model_providers", {})
        provider_config = providers.get(provider) if isinstance(providers, dict) else None
        if not isinstance(provider_config, dict):
            raise click.ClickException(
                f"Codex provider {provider!r} cannot be redirected without changing its identity"
            )
        upstream = provider_config.get("base_url")
        if not isinstance(upstream, str) or not upstream.strip():
            raise click.ClickException(
                f"Codex custom provider {provider!r} has no upstream base_url"
            )
        prefix = ("model_providers", provider)
        overrides.extend(
            (
                f"{_codex_dotted_key(*prefix, 'base_url')}={_codex_toml_value(proxy_url)}",
                f"{_codex_dotted_key(*prefix, 'supports_websockets')}="
                f"{str(codex_supports_websockets(environ)).lower()}",
            )
        )
        env[_UPSTREAM_BASE_URL_ENV_VAR] = upstream.rstrip("/")
        display.append(f"{_UPSTREAM_BASE_URL_ENV_VAR}={upstream.rstrip('/')}")
        overrides.append(
            f"{_codex_dotted_key(*prefix, 'env_http_headers', _UPSTREAM_BASE_URL_HEADER_NAME)}="
            f"{_codex_toml_value(_UPSTREAM_BASE_URL_ENV_VAR)}"
        )

    if project and "HEADROOM_PROJECT" not in env:
        env["HEADROOM_PROJECT"] = project
    # Routing is passed as ``--config`` so it stays scoped to this process, and
    # Codex runs any session with command-line overrides in embedded mode,
    # without its shared background server (#3888). Say so up front, and point
    # at the persistent alternative that leaves the shared server in play.
    display.append(_CODEX_EMBEDDED_MODE_NOTE)
    config_args = tuple(item for override in overrides for item in ("--config", override))
    return (*config_args, *codex_args), env, display


def _offer_dangling_codex_recovery(active_home: Path) -> None:
    """Offer recovery before an interactive wrap creates more Codex state."""
    if not sys.stdin.isatty():
        return
    from headroom.providers.codex.recovery import (
        discover_dangling_homes,
        recover_codex_home,
    )

    candidates = [path for path in discover_dangling_homes() if path != active_home]
    if not candidates:
        return
    click.echo("\nFound Codex state left by an earlier Headroom temporary home:")
    for candidate in candidates:
        click.echo(f"  {candidate}")
    if not click.confirm(
        "Back up both homes and recover this state before launching Codex?",
        default=True,
    ):
        click.echo("Skipped recovery. Run `headroom recover codex` to recover it later.")
        return
    for candidate in candidates:
        report = recover_codex_home(source=candidate, target=active_home)
        click.echo(f"Recovered Codex state. Backup retained at {report.backup_dir}")


def _codex_config_paths() -> tuple[Path, Path]:
    """Return ``(config_file, backup_file)`` paths for the Codex TOML config."""
    config_dir = _codex_home_dir()
    config_file = config_dir / "config.toml"
    backup_file = config_dir / f"config.toml{_CODEX_CONFIG_BACKUP_SUFFIX}"
    return config_file, backup_file


def _strip_codex_headroom_blocks(
    content: str,
    *,
    remove_mcp: bool = False,
    remove_named_mcp: bool = True,
    remove_root_routing: bool = True,
) -> str:
    """Remove all Headroom-managed blocks from a Codex ``config.toml`` string.

    Returns the cleaned content.  Safe to call on content that never contained
    any markers — it will be returned effectively unchanged (only trailing
    whitespace is normalized).

    ``remove_root_routing=False`` keeps root routing keys, for a file Headroom
    only added an MCP server to: a loopback ``openai_base_url`` is the user's.
    """
    import re

    from headroom.providers.codex.config_toml import remove_marked_block

    def _remove_marker_span(text: str, start_marker: str, end_marker: str) -> str:
        while start_marker in text and end_marker in text:
            start = text.index(start_marker)
            end_idx = text.index(end_marker, start)
            if end_idx < start:
                break
            end = end_idx + len(end_marker)
            text = text[:start].rstrip("\n") + "\n" + text[end:].lstrip("\n")
        text = text.replace(start_marker + "\n", "")
        text = text.replace(end_marker + "\n", "")
        return text

    # Remove any top-level-marker → end-marker span, possibly repeated.
    content = _remove_marker_span(content, _CODEX_TOP_LEVEL_MARKER, _CODEX_END_MARKER)

    if remove_mcp:
        # Remove Headroom-managed MCP blocks written by `wrap codex`.
        # Tables Codex added inside a block since then are the user's and stay.
        blocks = [
            ("headroom", _CODEX_MCP_MARKER, _CODEX_MCP_END),
            ("headroom_memory", _MEMORY_MCP_MARKER, _MEMORY_MCP_END),
        ]
        if remove_named_mcp:
            blocks += [
                (
                    name,
                    f"# --- Headroom MCP server: {name} ---",
                    f"# --- end Headroom MCP server: {name} ---",
                )
                for name in re.findall(r"(?m)^# --- Headroom MCP server: ([^\n]+) ---$", content)
            ]
        for name, start_marker, end_marker in blocks:
            content = remove_marked_block(
                content, start_marker, end_marker, table=("mcp_servers", name)
            )

    # Strip any leftover top-level keys that older (or crashed) versions of
    # `wrap codex` may have written outside the marker block. Root only:
    # [profiles.*] overrides are the user's.
    from headroom.cli.init import _strip_codex_root_routing_orphans

    if remove_root_routing:
        content = _strip_codex_root_routing_orphans(content)

    # Remove an orphaned local-proxy provider structurally. Text-level table
    # matching cannot safely distinguish comments, multiline strings, and
    # arrays of tables from a provider's body.
    import tomlkit

    try:
        document = tomlkit.parse(content)
    except tomlkit.exceptions.ParseError:
        pass
    else:
        providers = document.get("model_providers")
        if isinstance(providers, MutableMapping):
            provider = providers.get("headroom")
            base_url = provider.get("base_url") if isinstance(provider, Mapping) else None
            if isinstance(base_url, str) and re.fullmatch(r"http://127\.0\.0\.1:\d+/v1", base_url):
                del providers["headroom"]
                content = tomlkit.dumps(document)

    return content.lstrip("\n").rstrip() + "\n" if content.strip() else ""


# Top-level bare keys we redirect to headroom values when the user already
# has them set.  Match the entire line (including any trailing comment) so
# we can rewrite it cleanly.  Bare keys must precede any [section] in TOML,
# so a `^` anchor combined with `^[ \t]*key` is sufficient — table lines
# start with `[`, not with the key name.
_REDIRECTABLE_KEYS: tuple[str, ...] = ("model_provider", "openai_base_url")


def _strip_existing_codex_headroom_provider_table(content: str) -> str:
    """Remove a legacy Headroom provider table without touching other TOML.

    ``tomlkit`` identifies tables structurally, preserving comments, string
    values, and arrays of tables that text-level table-boundary matching can
    mistake for provider content. The injector owns this provider name, so an
    existing table is replaced by the current Headroom configuration.
    """
    import tomlkit

    try:
        document = tomlkit.parse(content)
    except tomlkit.exceptions.ParseError:
        return content

    providers = document.get("model_providers")
    if not isinstance(providers, MutableMapping):
        return content
    provider = providers.get("headroom")
    if not isinstance(provider, Mapping):
        return content
    del providers["headroom"]
    return str(tomlkit.dumps(document))


def _strip_existing_codex_memory_mcp_table(content: str) -> str:
    """Remove an unmarked memory MCP table without text-level TOML parsing.

    TOMLKit resolves quoted keys and finds table boundaries structurally, so
    comments, multiline strings, and arrays of tables remain untouched.
    Invalid source TOML is deliberately left unchanged; the caller validates
    its complete generated candidate before it can overwrite the file.
    """
    import tomlkit

    try:
        document = tomlkit.parse(content)
    except tomlkit.exceptions.ParseError:
        return content

    mcp_servers = document.get("mcp_servers")
    if not isinstance(mcp_servers, MutableMapping) or "headroom_memory" not in mcp_servers:
        return content

    del mcp_servers["headroom_memory"]
    return str(tomlkit.dumps(document))


def _redirect_existing_top_level_keys(content: str, port: int) -> str:
    """Rewrite user-defined top-level keys so wrap does not create duplicates.

    Codex's ``config.toml`` rejects duplicate top-level keys (TOML spec),
    which would break ``codex`` startup after ``headroom wrap codex`` runs
    on a config that already declares its own ``model_provider`` or
    ``openai_base_url``.

    For each redirectable key, if the user's line already sets it, replace
    the value with the headroom one and append ``# was: <original-value>``
    so the user can still see and recover their previous setting.  The
    snapshot taken in ``_snapshot_codex_config_if_unwrapped`` ensures the
    pre-wrap file can be restored byte-for-byte on ``headroom unwrap
    codex``.

    Returns the modified content.  If no redirectable keys are present,
    the content is returned unchanged and the caller should fall back to
    prepending the marker-delimited top-level block (current behavior).
    """
    import re  # local import to match the module's existing convention

    if not content.strip():
        return content

    def _make_replacer(current_key: str, current_port: int) -> Callable[[re.Match[str]], str]:
        def _replace(match: re.Match[str]) -> str:
            original_value = match.group("value")
            if current_key == "model_provider":
                new_value = "headroom"
            else:  # openai_base_url
                new_value = f"http://127.0.0.1:{current_port}/v1"
            if original_value == new_value:
                return match.group(0)
            # Keep the user's original value in a trailing comment so they
            # can see what was changed.  This is metadata, not a TOML
            # duplicate.
            return f'{current_key} = "{new_value}"  # was: {original_value}'

        return _replace

    # Only root assignments: the same keys inside [profiles.*] tables or a
    # multi-line inline ``profiles = {`` table are the user's per-profile routing.
    lines = split_toml_lines(content, keepends=True)
    root_lines = sorted(root_assignment_lines(content))
    for key in _REDIRECTABLE_KEYS:
        pattern = re.compile(rf'[ \t]*{re.escape(key)}[ \t]*=[ \t]*"(?P<value>[^"\n]*)"[^\n]*')
        replace = _make_replacer(key, port)
        for index in root_lines:
            match = pattern.match(lines[index])
            if match:
                lines[index] = replace(match) + lines[index][match.end() :]
                break
    return "".join(lines)


def _has_redirectable_top_level_key(content: str, key: str) -> bool:
    """Return True if ``content`` declares ``key = "..."`` as a top-level key."""
    import re  # local import to match the module's existing convention

    pattern = re.compile(rf'[ \t]*{key}[ \t]*=[ \t]*"[^"\n]*"')
    lines = split_toml_lines(content, keepends=True)
    return any(pattern.match(lines[index]) for index in root_assignment_lines(content))


def _codex_config_has_headroom_markers(content: str) -> bool:
    """Return whether a Codex config already contains wrap-owned markers."""
    managed_markers = (
        _CODEX_TOP_LEVEL_MARKER,
        _CODEX_END_MARKER,
        _CODEX_MCP_MARKER,
        _MEMORY_MCP_MARKER,
    )
    return any(marker in content for marker in managed_markers)


def _read_codex_config(path: Path) -> str:
    """Read a Codex config without a leading byte-order mark.

    Some editors add one on save. It would hide a marker on the first line, which
    is where init's provider block starts when init created the file.
    """
    return _read_text(path).removeprefix("\ufeff")


def _refuse_broken_codex_config() -> None:
    """Stop unwrap when a typo hides Headroom's blocks in the file it would clean.

    Codex cannot load such a file either. Changing nothing keeps the hooks and
    the routing together until the user has fixed it.
    """
    from headroom.providers.codex.config_toml import broken_value_hiding_marker

    config_file, backup_file = _codex_config_paths()
    source = backup_file if backup_file.exists() else config_file
    if not source.exists():
        return
    hiding = broken_value_hiding_marker(_read_codex_config(source))
    if hiding is not None:
        line, error = hiding
        raise click.ClickException(
            f"{source} is not valid TOML ({error}). A line that marks Headroom's settings is "
            f"inside the value that starts on line {line}, so they cannot be told apart from "
            "yours. Nothing was changed. Look for a missing quote or bracket on or above that "
            "line, then run `headroom unwrap codex` again."
        )


def _codex_config_is_routed(content: str) -> bool:
    """True when wrap, not just an MCP install, pointed this config at the proxy."""
    if _CODEX_TOP_LEVEL_MARKER in content or _CODEX_END_MARKER in content:
        return True
    try:
        return loads_codex_config(content).get("model_provider") == "headroom"
    except ValueError:
        return re.search(r'(?m)^[ \t]*model_provider[ \t]*=[ \t]*"headroom"', content) is not None


def _snapshot_codex_config_if_unwrapped(config_file: Path, backup_file: Path) -> None:
    """Snapshot ``config.toml`` to ``backup_file`` before the first injection.

    Called as the first step of every Headroom injection into Codex's
    ``config.toml``.  Guarantees that ``headroom unwrap codex`` can restore the
    user's original file byte-for-byte.

    Rules:

    * If the backup already exists, leave it alone — we only snapshot the
      *pre-wrap* state, so running wrap repeatedly must not clobber it.
    * If the config file doesn't exist yet, there's nothing to back up; unwrap
      will remove the file entirely instead of restoring a snapshot.
    * If the config already contains any Headroom-managed Codex marker, a wrap
      run is already active: do not snapshot the injected state.
    """
    if backup_file.exists():
        return
    if not config_file.exists():
        return
    try:
        content = _read_text(config_file)
    except OSError:
        return
    if _codex_config_has_headroom_markers(content):
        return
    backup_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_file, backup_file)


# Canonical casing for the proxy's per-project savings header (matched
# case-insensitively by headroom.proxy.project_context.PROJECT_HEADER).
_PROJECT_HEADER_NAME = "X-Headroom-Project"
_PROJECT_CWD_HEADER_NAME = "X-Headroom-Cwd"


def _project_name_from_cwd() -> str | None:
    """Project label for X-Headroom-Project: basename of the launch directory.

    Non-ASCII characters are percent-encoded (RFC 3986) so the header value
    stays within the visible-ASCII range required by RFC 7230.  The proxy
    decodes the value in sanitize_project_name before storing it.
    """
    name = Path.cwd().name.strip()
    if not name:
        return None
    return urllib.parse.quote(name, safe="-_.() ")


def _project_cwd_from_cwd() -> str | None:
    """Return the canonical launch directory for X-Headroom-Cwd.

    The full path is the collision-resistant project identity used by memory
    and CCR routing. Percent-encoding keeps the value valid in an HTTP header;
    the resolver decodes it before normalising and hashing the path.
    """
    cwd = str(Path.cwd().resolve()).strip()
    if not cwd:
        return None
    return urllib.parse.quote(cwd, safe="/:._-~()")


def _apply_project_header_env(env: dict[str, str]) -> None:
    """Inject project label and routing identity into custom headers.

    Claude Code reads ``ANTHROPIC_CUSTOM_HEADERS`` as newline-separated
    ``Name: value`` lines and attaches them to every API request; the
    Headroom proxy uses X-Headroom-Project for per-project savings
    attribution and X-Headroom-Cwd for collision-resistant memory/CCR
    routing. Existing user-supplied headers (any casing) always win — we
    never duplicate or overwrite them, and all other user headers are
    preserved by appending.
    """
    project = _project_name_from_cwd()
    if not project:
        return
    cwd = _project_cwd_from_cwd()
    existing = env.get("ANTHROPIC_CUSTOM_HEADERS")
    existing_names: set[str] = set()
    if existing:
        for line in existing.splitlines():
            name = line.split(":", 1)[0].strip()
            existing_names.add(name.lower())

    generated: list[str] = []
    if _PROJECT_HEADER_NAME.lower() not in existing_names:
        generated.append(f"{_PROJECT_HEADER_NAME}: {project}")
    if cwd and _PROJECT_CWD_HEADER_NAME.lower() not in existing_names:
        generated.append(f"{_PROJECT_CWD_HEADER_NAME}: {cwd}")
    if not generated:
        return

    env["ANTHROPIC_CUSTOM_HEADERS"] = (
        "\n".join([existing, *generated]) if existing else "\n".join(generated)
    )


# Read by proxy's workspace_registry.resolve_registered_cwd() to look up
# this session's registered cwd.
_SESSION_TOKEN_HEADER_NAME = "X-Headroom-Session-Token"


def _apply_session_token_header_env(env: dict[str, str], session_token: str) -> None:
    """Inject X-Headroom-Session-Token into ``ANTHROPIC_CUSTOM_HEADERS``.

    Mirrors :func:`_apply_project_header_env`. No "user override wins" case
    here -- the token is wrap-generated, not user-supplied.
    """
    if not session_token:
        return
    header_line = f"{_SESSION_TOKEN_HEADER_NAME}: {session_token}"
    existing = env.get("ANTHROPIC_CUSTOM_HEADERS")
    env["ANTHROPIC_CUSTOM_HEADERS"] = f"{existing}\n{header_line}" if existing else header_line


# Codex's own built-in providers plus Headroom's injected one — never treated
# as a "custom upstream to preserve" by _detect_custom_codex_upstream_base_url.
_CODEX_BUILTIN_PROVIDER_NAMES = frozenset({"openai", "anthropic", "azure", "headroom"})

# Header carrying a preserved custom upstream (freemodel.dev, LiteLLM, vLLM,
# ...) so the proxy forwards to it instead of the hardcoded OpenAI default.
# Codex's env_http_headers only accepts an env-var *name* per header (not a
# literal value), so the detected URL is exported into this env var by the
# `wrap codex` launch path — see its use in `codex()` below.
_UPSTREAM_BASE_URL_HEADER_NAME = "X-Headroom-Base-Url"
_UPSTREAM_BASE_URL_ENV_VAR = "HEADROOM_CODEX_UPSTREAM_BASE_URL"


def _codex_custom_provider_base_urls(content: str) -> dict[str, str]:
    """Return ``{provider_name: base_url}`` for user-declared custom providers.

    Excludes Codex's built-ins (``openai``/``anthropic``/``azure``) and
    Headroom's own ``headroom`` table.  A table with no ``base_url`` line, or
    one already pointing at Headroom's own localhost proxy (a leftover from a
    prior wrap this pass hasn't stripped yet), is excluded too.
    """
    import re

    tables: dict[str, str] = {}
    for match in re.finditer(
        r"(?ms)^[ \t]*\[model_providers\.(?P<name>[^\]\s]+)\][ \t]*\n"
        r"(?P<body>.*?)(?=^[ \t]*\[|\Z)",
        content,
    ):
        name = match.group("name")
        if name in _CODEX_BUILTIN_PROVIDER_NAMES:
            continue
        base_match = re.search(
            r'(?m)^[ \t]*base_url[ \t]*=[ \t]*"(?P<url>[^"\n]*)"', match.group("body")
        )
        if not base_match:
            continue
        url = base_match.group("url").strip().rstrip("/")
        if not url or url.startswith(("http://127.0.0.1", "http://localhost")):
            continue
        tables[name] = url
    return tables


def _detect_custom_codex_upstream_base_url(content: str) -> str | None:
    """Return a user-configured custom provider ``base_url`` to preserve, if any.

    Codex lets users declare OpenAI-compatible gateways (LiteLLM, vLLM,
    freemodel.dev, ...) under ``[model_providers.<name>]`` and select one via
    the top-level ``model_provider`` key. Before this, ``headroom wrap codex``
    unconditionally pointed the proxy's upstream OpenAI route at
    ``api.openai.com``, silently discarding that selection — the user's
    gateway API key then gets sent to OpenAI, which rejects it (#1614).

    If the top-level ``model_provider`` names one of the detected custom
    tables, that selection wins unambiguously. This also covers the
    already-wrapped case: once wrap has run once, the top-level key reads
    ``model_provider = "headroom"  # was: <original>`` (see
    ``_redirect_existing_top_level_keys``), so the original selection is
    recovered from that trailing comment on re-wrap / port changes.

    Falls back to the sole candidate when exactly one custom table exists
    and there is no (or no matching) top-level selection — the common case
    from the bug report, where the table is declared but selection happens
    via ``--profile`` rather than a static top-level key. Returns ``None``
    when there are multiple, un-selected candidates (ambiguous — guessing
    wrong is worse than the prior default behavior) or none at all.
    """
    import re

    candidates = _codex_custom_provider_base_urls(content)
    if not candidates:
        return None

    selected = re.search(
        r'(?m)^[ \t]*model_provider[ \t]*=[ \t]*"(?P<name>[^"\n]*)"'
        r"(?:[ \t]*#[ \t]*was:[ \t]*(?P<was>[^\r\n]*))?",
        content,
    )
    if selected:
        was = (selected.group("was") or "").strip()
        chosen = was or selected.group("name")
        if chosen in candidates:
            return candidates[chosen]

    if len(candidates) == 1:
        return next(iter(candidates.values()))
    return None


def _inject_codex_provider_config(port: int) -> str | None:
    """Inject a Headroom model provider into Codex's config.toml.

    Two keys need to be in effect for the proxy to route all traffic:

    * ``model_provider = "headroom"`` — selects the custom provider for
      API-key mode traffic.
    * ``openai_base_url = "http://127.0.0.1:{port}/v1"`` — overrides the
      built-in ``openai`` provider's base URL.  This is the critical key for
      **subscription (ChatGPT plan) users**: Codex detects subscription auth
      and routes through the built-in ``openai`` provider regardless of
      ``model_provider``, so without this override it bypasses the proxy and
      hits ``https://chatgpt.com/backend-api/codex`` directly.

    If the user has not already declared these top-level keys, they are
    added in a marker-delimited block at the top of the file.  If the
    user *has* declared one or both, the existing lines are rewritten
    in place to the headroom values (with the previous value kept in a
    ``# was: …`` trailing comment) so the resulting file stays TOML-valid
    — TOML rejects duplicate top-level keys, which would break
    ``codex`` startup.

    Safe to call multiple times — the injected block is fully replaced on
    each call, so re-running with a different ``port`` updates the config.
    Before the first injection, the pre-wrap file is snapshotted to
    ``config.toml.headroom-backup`` so ``headroom unwrap codex``
    can restore it byte-for-byte.

    Returns the custom upstream ``base_url`` preserved from an existing
    ``[model_providers.*]`` table, if one was detected (#1614); ``None``
    otherwise. Callers that go on to launch Codex should export this value
    into ``HEADROOM_CODEX_UPSTREAM_BASE_URL`` (the injected
    ``env_http_headers`` entry maps it to the ``X-Headroom-Base-Url`` header,
    which the proxy's OpenAI HTTP handlers honor over the hardcoded
    ``api.openai.com`` default) — see its use in ``codex()`` below.
    """
    config_file, backup_file = _codex_config_paths()
    config_dir = config_file.parent
    # Never repoint an existing headroom provider to another port silently: a
    # different live proxy (or a persistent install) may own the old route.
    warn_codex_provider_port_change(config_file, port)

    # Detect an existing custom OpenAI-compatible provider BEFORE building the
    # injected block below, so it can be preserved as the upstream the proxy
    # forwards to instead of silently rerouting to api.openai.com (#1614).
    # Best-effort: any read/parse failure just means nothing is preserved,
    # matching prior behavior.
    custom_upstream_base_url: str | None = None
    if config_file.exists():
        try:
            custom_upstream_base_url = _detect_custom_codex_upstream_base_url(
                _read_text(config_file)
            )
        except OSError:
            custom_upstream_base_url = None

    # The injected content is split into two self-contained, marker-delimited
    # blocks: a top-level key block (at the start of the file, because bare
    # TOML keys must precede any [section]) and a provider-table block (at
    # the end).  Each block has its own matching begin/end marker pair so
    # stripping them is unambiguous and never consumes user content that
    # happens to sit between the two.  The top-level block is built
    # dynamically below — it contains only keys the user has not already
    # declared (we rewrite the existing ones in place to avoid TOML
    # duplicate-key errors).
    # Emit requires_openai_auth only for ChatGPT-OAuth users (restores the
    # account menu); omitting it for API-key users avoids forcing an OAuth
    # login (#406).
    requires_openai_auth = (
        "requires_openai_auth = true\n" if codex_uses_chatgpt_auth(config_dir / "auth.json") else ""
    )
    try:
        auth_config = build_codex_auth_config(config_dir / "auth.json", config_path=config_file)
    except CodexAuthConfigError as exc:
        raise click.ClickException(str(exc)) from exc
    # Per-project savings: Codex sends the X-Headroom-Project header only
    # when the mapped env var (HEADROOM_PROJECT, set by `headroom wrap
    # codex`) exists at Codex runtime. When a custom upstream was detected,
    # add a second entry so Codex also sends X-Headroom-Base-Url — the proxy
    # forwards there instead of api.openai.com (#1614).
    env_http_headers_map = {_PROJECT_HEADER_NAME: "HEADROOM_PROJECT"}
    if custom_upstream_base_url:
        env_http_headers_map[_UPSTREAM_BASE_URL_HEADER_NAME] = _UPSTREAM_BASE_URL_ENV_VAR
    env_http_headers_toml = ", ".join(f'"{k}" = "{v}"' for k, v in env_http_headers_map.items())
    provider_section = (
        f"{_CODEX_TOP_LEVEL_MARKER}\n"
        "[model_providers.headroom]\n"
        'name = "OpenAI via Headroom proxy"\n'
        f'base_url = "http://127.0.0.1:{port}/v1"\n'
        f"supports_websockets = {str(codex_supports_websockets(os.environ)).lower()}\n"
        f"{auth_config}"
        f"{requires_openai_auth}"
        # Inline table keeps the key inside this section so
        # _strip_codex_headroom_blocks removes it with the rest of the block.
        f"env_http_headers = {{ {env_http_headers_toml} }}\n"
        f"{_CODEX_END_MARKER}\n"
    )

    # The two redirectable keys and their headroom target values.
    _REDIRECT_TARGETS = {
        "model_provider": "headroom",
        "openai_base_url": f"http://127.0.0.1:{port}/v1",
    }

    def _build_top_level_block(user_content: str) -> str:
        """Build a marker-delimited block containing only the keys the user
        has not already declared at the top level.  For keys the user
        *has* declared, the in-place rewrite below handles them.
        """
        lines = [_CODEX_TOP_LEVEL_MARKER]
        for key, value in _REDIRECT_TARGETS.items():
            if _has_redirectable_top_level_key(user_content, key):
                continue
            lines.append(f'{key} = "{value}"')
        if len(lines) == 1:
            # User already declared every redirectable key — no marker
            # block needed (it would be empty).
            return ""
        lines.append(_CODEX_END_MARKER)
        return "\n".join(lines) + "\n"

    try:
        config_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot the pre-wrap state before touching anything.  No-op if the
        # config is already wrapped, is missing, or we've already snapshotted.
        _snapshot_codex_config_if_unwrapped(config_file, backup_file)

        if config_file.exists():
            original = _read_text(config_file)
            # Remove any prior Headroom-managed blocks before re-injecting so
            # the operation is idempotent and supports port changes.
            content = _strip_codex_headroom_blocks(original)
            content = _strip_existing_codex_headroom_provider_table(content)

            # Report a broken file in the user's own terms. The candidate
            # validated below is the merged text, so its parse error would
            # name a line the user never wrote. Only the user's part has to
            # parse: stripping a stale Headroom block may be what repairs it.
            try:
                loads_codex_config(content)
            except tomllib.TOMLDecodeError:
                try:
                    loads_codex_config(original)
                    reason = "it is no longer valid TOML once Headroom's block is removed"
                except tomllib.TOMLDecodeError as exc:
                    reason = f"it is not valid TOML ({exc})"
                click.echo(
                    f"  Warning: could not update Codex config {config_file}: {reason}; "
                    "Codex WebSocket traffic will bypass Headroom. Fix or remove the file, "
                    "then re-run."
                )
                return None

            # Bare top-level keys must precede any [section] in TOML, and
            # TOML rejects duplicate top-level keys.  Rewrite any existing
            # top-level ``model_provider`` / ``openai_base_url`` in place
            # to the headroom values; for keys the user has not declared,
            # add them in a marker-delimited block at the top of the
            # file.  The original values are kept in a trailing ``# was:
            # <value>`` comment, and the snapshot mechanism guarantees
            # byte-for-byte restoration on unwrap.
            user_content = content.strip()
            if user_content:
                redirected = _redirect_existing_top_level_keys(user_content, port)
                top_block = _build_top_level_block(user_content)
                if top_block:
                    content = top_block + "\n" + redirected + "\n\n" + provider_section
                else:
                    content = redirected + "\n\n" + provider_section
            else:
                # Empty user content — no keys to rewrite in place; emit
                # the full marker block with both redirectable keys.
                content = (
                    f"{_CODEX_TOP_LEVEL_MARKER}\n"
                    f'model_provider = "{_REDIRECT_TARGETS["model_provider"]}"\n'
                    f'openai_base_url = "{_REDIRECT_TARGETS["openai_base_url"]}"\n'
                    f"{_CODEX_END_MARKER}\n"
                    f"\n{provider_section}"
                )
        else:
            # No config file yet — same as the empty-content path.
            content = (
                f"{_CODEX_TOP_LEVEL_MARKER}\n"
                f'model_provider = "{_REDIRECT_TARGETS["model_provider"]}"\n'
                f'openai_base_url = "{_REDIRECT_TARGETS["openai_base_url"]}"\n'
                f"{_CODEX_END_MARKER}\n"
                f"\n{provider_section}"
            )

        # Never replace a usable config with a malformed generated candidate.
        loads_codex_config(content)
        _write_text(config_file, content, root=None)
        click.echo(f"  Codex config: injected Headroom provider (WS + HTTP) into {config_file}")
        if custom_upstream_base_url:
            click.echo(
                f"  Codex config: preserving existing custom upstream "
                f"{custom_upstream_base_url} (from a pre-existing [model_providers.*] "
                "base_url)"
            )
        # Pull existing native threads into the headroom-provider menu so Codex's
        # history list stays whole once it routes through Headroom. Best-effort.
        retag_to_headroom(_codex_home_dir())
    except Exception as e:
        click.echo(f"  Warning: could not update Codex config {config_file}: {e}")
        return None

    return custom_upstream_base_url


def _restore_codex_provider_config(*, keep_feature_flag: bool = False) -> tuple[str, Path]:
    """Undo ``_inject_codex_provider_config`` (and ``headroom init codex``
    routing and its ``[features].hooks`` flag) for the active Codex config file.

    ``keep_feature_flag`` keeps init's hooks flag, for when hooks other than
    Headroom's are still configured. It is also kept when the config itself
    defines hooks.

    Returns a tuple of ``(status, config_file)`` where status is one of:

    * ``"restored"`` — a pre-wrap backup existed and was restored; backup
      file has been removed.
    * ``"cleaned"``  — no backup existed, but the Headroom-managed block was
      found and stripped out (preserving surrounding user content).
    * ``"removed"``  — the config file only contained Headroom-managed
      content (created by wrap or init) and has been deleted.
    * ``"noop"``     — nothing to undo; no Headroom marker and no backup.
    """
    from headroom.cli.init import (
        _CODEX_FEATURE_MARKER_START,
        _CODEX_PROVIDER_MARKER_START,
        _codex_init_provider_snapshot,
        _drop_empty_codex_features_table,
        _strip_codex_init_block,
        _strip_codex_init_feature_block,
    )
    from headroom.providers.codex.config_toml import has_marker_line

    def _has_feature_block(text: str) -> bool:
        """True when ``text`` carries init's hooks flag and nothing still needs it."""
        return (
            not keep_feature_flag
            and has_marker_line(text, _CODEX_FEATURE_MARKER_START)
            and not _codex_config_defines_hooks(text)
        )

    def _strip_init(text: str, *, restore_provider: bool = True) -> str:
        # The routing strippers treat any root loopback `/v1` URL as Headroom's,
        # so they only run when init's provider block shows init routed this
        # file. A features block left by an older unwrap goes on its own, and
        # a user's own local `openai_base_url` survives.
        if has_marker_line(text, _CODEX_PROVIDER_MARKER_START):
            return _strip_codex_init_block(
                text,
                restore_provider=restore_provider,
                keep_feature_flag=not _has_feature_block(text),
            )
        return _strip_codex_init_feature_block(text) if _has_feature_block(text) else text

    config_file, backup_file = _codex_config_paths()
    helper_auth_path = config_file.parent / "auth.json"
    helper_path = codex_auth_helper_path(helper_auth_path, config_path=config_file)

    # Case 1: pre-wrap snapshot exists — restore it exactly.
    if backup_file.exists():
        try:
            helper_was_preexisting = (
                codex_auth_helper_is_referenced(
                    _read_codex_config(backup_file), str(helper_path.resolve())
                )
                is not False
            )
        except OSError:
            # If the backup cannot be inspected, preserve the helper rather than
            # risk deleting a file that predates this wrap.
            helper_was_preexisting = True
        # A snapshot taken after `headroom init codex` still carries init's
        # routing block; restoring it verbatim would leave Codex pinned to the
        # proxy while unwrap reports success (#3749). The snapshot is deleted
        # only once the config is written, so a failed write can be retried.
        snapshot = _read_codex_config(backup_file)
        if has_marker_line(snapshot, _CODEX_PROVIDER_MARKER_START) or _has_feature_block(snapshot):
            cleaned = _strip_init(snapshot)
            if not cleaned.strip():
                config_file.unlink(missing_ok=True)
                backup_file.unlink()
                cleanup_codex_auth_helper(helper_auth_path, config_path=config_file)
                return "removed", config_file
            _write_text(config_file, cleaned, root=None)
            # Init's helper may predate wrap but its only reference was just
            # removed. Cleanup checks all retained providers before deleting it.
            cleanup_codex_auth_helper(helper_auth_path, config_path=config_file)
        else:
            shutil.copy2(backup_file, config_file)
        backup_file.unlink()
        if not helper_was_preexisting:
            cleanup_codex_auth_helper(helper_auth_path, config_path=config_file)
        return "restored", config_file

    # Case 2: no backup, but config file exists and has markers — strip them.
    if config_file.exists():
        original = _read_codex_config(config_file)
        has_provider_block = has_marker_line(original, _CODEX_PROVIDER_MARKER_START)
        has_wrap_markers = _codex_config_has_headroom_markers(original)
        if has_provider_block or has_wrap_markers or _has_feature_block(original):
            helper_was_referenced = codex_auth_helper_is_referenced(
                original, str(helper_path.resolve())
            )
            # Without a backup, only remove named MCP blocks when this file
            # also carries wrap-owned provider markers from a full wrap.
            remove_named_mcp = any(
                marker in original
                for marker in (
                    _CODEX_TOP_LEVEL_MARKER,
                    _CODEX_END_MARKER,
                    _CODEX_MCP_MARKER,
                    _CODEX_MCP_END,
                )
            )
            # `headroom init codex` writes its own routing block, and nothing else
            # removes it (#3749). Strip it first so its markers go with its keys.
            provider_snapshot = (
                _codex_init_provider_snapshot(original) if has_provider_block else None
            )
            content = _strip_init(original, restore_provider=False)
            cleaned = (
                _strip_codex_headroom_blocks(
                    content,
                    remove_mcp=True,
                    remove_named_mcp=remove_named_mcp,
                    remove_root_routing=has_provider_block or _codex_config_is_routed(original),
                )
                if has_provider_block or has_wrap_markers
                else content
            )
            if _has_feature_block(original):
                # init's MCP block can follow the [features] header it added,
                # hiding that the header is empty until the block is gone.
                cleaned = _drop_empty_codex_features_table(cleaned)
            if provider_snapshot is not None:
                cleaned = cleaned.rstrip() + "\n\n" + provider_snapshot
            if not cleaned.strip():
                # Nothing left but Headroom content — remove the file entirely
                # so Codex falls back to its default config.
                config_file.unlink()
                if helper_was_referenced is True:
                    cleanup_codex_auth_helper(helper_auth_path, config_path=config_file)
                return "removed", config_file
            _write_text(config_file, cleaned, root=None)
            if helper_was_referenced is True:
                cleanup_codex_auth_helper(helper_auth_path, config_path=config_file)
            return "cleaned", config_file

    # Nothing to undo.
    return "noop", config_file


_WRAP_BANNER_INNER_WIDTH = 47


def _print_wrap_banner(agent: str) -> None:
    """Print a centered ``HEADROOM WRAP: <AGENT>`` banner.

    Every Pattern-B wrap subcommand (proxy-only + watcher loop) used to
    inline this 3-line box by hand with hand-padded spaces, which made
    title-length changes silently miscenter the title. Compute padding
    here so adding a 9th agent just works.
    """
    title = f"HEADROOM WRAP: {agent.upper()}"
    pad_total = _WRAP_BANNER_INNER_WIDTH - len(title)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    click.echo()
    click.echo("  ╔" + "═" * _WRAP_BANNER_INNER_WIDTH + "╗")
    click.echo(f"  ║{' ' * pad_left}{title}{' ' * pad_right}║")
    click.echo("  ╚" + "═" * _WRAP_BANNER_INNER_WIDTH + "╝")
    click.echo()


def _run_proxy_only_watcher(
    *,
    agent_label: str,
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    agent_type: str,
    print_setup_lines: Callable[[int], None],
    anthropic_api_url: str | None = None,
    openai_api_url: str | None = None,
    copilot_api_token: str | None = None,
    copilot_refresh_oauth_token: str | None = None,
    copilot_api_token_expires_at: float | None = None,
) -> None:
    """Shared scaffolding for proxy-only wrap subcommands (no child binary launch).

    Pattern-B subcommands (cursor / cline / continue) all start the proxy,
    print agent-specific configuration instructions, then block until
    Ctrl+C. This helper unifies that lifecycle so the per-agent diff is
    just the ``print_setup_lines`` callback.

    The Pattern-A subcommands (aider / copilot / codex / goose / openhands)
    launch a child binary via ``_launch_tool`` instead and never come
    through here. ``_launch_tool`` owns the proxy lifecycle on that path.
    """
    proxy_holder: list[subprocess.Popen | None] = [None]
    port_holder: list[int] = [port]
    cleanup = _make_cleanup(proxy_holder, port_holder)

    def _signal_shutdown(signum: int, frame: Any) -> None:
        cleanup(signum, frame)
        # cleanup alone leaves the watcher loop alive long enough to observe
        # the intentionally terminated proxy and report a false crash. Raise
        # into its normal Ctrl-C path so shutdown exits successfully.
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _signal_shutdown)
    signal.signal(signal.SIGTERM, _signal_shutdown)
    # Terminal close / tmux kill-session sends SIGHUP, not SIGTERM. Without
    # this the watcher dies unhandled and the proxy it spawned is reparented
    # to PID 1 and leaks. Mirrors the SIGHUP handling on the `claude` path.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _signal_shutdown)
    # Windows exposes Ctrl+Break as SIGBREAK rather than SIGINT. Test runners,
    # IDE terminals, and process supervisors commonly use Ctrl+Break to target
    # a newly created process group, so route it through the same graceful
    # cleanup path as an interactive Ctrl+C.
    if sys.platform == "win32" and hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _signal_shutdown)

    try:
        _print_wrap_banner(agent_label)
        _register_proxy_client(port)
        proxy_holder[0], actual_port = _ensure_proxy(
            port,
            no_proxy,
            learn=learn,
            memory=memory,
            agent_type=agent_type,
            anthropic_api_url=anthropic_api_url,
            openai_api_url=openai_api_url,
            copilot_api_token=copilot_api_token,
            copilot_refresh_oauth_token=copilot_refresh_oauth_token,
            copilot_api_token_expires_at=copilot_api_token_expires_at,
        )
        if actual_port != port:
            _unregister_proxy_client(port)
            _register_proxy_client(actual_port)
        port_holder[0] = actual_port
        _push_runtime_env(actual_port, no_proxy)
        click.echo()
        print_setup_lines(actual_port)
        click.echo()
        click.echo("  Press Ctrl+C to stop the proxy.")
        click.echo()

        try:
            while True:
                time.sleep(1)
                proc = proxy_holder[0]
                if proc and proc.poll() is not None:
                    click.echo("  Proxy process exited unexpectedly.")
                    raise SystemExit(1)
        except KeyboardInterrupt:
            click.echo("\n  Shutting down...")
    except SystemExit:
        raise
    except Exception as e:
        click.echo(f"  Error: {e}")
        raise SystemExit(1) from e
    finally:
        cleanup()


def _inject_memory_mcp_config(user_id: str) -> None:
    """Register headroom memory as an MCP server in Codex's config.toml.

    Idempotent — replaces existing section if present.
    """
    import sys

    config_file, _ = _codex_config_paths()
    config_dir = config_file.parent

    # Use forward slashes in TOML paths (works on all platforms, avoids
    # backslash escaping issues on Windows)
    python_bin = sys.executable.replace("\\", "/")
    # The generated config cannot filter the MCP client's inherited environment;
    # -P keeps the session cwd off sys.path. -E is avoided because it would hide
    # user-site installs.
    mcp_section = (
        f"\n{_MEMORY_MCP_MARKER}\n"
        f"[mcp_servers.headroom_memory]\n"
        f'command = "{python_bin}"\n'
        f'args = ["-P", "-m", "headroom.memory.mcp_server", "--user", "{user_id}"]\n'
        f"startup_timeout_sec = 30\n"
        f"tool_timeout_sec = 30\n"
        f"{_MEMORY_MCP_END}\n"
    )

    try:
        config_dir.mkdir(parents=True, exist_ok=True)

        # Snapshot pre-wrap state before touching config.toml so `unwrap codex`
        # can fully restore it even when only `--memory` (not a full provider
        # injection) was used.
        _, backup_file = _codex_config_paths()
        _snapshot_codex_config_if_unwrapped(config_file, backup_file)

        if config_file.exists():
            content = _read_text(config_file)
            if _MEMORY_MCP_MARKER in content:
                start = content.index(_MEMORY_MCP_MARKER)
                end = content.index(_MEMORY_MCP_END) + len(_MEMORY_MCP_END)
                content = content[:start].rstrip("\n") + mcp_section + content[end:].lstrip("\n")
            else:
                # No marker yet. A `[mcp_servers.headroom_memory]` table can
                # still exist unmarked — e.g. a user copied the snippet from
                # this module's docstring by hand, or the table survived
                # from before markers guarded this injection. Strip it first
                # so we don't end up with two `[mcp_servers.headroom_memory]`
                # tables, which is invalid TOML and silently breaks Codex's
                # MCP config parsing (last-table-wins or hard failure
                # depending on the TOML parser).
                content = _strip_existing_codex_memory_mcp_table(content)
                content = content.rstrip() + "\n" + mcp_section
        else:
            content = mcp_section

        # Never replace a usable config with a malformed generated candidate.
        loads_codex_config(content)
        _write_text(config_file, content, root=None)
        click.echo(f"  Memory MCP: registered in {config_file}")
    except Exception as e:
        click.echo(f"  Warning: could not register memory MCP: {e}")


def _inject_memory_agents_md(file_path: Path) -> bool:
    """Inject memory usage guidance into AGENTS.md.

    Idempotent — skips if marker already present.
    """
    memory_block = (
        f"{_MEMORY_AGENTS_MARKER}\n"
        "## Memory\n\n"
        "Use the `headroom_memory` MCP server for persistent cross-session knowledge.\n\n"
        "**Before** answering questions about prior decisions, conventions, project context,\n"
        "architecture, user preferences, org info, codenames, debugging history, or anything\n"
        "from past sessions — call `memory_search` first.\n\n"
        "**After** making durable decisions, discovering conventions, or learning important\n"
        "facts — call `memory_save` to persist them for future sessions.\n\n"
        "Memory is your first source of truth for anything not visible in the current conversation.\n"
    )

    try:
        root = _instruction_write_root(file_path)
        if root is not None:
            fsutil.check_write_path(file_path, root=root)
    except OSError as exc:
        click.echo(f"  Warning: refusing to update {file_path}: {exc}", err=True)
        return False
    try:
        if file_path.exists():
            existing = _read_text(file_path)
            if _MEMORY_AGENTS_MARKER in existing:
                return True  # Already injected
            _append_text(file_path, "\n\n" + memory_block, root=root)
        else:
            if root is not None:
                fsutil.makedirs_confined(file_path.parent, root=root)
            else:
                file_path.parent.mkdir(parents=True, exist_ok=True)
            _write_text(file_path, memory_block, root=root)
    except OSError as exc:
        click.echo(f"  Warning: refusing to update {file_path}: {exc}", err=True)
        return False

    click.echo(f"  Memory guidance injected into {file_path.name}")
    return True


def _resolve_copilot_provider_type(backend: str | None, provider_type: str) -> str:
    """Resolve Copilot BYOK provider type for the current proxy backend."""
    return _copilot_resolve_provider_type(backend, provider_type)


def _is_headroom_health(payload: dict[str, Any] | None) -> bool:
    """True when a /health payload identifies a Headroom proxy.

    The Python proxy reports ``service: "headroom-proxy"`` plus a ``config``
    block; the Rust proxy reports only ``{"ok": true, "service": "headroom-proxy"}``.
    Any other JSON (a generic ``{"status": "ok"}``) is a foreign service.
    """
    if payload is None:
        return False
    return payload.get("service") == "headroom-proxy" or _proxy_health_config(payload) is not None


def _query_proxy_config(port: int) -> dict[str, Any] | None:
    """Query the running proxy's feature configuration via /health.

    Returns a dict with keys like backend, optimize, cache, rate_limit,
    memory, learn, code_graph, pid.  Returns None if unreachable or the
    response lacks a config block.
    """
    return _copilot_query_proxy_config(port)


def _query_proxy_health(port: int) -> dict[str, Any] | None:
    """Query the running proxy's full /health payload."""
    import urllib.error
    import urllib.request

    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _proxy_health_config(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Extract the config block from a Headroom /health payload."""
    if payload is None:
        return None
    config = payload.get("config")
    return config if isinstance(config, dict) else None


def _env_bool_value(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _proxy_active_session_count(payload: dict[str, Any] | None) -> int:
    """Return active session count from /health runtime metadata."""
    if payload is None:
        return 0
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict):
        return 0
    websocket_sessions = runtime.get("websocket_sessions")
    if not isinstance(websocket_sessions, dict):
        return 0
    counts = []
    for key in ("active_sessions", "active_relay_tasks"):
        value = websocket_sessions.get(key, 0)
        if isinstance(value, int):
            counts.append(value)
    return max(counts, default=0)


def _normalize_proxy_api_url(
    url: object, *, strip_provider_v1: bool = True, keep_versioned_v1: bool = False
) -> str | None:
    """Normalize configured upstream URLs for running-proxy comparisons.

    OpenAI bases need ``keep_versioned_v1``, as in ``resolve_api_targets``.
    """
    from headroom.providers.registry import _normalize_api_url

    if not isinstance(url, str):
        return None
    normalized = url.strip().rstrip("/")
    if strip_provider_v1:
        normalized = _normalize_api_url(normalized, default="", keep_versioned_v1=keep_versioned_v1)
    return normalized or None


def _require_no_proxy_openai_upstream(port: int, openai_api_url: str) -> dict[str, Any]:
    """Refuse ``--no-proxy`` unless the proxy on ``port`` already targets ``openai_api_url``.

    ``--no-proxy`` reuses a listener wrap does not own, so it can neither
    start nor re-point one. Reusing it unchecked would present a third-party
    key (DeepSeek, Together, ...) to whatever upstream that proxy was started
    with — usually OpenAI, which rejects it with a 401 — while the flag
    implies the key went to the requested provider (#3107). Fail closed
    instead: require a healthy Headroom listener whose advertised upstream
    matches exactly after normalization.
    """
    helpers = _live_wrap_module()
    start_cmd = f"headroom proxy --port {port} --openai-api-url {openai_api_url}"
    if not helpers._check_proxy(port):
        raise click.ClickException(
            f"No Headroom proxy is listening on port {port}, so --no-proxy cannot honor "
            f"the requested OpenAI-compatible upstream {openai_api_url}. "
            f"Start it separately with `{start_cmd}`, or drop --no-proxy so wrap can start it."
        )
    running_config: dict[str, Any] | None = helpers._proxy_health_config(
        helpers._query_proxy_health(port)
    )
    if running_config is None:
        running_config = helpers._query_proxy_config(port)
    if running_config is None:
        raise click.ClickException(
            f"The listener on port {port} did not report a Headroom config, so wrap "
            f"cannot confirm it forwards to {openai_api_url}. "
            f"Start a Headroom proxy separately with `{start_cmd}`, or drop --no-proxy "
            "so wrap can start it."
        )
    running_url = running_config.get("openai_api_url")
    if _normalize_proxy_api_url(running_url, keep_versioned_v1=True) != _normalize_proxy_api_url(
        openai_api_url, keep_versioned_v1=True
    ):
        raise click.ClickException(
            f"The Headroom proxy on port {port} forwards OpenAI-compatible traffic to "
            f"{running_url or 'https://api.openai.com/v1'}, not {openai_api_url}. "
            f"Restart it with `{start_cmd}`, or drop --no-proxy so wrap can restart it "
            "when no other wrapper is attached."
        )
    return running_config


def _proxy_version(payload: dict[str, Any] | None) -> str | None:
    """Return the running proxy version when it exposes one."""
    if payload is None:
        return None
    version = payload.get("version")
    return version if isinstance(version, str) and version else None


def _proxy_needs_version_restart(payload: dict[str, Any] | None) -> bool:
    """Return True when a running Headroom proxy uses a different package version."""
    running_version = _proxy_version(payload)
    # -dev is a display marker for source builds; compare the base release so a
    # dev CLI still restarts a stale proxy on a real version difference. The
    # suffix must be stripped from the running version too: with it intact,
    # "0.34.0-dev" fails the release regex, normalizes to None, and the check
    # below silently never fires for source-built proxies. The scheme is always
    # "<base>-dev" (get_version in headroom/_version.py); any future "-rcN" or
    # "-dev.N" style would need stripping here as well.
    running_release = _normalize_release_version(
        running_version.removesuffix("-dev") if running_version is not None else None
    )
    current_release = _normalize_release_version(_HEADROOM_VERSION.removesuffix("-dev"))
    return (
        running_release is not None
        and current_release is not None
        and running_release != current_release
    )


# Upstream-URL config keys that decide where a running proxy forwards
# traffic. A running proxy is only reusable when every key matches the
# requested value. This build's /health config payload serializes the first
# five keys plus factory_api_url; the augment entry catches proxies built from
# feature branches or other versions that DO expose it (exactly the
# mixed-fleet shape of the 2026-08-22 incident, where a 0.34-era proxy
# reported augment_api_url). Keys absent from the running config simply
# compare equal to an unrequested (None) value, so they are inert, never
# wrong, against proxies that do not expose them.
_PROXY_ROUTING_URL_KEYS = (
    "openai_api_url",
    "anthropic_api_url",
    "vertex_api_url",
    "cloudcode_api_url",
    "gemini_api_url",
    "augment_api_url",
    "factory_api_url",
)


def _proxy_routing_mismatches(
    running_config: Mapping[str, Any],
    *,
    backend: str | None,
    requested_api_urls: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Return routing-level keys where a running proxy differs from the request.

    Unlike the feature-flag check in ``_ensure_proxy_unlocked`` (memory,
    learn, code graph), a mismatch here is never "degraded but usable": the
    proxy would forward this session's traffic to a backend or upstream the
    caller did not ask for. URL comparison is symmetric: a running proxy with
    a non-default upstream the caller did not request is a mismatch too.
    """
    mismatches: list[str] = []
    effective_backend = backend or os.environ.get("HEADROOM_BACKEND") or "anthropic"
    running_backend = running_config.get("backend")
    if (
        isinstance(running_backend, str)
        and running_backend
        and running_backend != effective_backend
    ):
        mismatches.append("backend")
    requested_api_urls = requested_api_urls or {}
    for key in _PROXY_ROUTING_URL_KEYS:
        strip_provider_v1 = key not in {"augment_api_url", "factory_api_url"}
        keep_versioned_v1 = key == "openai_api_url"
        if _normalize_proxy_api_url(
            running_config.get(key),
            strip_provider_v1=strip_provider_v1,
            keep_versioned_v1=keep_versioned_v1,
        ) != _normalize_proxy_api_url(
            requested_api_urls.get(key),
            strip_provider_v1=strip_provider_v1,
            keep_versioned_v1=keep_versioned_v1,
        ):
            mismatches.append(key)
    return mismatches


def _effective_requested_proxy_routing(
    *,
    backend: str | None,
    openai_api_url: str | None,
    anthropic_api_url: str | None,
    vertex_api_url: str | None,
    clear_vertex_api_url: bool,
    factory_api_url: str | None = None,
) -> tuple[str, dict[str, str | None]]:
    """Resolve the routing a newly started proxy would inherit."""
    from headroom.providers.registry import resolve_api_overrides

    overrides = resolve_api_overrides(
        anthropic_api_url=anthropic_api_url,
        openai_api_url=openai_api_url,
        gemini_api_url=None,
        cloudcode_api_url=None,
        vertex_api_url=vertex_api_url,
    )
    return (
        backend or os.environ.get("HEADROOM_BACKEND") or "anthropic",
        {
            "anthropic_api_url": overrides.anthropic,
            "openai_api_url": overrides.openai,
            "gemini_api_url": overrides.gemini,
            "cloudcode_api_url": overrides.cloudcode,
            "vertex_api_url": None if clear_vertex_api_url else overrides.vertex,
            "augment_api_url": os.environ.get("AUGMENT_TARGET_API_URL"),
            "factory_api_url": factory_api_url or os.environ.get("FACTORY_TARGET_API_URL"),
        },
    )


def _detect_running_proxy_backend(port: int) -> str | None:
    """Read the backend of an already-running proxy from its health endpoint."""
    return _copilot_detect_running_proxy_backend(port)


# ``_check_proxy`` and ``/health`` reach the proxy on 127.0.0.1, so only a
# listener that this address reaches counts: bound to 127.0.0.1 or to every
# IPv4 interface. A listener on another address (``[::1]``, a LAN IP) with the
# same port is a different server that the probe never spoke to.
_PROBED_HOSTS = ("127.0.0.1", "0.0.0.0", "*")


def _reaches_probe(address: str, port: int) -> bool:
    return address in {f"{host}:{port}" for host in _PROBED_HOSTS}


def _parse_pid(text: str) -> int | None:
    """A PID written as plain ASCII digits; anything else (or too long) is None."""
    text = text.strip()
    if not (text.isascii() and text.isdigit() and len(text) <= 10):
        return None
    return int(text)


def _pids_from_netstat(output: str, port: int) -> set[int]:
    """Listening PIDs for 127.0.0.1:``port`` in Windows ``netstat -ano -p TCP`` output.

    A listening row has a foreign address ending in ``:0``; the State column
    is localised, so it is not read.
    """
    pids: set[int] = set()
    for line in output.splitlines():
        cols = line.split()
        if (
            len(cols) == 5
            and cols[0].upper() == "TCP"
            and _reaches_probe(cols[1], port)
            and cols[2].endswith(":0")
            and (pid := _parse_pid(cols[4])) is not None
        ):
            pids.add(pid)
    return pids


_PROC_TCP_LISTEN = "0A"


def _proc_ipv4(hex_host: str) -> str | None:
    """Dotted IPv4 for a /proc/net/tcp address: hex of the raw bytes in host order."""
    try:
        raw = bytes.fromhex(hex_host)
    except ValueError:
        return None
    if len(raw) != 4:
        return None
    return str(ipaddress.IPv4Address(raw[::-1] if sys.byteorder == "little" else raw))


def _pids_from_proc(port: int, proc: Path = Path("/proc")) -> set[int] | None:
    """Linux: PIDs owning a 127.0.0.1/0.0.0.0 listening socket on ``port``.

    Reads the kernel's own tables (``/proc/net/tcp`` and ``/proc/<pid>/fd``),
    so no process-controlled text (a command name) is parsed. Only this user's
    processes' descriptors are readable, which is all that can be signalled.
    """
    try:
        rows = (proc / "net" / "tcp").read_text(encoding="ascii").splitlines()[1:]
    except (OSError, UnicodeDecodeError):
        return None
    sockets: set[str] = set()
    for row in rows:
        cols = row.split()
        if len(cols) < 10 or cols[3] != _PROC_TCP_LISTEN:
            continue
        host, _, hex_port = cols[1].partition(":")
        if hex_port == f"{port:04X}" and _reaches_probe(f"{_proc_ipv4(host)}:{port}", port):
            sockets.add(f"socket:[{cols[9]}]")
    pids: set[int] = set()
    if not sockets:
        return pids
    for entry in proc.iterdir():
        pid = _parse_pid(entry.name)
        if pid is None:
            continue
        try:
            descriptors = list((entry / "fd").iterdir())
        except OSError:  # another user's process, or it exited meanwhile
            continue
        for fd in descriptors:
            try:
                target = os.readlink(fd)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue  # this descriptor closed meanwhile; the others still count
            if target in sockets:
                pids.add(pid)
                break
    return pids


def _pids_from_lsof(output: str, port: int) -> set[int]:
    """Listening PIDs for 127.0.0.1:``port`` in ``lsof -F ptn`` output."""
    pids: set[int] = set()
    pid = kind = None
    for line in output.splitlines():
        tag, value = line[:1], line[1:]
        if tag == "p":
            pid = _parse_pid(value)
        elif tag == "f":
            kind = None
        elif tag == "t":
            kind = value
        elif tag == "n" and pid is not None and kind == "IPv4" and _reaches_probe(value, port):
            pids.add(pid)
    return pids


def _listening_pids(port: int) -> set[int] | None:
    """PIDs listening where the probe connects (127.0.0.1:``port``); None if unknown."""
    try:
        import psutil  # type: ignore[import-untyped]  # optional dependency
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return {
                conn.pid
                for conn in psutil.net_connections(kind="tcp4")
                if conn.status == psutil.CONN_LISTEN
                and conn.pid
                and _reaches_probe(f"{conn.laddr.ip}:{conn.laddr.port}", port)
            }
        except psutil.AccessDenied:
            pass  # macOS needs root for this; use the OS tools below
    if sys.platform == "win32":
        # By full path: a bare name can resolve to the current directory first.
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        netstat = str(Path(system_root) / "System32" / "netstat.exe")
        command, parse = [netstat, "-ano", "-p", "TCP"], _pids_from_netstat
    else:
        command = ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-F", "ptn"]
        parse = _pids_from_lsof
    try:
        result = run(command, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        result = None
    # lsof exits 1 when nothing matches; that is an answer, not a failure.
    if result is not None and result.returncode in (0, 1):
        return parse(result.stdout, port)
    return _pids_from_proc(port) if sys.platform.startswith("linux") else None


def _health_pid(raw: object) -> int | None:
    """The PID in a ``/health`` body (an int or a decimal string), else None."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        return _parse_pid(raw)
    return None


def _is_headroom_proxy_pid(pid: int, port: int) -> bool:
    """True if ``pid`` holds the listening socket on ``port``.

    The PID comes from the ``/health`` body of whatever listens on the port,
    so it is untrusted: it must be a plain PID other than ours that the OS
    reports as a listener on that port. Fails closed when no tool can tell.
    """
    if pid <= 1 or pid == os.getpid():
        return False
    listeners = _listening_pids(port)
    return listeners is not None and pid in listeners


def _kill_proxy_by_pid(pid: int, port: int) -> bool:
    """Terminate a proxy process by PID and wait for the port to free up.

    Sends SIGTERM first, falls back to SIGKILL after 5 seconds.
    Returns True if the port is free afterwards, False otherwise, including
    when ``pid`` cannot be confirmed as the Headroom proxy on ``port`` (then
    nothing is signalled).
    """
    if not _is_headroom_proxy_pid(pid, port):
        click.echo(
            f"  Warning: PID {pid} reported on port {port} is not listening on that port; "
            "not stopping it."
        )
        return False
    if sys.platform == "win32":
        # ``os.kill(..., SIGTERM)`` only targets one Windows process.  The
        # native proxy launcher can own a serving child, so terminating the
        # reported PID alone may leave that child bound to the port.  Walk the
        # verified Headroom process tree, matching the existing Serena cleanup
        # strategy used elsewhere in this module.
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except Exception:
            pass
        for _ in range(50):
            time.sleep(0.1)
            if not _check_proxy(port):
                return True
        return False

    try:
        os.kill(pid, signal.SIGTERM)
    except PermissionError:
        click.echo(f"  Warning: No permission to kill proxy PID {pid}")
        return False
    except (ProcessLookupError, OSError, SystemError):
        pass

    # Wait for port to free (up to 5 seconds)
    for _ in range(50):
        time.sleep(0.1)
        if not _check_proxy(port):
            return True

    # SIGTERM didn't work — escalate to SIGKILL (Unix) or terminate (Windows).
    # Check again first: the PID may have exited and been reused meanwhile.
    if not _is_headroom_proxy_pid(pid, port):
        return False
    try:
        _kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
        os.kill(pid, _kill_signal)
    except (ProcessLookupError, PermissionError, OSError, SystemError):
        pass

    for _ in range(20):
        time.sleep(0.1)
        if not _check_proxy(port):
            return True

    return False


def _stop_local_proxy_for_unwrap(port: int) -> str:
    """Stop a local Headroom proxy for durable unwrap commands.

    Returns a status string:
      * ``"stopped"``: a Headroom proxy was identified and stopped.
      * ``"not_running"``: nothing is listening on the requested port.
      * ``"unidentified"``: something is listening, but it did not expose
        Headroom's health/config payload, so we did not kill it.
      * ``"no_pid"``: the service looked like Headroom but did not expose a PID.
      * ``"failed"``: a PID was found but the port stayed bound after stop.
    """

    if not _check_proxy(port):
        return "not_running"

    running_config = _query_proxy_config(port)
    if running_config is None:
        return "unidentified"

    proxy_pid = _health_pid(running_config.get("pid"))
    if proxy_pid is None:
        return "no_pid"

    return "stopped" if _kill_proxy_by_pid(proxy_pid, port) else "failed"


def _manifest_targets_claude(manifest: Any) -> bool:
    targets = getattr(manifest, "targets", None)
    if isinstance(targets, list) and any(
        str(target).strip().lower() == "claude" for target in targets
    ):
        return True
    tool_envs = getattr(manifest, "tool_envs", None)
    if isinstance(tool_envs, dict) and any(
        str(name).strip().lower() == "claude" for name in tool_envs
    ):
        return True
    mutations = getattr(manifest, "mutations", None)
    if isinstance(mutations, list):
        for mutation in mutations:
            if str(getattr(mutation, "target", "")).strip().lower() == "claude":
                return True
    return False


def _can_unwrap_stop_persistent_manifest(manifest: Any) -> bool:
    if not _manifest_targets_claude(manifest):
        return False
    supervisor_kind = str(getattr(manifest, "supervisor_kind", "")).strip().lower()
    return supervisor_kind in {"", "none", "service"}


def _same_port_claude_env_keys(port: int) -> list[str]:
    matches: list[str] = []
    for key in (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "ANTHROPIC_VERTEX_BASE_URL",
    ):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        try:
            parsed = urllib.parse.urlparse(raw)
        except Exception:
            continue
        try:
            parsed_port = parsed.port
        except ValueError:
            continue
        if parsed_port != port:
            continue
        host = (parsed.hostname or "").strip().lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            continue
        matches.append(key)
    return matches


def _stop_persistent_manifest_for_claude_unwrap(manifest: Any) -> str | None:
    from headroom.cli.install import _deactivate_deployment_mutations, _stop_deployment

    try:
        _deactivate_deployment_mutations(manifest)
        _stop_deployment(manifest)
        return None
    except Exception as exc:
        return str(exc)


def _unwrap_claude_route_cleanup(port: int) -> dict[str, Any]:
    manifest = _find_persistent_manifest(port)
    env_keys = _same_port_claude_env_keys(port)
    if manifest is not None:
        if _can_unwrap_stop_persistent_manifest(manifest):
            error = _stop_persistent_manifest_for_claude_unwrap(manifest)
            if error is None:
                return {
                    "kind": "persistent_stopped",
                    "manifest": manifest,
                    "env_keys": env_keys,
                }
            return {
                "kind": "persistent_failed",
                "manifest": manifest,
                "env_keys": env_keys,
                "error": error,
            }
        return {
            "kind": "persistent_residue",
            "manifest": manifest,
            "env_keys": env_keys,
        }
    return {
        "kind": "local",
        "status": _stop_local_proxy_for_unwrap(port),
        "env_keys": env_keys,
    }


def _echo_claude_unwrap_route_cleanup(result: dict[str, Any], port: int) -> bool:
    kind = str(result.get("kind") or "")
    env_keys = [str(key) for key in result.get("env_keys", []) if isinstance(key, str)]
    clean = True
    if kind == "local":
        status = str(result.get("status") or "failed")
        _echo_unwrap_proxy_stop_status(status, port)
        clean = status in {"stopped", "not_running"}
    elif kind == "persistent_stopped":
        manifest = result["manifest"]
        click.echo(
            f"  Stopped Claude-owned persistent deployment '{manifest.profile}' on port {port}."
        )
    elif kind == "persistent_residue":
        manifest = result["manifest"]
        click.echo(
            "  Warning: same-port persistent deployment "
            f"'{manifest.profile}' still owns port {port}; left it running because it is not "
            "clearly Claude-targeted."
        )
        click.echo(f"  To stop it, run `headroom install stop --profile {manifest.profile}`.")
        click.echo(
            f"  To remove it completely, run `headroom install remove --profile {manifest.profile}`."
        )
        clean = False
    elif kind == "persistent_failed":
        manifest = result["manifest"]
        click.echo(
            "  Warning: failed to stop Claude-owned persistent deployment "
            f"'{manifest.profile}' on port {port}: {result.get('error')}"
        )
        click.echo(f"  Retry with `headroom install stop --profile {manifest.profile}`.")
        clean = False
    if env_keys:
        click.echo(
            "  Warning: current shell still exports "
            + ", ".join(env_keys)
            + f" for port {port}; restart Claude and your shell or unset those variables."
        )
        clean = False
    return clean


def _echo_unwrap_proxy_stop_status(status: str, port: int) -> None:
    """Print a human-readable proxy stop result for unwrap commands."""

    if status == "stopped":
        click.echo(f"  Stopped local Headroom proxy on port {port}.")
    elif status == "not_running":
        click.echo(f"  No local Headroom proxy detected on port {port}.")
    elif status == "unidentified":
        click.echo(
            f"  Warning: port {port} is in use, but it did not look like Headroom; left it running."
        )
    elif status == "no_pid":
        click.echo(
            f"  Warning: Headroom proxy on port {port} did not expose a PID; left it running."
        )
    else:
        click.echo(f"  Warning: failed to stop Headroom proxy on port {port}; stop it manually.")


def _manifest_proxy_extensions(manifest: Any) -> list[str] | None:
    """Extension names a persistent deployment was installed with.

    Two places in the manifest can say: ``--proxy-extension`` flags in
    ``proxy_args``, which the runtime passes to the proxy verbatim (an operator
    who edited the manifest by hand), and ``HEADROOM_PROXY_EXTENSIONS`` in
    ``base_env`` (``headroom install --env ...``, the only form the installer
    writes). They are read the way the proxy reads them: click lets the flag
    outrank the environment variable, so when ``proxy_args`` names any
    extension that list is the whole answer and ``base_env`` is ignored.
    A manifest with neither is no evidence either way: the deployment's
    runtime env is layered on the launch environment, so the proxy may still
    have inherited a set. Only an explicit value (possibly empty) is an answer.
    """
    flags: list[str] = []
    args = getattr(manifest, "proxy_args", None)
    if isinstance(args, (list, tuple)):
        for i, arg in enumerate(args):
            if arg == "--proxy-extension" and i + 1 < len(args):
                flags.append(str(args[i + 1]))
            elif isinstance(arg, str) and arg.startswith("--proxy-extension="):
                flags.append(arg.partition("=")[2])
    if flags:
        values = flags
    else:
        base_env = getattr(manifest, "base_env", None)
        configured = (
            base_env.get("HEADROOM_PROXY_EXTENSIONS") if isinstance(base_env, dict) else None
        )
        if not isinstance(configured, str):
            return None
        values = [configured]
    return sorted({name.strip() for value in values for name in value.split(",") if name.strip()})


def _dedicated_proxy_extensions(port: int, manifest: Any) -> list[str] | None:
    """Extensions the proxy owning *port* runs with, for a dedicated proxy to carry.

    A wrap that cannot reuse the proxy on its port (a Copilot subscription
    seed, or a persistent deployment with other routing) starts a dedicated
    proxy from the shell environment alone. An enterprise install enables its
    savings sinks on the shared proxy as ``--proxy-extension``, so without
    this the dedicated proxy would report nothing upstream while its local
    dashboard fills (#3716). Prefers the running proxy's own answer over the
    manifest. Returns ``None`` when neither says, so the caller warns rather
    than start bare on a guess.
    """
    helpers = _live_wrap_module()
    payload = helpers._query_proxy_health(port)
    if payload is not None and not helpers._is_headroom_health(payload):
        return []  # a foreign service holds the port; it ran no extensions
    running = helpers._proxy_health_config(payload)
    found = running.get("proxy_extensions") if running is not None else None
    if isinstance(found, list):
        return sorted(str(name) for name in found)
    # No config, or a proxy too old to report the field: the manifest is the
    # next best witness.
    if manifest is not None:
        return _manifest_proxy_extensions(manifest)
    return None


def _find_persistent_manifest(port: int) -> Any:
    """Return a matching persistent deployment manifest for the requested port."""
    from headroom.install.state import list_manifests

    manifests = [manifest for manifest in list_manifests() if manifest.port == port]
    manifests.sort(key=lambda manifest: (manifest.profile != "default", manifest.profile))
    return manifests[0] if manifests else None


def _recover_persistent_proxy(port: int) -> bool:
    """Start or recover a matching persistent deployment for the requested port."""
    from headroom.install.models import SupervisorKind
    from headroom.install.runtime import (
        runtime_ownership,
        runtime_ready,
        start_detached_agent,
        start_persistent_docker,
        wait_ready,
    )
    from headroom.install.supervisors import start_supervisor

    manifest = _find_persistent_manifest(port)
    if manifest is None:
        return False

    ownership = runtime_ownership(manifest)
    if runtime_ready(manifest):
        click.echo(f"  Reusing persistent deployment '{manifest.profile}' on port {port}")
        return True

    if ownership == "docker-supervisor":
        click.echo(f"  Recovering persistent deployment '{manifest.profile}' on port {port}...")
    elif manifest.supervisor_kind == SupervisorKind.TASK.value:
        click.echo(
            f"  Warning: task-based deployment '{manifest.profile}' cannot be auto-recovered via wrap"
        )
        return False

    click.echo(f"  Recovering persistent deployment '{manifest.profile}' on port {port}...")
    try:
        if ownership == "docker-supervisor":
            start_persistent_docker(manifest)
        elif manifest.supervisor_kind == SupervisorKind.SERVICE.value:
            start_supervisor(manifest)
        else:
            start_detached_agent(manifest.profile)
    except Exception as exc:
        click.echo(
            f"  Warning: could not recover persistent deployment '{manifest.profile}': {exc}"
        )
        return False

    if wait_ready(manifest, timeout_seconds=45, require_identity=True):
        click.echo(f"  Recovered persistent deployment '{manifest.profile}' on port {port}")
        return True

    click.echo(f"  Warning: persistent deployment '{manifest.profile}' did not become ready")
    return False


def _restart_persistent_proxy(manifest: Any, port: int) -> bool:
    """Restart a persistent deployment after an idle stale-version detection."""
    from headroom.install.models import SupervisorKind
    from headroom.install.runtime import (
        runtime_ownership,
        start_detached_agent,
        start_persistent_docker,
        stop_runtime,
        wait_ready,
    )
    from headroom.install.supervisors import start_supervisor

    click.echo(
        f"  Restarting persistent deployment '{manifest.profile}' "
        f"with Headroom {_HEADROOM_VERSION}..."
    )
    try:
        if runtime_ownership(manifest) == "docker-supervisor":
            stop_runtime(manifest)
            start_persistent_docker(manifest)
        elif manifest.supervisor_kind == SupervisorKind.SERVICE.value:
            # start_supervisor performs the platform-native restart operation:
            # systemd restart, launchctl kickstart -k, or sc.exe start.
            start_supervisor(manifest)
        else:
            stop_runtime(manifest)
            start_detached_agent(manifest.profile)
    except Exception as exc:
        click.echo(
            f"  Warning: could not restart persistent deployment '{manifest.profile}': {exc}"
        )
        return False

    if wait_ready(manifest, timeout_seconds=45, require_identity=True):
        click.echo(f"  Restarted persistent deployment '{manifest.profile}' on port {port}")
        return True

    click.echo(f"  Warning: persistent deployment '{manifest.profile}' did not become ready")
    return False


def _copilot_model_configured(copilot_args: tuple[str, ...], env: dict[str, str]) -> bool:
    """Return True when Copilot BYOK model selection is configured."""
    return _copilot_model_configured_impl(copilot_args, env)


def _copilot_model_from_args(copilot_args: tuple[str, ...], env: dict[str, str]) -> str | None:
    """Resolve the Copilot model from command-line args or environment."""
    return _copilot_model_from_args_impl(copilot_args, env)


def _copilot_default_wire_api_for_model(
    model: str | None, models: list[dict[str, Any]] | None = None
) -> str:
    """Return the default OpenAI-compatible wire API for a Copilot model."""
    return _copilot_default_wire_api_for_model_impl(model, models)


def _build_copilot_native_launch_env(
    *, port: int, environ: dict[str, str], project: str | None
) -> tuple[dict[str, str], list[str]]:
    from headroom.providers.copilot.wrap import build_native_launch_env

    return build_native_launch_env(port=port, environ=environ, project=project)


def _native_api_url_supported(*, environ: Mapping[str, str] | None = None) -> bool | None:
    from headroom.providers.copilot.wrap import native_api_url_supported

    return native_api_url_supported(environ=environ)


def _should_use_copilot_oauth(
    *,
    backend: str | None,
    provider_type: str,
    env: dict[str, str],
    force_subscription: bool = False,
) -> bool:
    """Prefer a reusable Copilot OAuth session when the requested routing supports it."""
    if force_subscription:
        return True
    if env.get("COPILOT_PROVIDER_API_KEY") or env.get("COPILOT_PROVIDER_BEARER_TOKEN"):
        return False
    if provider_type == "anthropic":
        return False

    effective_backend = backend or os.environ.get("HEADROOM_BACKEND")
    if effective_backend not in (None, "", "anthropic"):
        return False

    return has_oauth_auth()


def _push_runtime_env(port: int, no_proxy: bool) -> None:
    """Hot-sync this session's live env knobs to the proxy on ``port``.

    Live knobs (the output-shaper family, the ast-grep read threshold) are read
    from the *proxy's* process environment. A proxy we reused — rather than
    started — would otherwise ignore values exported in this shell, since its
    environment was snapshotted when it first launched. Pushing them to
    ``/admin/runtime-env`` applies them in memory with no disruptive restart.

    Best-effort: a silent no-op when nothing is explicitly set, when there is no
    proxy (``--no-proxy``), when the proxy is unreachable, or when it predates
    the endpoint (older build returns 404).
    """
    if no_proxy:
        return
    from headroom.proxy import runtime_env as _rt

    payload = _rt.explicit_env(os.environ)
    if not payload:
        return

    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/admin/runtime-env",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            response.read()
    except (OSError, urllib.error.URLError, ValueError):
        return
    click.echo(f"  Synced output settings to proxy: {', '.join(sorted(payload))}")


def _ensure_proxy_unlocked(
    port: int,
    no_proxy: bool,
    *,
    learn: bool = False,
    memory: bool = False,
    agent_type: str = "unknown",
    code_graph: bool = False,
    backend: str | None = None,
    anyllm_provider: str | None = None,
    region: str | None = None,
    openai_api_url: str | None = None,
    require_openai_api_url: bool = False,
    anthropic_api_url: str | None = None,
    vertex_api_url: str | None = None,
    clear_vertex_api_url: bool = False,
    copilot_api_token: str | None = None,
    copilot_refresh_oauth_token: str | None = None,
    copilot_api_token_expires_at: float | None = None,
    factory_api_url: str | None = None,
) -> tuple[subprocess.Popen | None, int]:
    """Start or verify proxy. Returns (process_handle, actual_port).

    The public ``_ensure_proxy`` wrapper serializes callers per port before
    entering this function. Keeping the implementation separate makes the
    lock boundary explicit and ensures every health/configuration check runs
    under the same startup critical section.
    """
    helpers = _live_wrap_module()
    copilot_subscription_seed_requested = (
        bool(copilot_api_token)
        or bool(copilot_refresh_oauth_token)
        or copilot_api_token_expires_at is not None
    )
    requested_backend, requested_api_urls = helpers._effective_requested_proxy_routing(
        backend=backend,
        openai_api_url=openai_api_url,
        anthropic_api_url=anthropic_api_url,
        vertex_api_url=vertex_api_url,
        clear_vertex_api_url=clear_vertex_api_url,
        factory_api_url=factory_api_url,
    )
    # Set True when the proxy on the requested port belongs to a persistent
    # deployment whose routing config does not match this wrap: the deployment
    # owns the port and must not be reused, killed, or restarted from the
    # shared ephemeral path; the wrap starts a dedicated proxy elsewhere.
    persistent_routing_mismatch = False
    # --no-proxy reuses an already-running proxy, so backend/region/provider
    # flags (which only apply when we start one) would be silently dropped.
    if no_proxy and (backend or anyllm_provider or region):
        click.echo(
            "  Warning: --backend/--region/--anyllm-provider have no effect with --no-proxy "
            "(reusing the existing proxy)."
        )
    # A wrapper that skipped MCP registration cannot redeem hashes from
    # an older or differently configured proxy. Keep the shared proxy intact.
    file_mode = file_retrieval_requested()
    if file_mode and no_proxy:
        if (helpers._query_proxy_health(port) or {}).get("ccr_file_retrieval") is not True:
            raise click.ClickException(
                "--no-proxy requires a running file retrieval proxy when HEADROOM_CCR_RETRIEVAL=file"
            )
    if not no_proxy:
        manifest = helpers._find_persistent_manifest(port)
        dedicated_proxy = (copilot_subscription_seed_requested or file_mode) and (
            manifest is not None or helpers._check_proxy(port)
        )
        if dedicated_proxy and file_mode:
            click.echo("  Starting a dedicated file retrieval proxy for this session.")
        elif dedicated_proxy:
            click.echo(
                "  Copilot subscription seeds are session-specific; "
                "starting a dedicated local proxy instance for this wrap session."
            )
        if not dedicated_proxy and manifest is not None and helpers._foreign_listener(port):
            # The manifest's port is held by a non-Headroom service; recovery
            # can never rebind it. Skip the respawn/wait entirely and start a
            # fresh proxy on another port.
            click.echo(
                f"  Persistent deployment '{manifest.profile}' port {port} is held by a "
                "non-Headroom service; starting a fresh proxy on another port."
            )
            manifest = None
        if not dedicated_proxy and manifest is not None:
            from headroom.install.runtime import runtime_ready

            if runtime_ready(manifest):
                health_payload = helpers._query_proxy_health(port)
                running_config = helpers._proxy_health_config(health_payload)
                if running_config is None:
                    running_config = helpers._query_proxy_config(port)
                routing_mismatches = (
                    None
                    if running_config is None
                    else helpers._proxy_routing_mismatches(
                        running_config,
                        backend=requested_backend,
                        requested_api_urls=requested_api_urls,
                    )
                )
                if running_config is None:
                    click.echo(
                        f"  Persistent deployment '{manifest.profile}' on port {port} "
                        "did not expose routing config; starting a dedicated proxy "
                        "on a different port instead."
                    )
                    persistent_routing_mismatch = True
                elif routing_mismatches:
                    keys_str = ", ".join(routing_mismatches)
                    click.echo(
                        f"  Persistent deployment '{manifest.profile}' on port {port} "
                        f"has incompatible routing config ({keys_str}); "
                        "starting a dedicated proxy on a different port instead."
                    )
                    persistent_routing_mismatch = True
                elif helpers._proxy_needs_version_restart(health_payload):
                    running_version = helpers._proxy_version(health_payload) or "unknown"
                    active_sessions = helpers._proxy_active_session_count(health_payload)
                    other_wrappers = helpers._live_proxy_clients(port, exclude_self=True)
                    if active_sessions > 0 or other_wrappers:
                        detail = (
                            f"{active_sessions} active session(s)"
                            if active_sessions > 0
                            else f"{len(other_wrappers)} attached wrapper(s)"
                        )
                        click.echo(
                            f"  Proxy on port {port} is running Headroom {running_version}; "
                            f"current CLI is {_HEADROOM_VERSION}."
                        )
                        click.echo(
                            f"  Leaving it running because {detail} "
                            "are still attached; it will be restarted when idle."
                        )
                        _warn_proxy_mode_mismatch(running_config)
                        return None, port
                    if helpers._restart_persistent_proxy(manifest, port):
                        # Restarted from the manifest, whose mode need not be ours.
                        _warn_proxy_mode_mismatch(helpers._query_proxy_config(port))
                        return None, port
                    raise click.ClickException(
                        f"Persistent deployment '{manifest.profile}' on port {port} "
                        f"is running stale Headroom {running_version} and could not be restarted."
                    )
                else:
                    # Check if the running proxy has the features we need.
                    missing = []
                    if memory and not running_config.get("memory"):
                        missing.append("memory")
                    if learn and not running_config.get("learn"):
                        missing.append("learn")
                    if code_graph and not running_config.get("code_graph"):
                        missing.append("code_graph")
                    if not missing:
                        click.echo(_proxy_status_line("Proxy already running", port))
                        _warn_proxy_mode_mismatch(running_config)
                        return None, port
                # Features mismatch or config unavailable — fall through to the
                # non-persistent path which handles proxy restart. A routing
                # mismatch skips that path entirely (see flag above).
            else:
                if helpers._recover_persistent_proxy(port):
                    if not helpers._check_proxy(port):
                        return None, port

                    health_payload = helpers._query_proxy_health(port)
                    running_config = helpers._proxy_health_config(health_payload)
                    if running_config is None:
                        running_config = helpers._query_proxy_config(port)

                    if running_config is None:
                        click.echo(
                            f"  Recovered persistent deployment '{manifest.profile}' "
                            "did not expose routing config; starting a dedicated proxy "
                            "on a different port instead."
                        )
                        persistent_routing_mismatch = True
                    else:
                        routing_mismatches = helpers._proxy_routing_mismatches(
                            running_config,
                            backend=requested_backend,
                            requested_api_urls=requested_api_urls,
                        )
                        if routing_mismatches:
                            keys_str = ", ".join(routing_mismatches)
                            click.echo(
                                f"  Recovered persistent deployment '{manifest.profile}' "
                                f"has incompatible routing config ({keys_str}); "
                                "starting a dedicated proxy on a different port instead."
                            )
                            persistent_routing_mismatch = True
                        else:
                            missing = []
                            if memory and not running_config.get("memory"):
                                missing.append("memory")
                            if learn and not running_config.get("learn"):
                                missing.append("learn")
                            if code_graph and not running_config.get("code_graph"):
                                missing.append("code-graph")

                            if not missing:
                                _warn_proxy_mode_mismatch(running_config)
                                return None, port
                            flags_str = ", ".join(f"--{f}" for f in missing)
                            click.echo(
                                f"  Recovered persistent deployment '{manifest.profile}' "
                                f"is missing: {flags_str}; restarting..."
                            )
                            if helpers._restart_persistent_proxy(manifest, port):
                                # Restarted from the manifest, whose mode need not be ours.
                                _warn_proxy_mode_mismatch(helpers._query_proxy_config(port))
                                return None, port
                            raise click.ClickException(
                                f"Persistent deployment '{manifest.profile}' on port {port} "
                                "could not be restarted with requested features."
                            )
                elif helpers._check_proxy(port) and not helpers._foreign_listener(port):
                    raise click.ClickException(
                        f"Persistent deployment '{manifest.profile}' on port {port} is not healthy."
                    )
                # A foreign (non-Headroom) listener squatting the manifest's
                # port is treated like a stale deployment: fall through and
                # start a fresh proxy on another port.
            if not persistent_routing_mismatch:
                click.echo(
                    f"  Warning: persistent deployment '{manifest.profile}' on port {port} "
                    "is stale; starting a fresh proxy instead."
                )

        proxy_listener = (
            not dedicated_proxy and not persistent_routing_mismatch and helpers._check_proxy(port)
        )
        health_payload = helpers._query_proxy_health(port) if proxy_listener else None
        running_config = helpers._proxy_health_config(health_payload)
        if proxy_listener and running_config is None:
            running_config = helpers._query_proxy_config(port)
        if (
            proxy_listener
            and running_config is None
            and not helpers._is_headroom_health(health_payload)
        ):
            # TCP accepted, but /health did not identify a Headroom proxy — a
            # foreign service is squatting the port. Fall through to the port
            # search below instead of reusing (or "version-restarting") it.
            click.echo(
                f"  Port {port} is in use by a non-Headroom service; selecting another port..."
            )
            proxy_listener = False
        # Set False when the running proxy must not serve this session at all
        # (unverifiable config, or a routing-level mismatch with live clients
        # attached): fall through to a fresh start on a different port.
        reuse_running = True
        if proxy_listener:
            # Proxy is running — check if it has the features we need
            needs_restart = False
            routing_mismatches = (
                None
                if running_config is None
                else helpers._proxy_routing_mismatches(
                    running_config,
                    backend=requested_backend,
                    requested_api_urls=requested_api_urls,
                )
            )
            if running_config is None and not helpers._proxy_needs_version_restart(health_payload):
                # A proxy that exposes no config block cannot be checked for
                # feature or routing compatibility, and without a reported PID
                # it cannot be restarted either. Reusing it blindly is the
                # silent-misrouting incident class; start a dedicated proxy on
                # a free port instead (mirrors the persistent branch, which
                # already treats config-unavailable as not-reusable).
                click.echo(
                    f"  Proxy on port {port} did not expose its config; "
                    "starting a dedicated proxy on a different port instead of "
                    "reusing it unchecked."
                )
                reuse_running = False

            if helpers._proxy_needs_version_restart(health_payload):
                running_version = helpers._proxy_version(health_payload) or "unknown"
                active_sessions = helpers._proxy_active_session_count(health_payload)
                other_wrappers = helpers._live_proxy_clients(port, exclude_self=True)
                if active_sessions > 0 or other_wrappers:
                    # active_sessions only counts Codex WebSocket relay; the
                    # marker list also covers HTTP wrap clients. Either means a
                    # live session is attached, so don't restart the shared
                    # proxy out from under it — defer until idle.
                    detail = (
                        f"{active_sessions} active session(s)"
                        if active_sessions > 0
                        else f"{len(other_wrappers)} attached wrapper(s)"
                    )
                    click.echo(
                        f"  Proxy on port {port} is running Headroom {running_version}; "
                        f"current CLI is {_HEADROOM_VERSION}."
                    )
                    if routing_mismatches or running_config is None:
                        click.echo(
                            f"  Not reusing it because its routing "
                            f"{'cannot be verified' if running_config is None else 'is incompatible'}; "
                            "starting a dedicated proxy on a different port instead."
                        )
                        reuse_running = False
                    else:
                        click.echo(
                            f"  Leaving it running because {detail} "
                            "are still attached; it will be restarted when idle."
                        )
                        _warn_proxy_mode_mismatch(running_config)
                        return None, port

                else:
                    click.echo(
                        f"  Proxy on port {port} is running Headroom {running_version}; "
                        f"restarting with {_HEADROOM_VERSION}..."
                    )
                    proxy_pid = (
                        _health_pid(running_config.get("pid"))
                        if running_config is not None
                        else None
                    )
                    if proxy_pid is None:
                        raise click.ClickException(
                            f"Proxy on port {port} is stale but did not expose a PID. "
                            "Stop it manually and retry."
                        )
                    if not helpers._kill_proxy_by_pid(proxy_pid, port):
                        raise click.ClickException(
                            f"Failed to stop stale proxy (PID {proxy_pid}) on port {port}. "
                            "Stop it manually and retry."
                        )
                    needs_restart = True

            if running_config is not None:
                missing = []
                if memory and not running_config.get("memory"):
                    missing.append("memory")
                if learn and not running_config.get("learn"):
                    missing.append("learn")
                if code_graph and not running_config.get("code_graph"):
                    missing.append("code_graph")
                expected_savings_profile = helpers._wrap_agent_savings_profile(agent_type)
                if (
                    expected_savings_profile is not None
                    and running_config.get("savings_profile") != expected_savings_profile
                ):
                    missing.append("savings-profile")

                if missing and not routing_mismatches:
                    flags_str = ", ".join(
                        f if f.startswith("--") else f"--{f.replace('_', '-')}" for f in missing
                    )
                    other_wrappers = helpers._live_proxy_clients(port, exclude_self=True)
                    if other_wrappers:
                        # Another wrapper is attached to this proxy; restarting it
                        # to add flags would drop their in-flight requests. Reuse
                        # the running proxy as-is rather than disrupt them.
                        click.echo(
                            f"  Proxy on port {port} is missing: {flags_str}, but "
                            f"{len(other_wrappers)} other wrapper(s) are attached."
                        )
                        click.echo(
                            "  Leaving it running to avoid disrupting them; this "
                            "session will use the existing proxy as-is."
                        )
                    else:
                        # The stale-version branch above may already have
                        # stopped this proxy; one replacement covers both.
                        already_stopped = needs_restart
                        needs_restart = True
                        click.echo(f"  Proxy on port {port} is missing: {flags_str}")
                        click.echo("  Restarting proxy with upgraded configuration...")

                        # Merge: keep features the running proxy already has
                        memory = memory or bool(running_config.get("memory"))
                        learn = learn or bool(running_config.get("learn"))
                        code_graph = code_graph or bool(running_config.get("code_graph"))

                        proxy_pid = _health_pid(running_config.get("pid"))
                        if already_stopped:
                            click.echo("  Stale proxy already stopped; starting one replacement.")
                        elif proxy_pid is not None:
                            if not helpers._kill_proxy_by_pid(proxy_pid, port):
                                raise click.ClickException(
                                    f"Failed to stop existing proxy (PID {proxy_pid}) on port {port}. "
                                    "Stop it manually and retry."
                                )
                        else:
                            click.echo(
                                "  Warning: Running proxy does not expose PID. "
                                "Cannot restart automatically."
                            )
                            click.echo(
                                f"  Please stop the proxy on port {port} manually "
                                f"and rerun with {flags_str}."
                            )
                            _warn_proxy_mode_mismatch(running_config)
                            return None, port

                # Routing-level config (backend, upstream URLs) must match in
                # both directions. Unlike missing feature flags, reusing a
                # proxy that forwards to a backend/upstream the caller did not
                # request is broken, not degraded, so "reuse as-is" is never an
                # option here (cf. the factory-api-url fail-loud precedent on
                # the droid branch and the tenant check in wrap auggie).
                routing_mismatches = [] if needs_restart else (routing_mismatches or [])
                if routing_mismatches:
                    keys_str = ", ".join(routing_mismatches)
                    other_wrappers = helpers._live_proxy_clients(port, exclude_self=True)
                    active_sessions = helpers._proxy_active_session_count(health_payload)
                    if other_wrappers or active_sessions > 0:
                        click.echo(
                            f"  Proxy on port {port} has incompatible routing config "
                            f"({keys_str}), but live session(s) are attached."
                        )
                        click.echo(
                            "  Starting a dedicated proxy on a different port instead "
                            "of reusing or disrupting it."
                        )
                        reuse_running = False
                    else:
                        click.echo(
                            f"  Proxy on port {port} has incompatible routing config "
                            f"({keys_str}); restarting with the requested config..."
                        )
                        proxy_pid = _health_pid(running_config.get("pid"))
                        if proxy_pid is None:
                            raise click.ClickException(
                                f"Proxy on port {port} has incompatible routing config "
                                f"({keys_str}) but did not expose a PID. "
                                "Stop it manually and retry."
                            )
                        if not helpers._kill_proxy_by_pid(proxy_pid, port):
                            raise click.ClickException(
                                f"Failed to stop incompatible proxy (PID {proxy_pid}) "
                                f"on port {port}. Stop it manually and retry."
                            )
                        needs_restart = True

            if not needs_restart and reuse_running:
                click.echo(_proxy_status_line("Proxy already running", port))
                _warn_proxy_mode_mismatch(running_config)
                return None, port

        # Start (or restart) the proxy with the requested flags.
        # Subscription-seeded sessions must not claim the shared port even if
        # it is momentarily free; the persistent install or shared proxy still
        # owns that slot semantically.
        port_search_start = port + 1 if dedicated_proxy else port
        try:
            actual_port = helpers._find_available_port(port_search_start)
        except OSError as e:
            raise click.ClickException(f"Port {port} is unavailable: {e}") from e
        except RuntimeError as e:
            raise click.ClickException(str(e)) from e

        if actual_port != port:
            if dedicated_proxy:
                click.echo(
                    f"  Port {port} is reserved for the shared proxy; "
                    f"using port {actual_port} for this dedicated session instead."
                )
            else:
                click.echo(f"  Port {port} is in use, using port {actual_port} instead.")

        # This start leaves a running proxy on `port` in place and serves the
        # session from `actual_port` beside it. Whatever that proxy reports
        # through (an enterprise install's extensions) must come along, or the
        # session's traffic vanishes from the team's dashboard while the local
        # one fills (#3716).
        replaces_running_proxy = (
            dedicated_proxy or persistent_routing_mismatch or (proxy_listener and not reuse_running)
        )
        proxy_extensions: list[str] | None = None
        if replaces_running_proxy and "HEADROOM_PROXY_EXTENSIONS" not in os.environ:
            proxy_extensions = helpers._dedicated_proxy_extensions(port, manifest)
            if proxy_extensions is None:
                click.echo(
                    f"  Warning: could not read the extensions of the proxy on port {port}; "
                    f"the dedicated proxy on port {actual_port} starts without any. "
                    "Set HEADROOM_PROXY_EXTENSIONS=<names> to carry them."
                )
            elif proxy_extensions:
                click.echo(
                    f"  Extensions carried over from the proxy on port {port}: "
                    f"{','.join(proxy_extensions)}"
                )
        click.echo(f"  Starting Headroom proxy on port {actual_port}...")
        try:
            proc = cast(
                subprocess.Popen[Any],
                _live_wrap_module()._start_proxy(
                    actual_port,
                    learn=learn,
                    memory=memory,
                    agent_type=agent_type,
                    code_graph=code_graph,
                    backend=backend,
                    anyllm_provider=anyllm_provider,
                    region=region,
                    openai_api_url=openai_api_url,
                    anthropic_api_url=anthropic_api_url,
                    vertex_api_url=vertex_api_url,
                    clear_vertex_api_url=clear_vertex_api_url,
                    copilot_api_token=copilot_api_token,
                    copilot_refresh_oauth_token=copilot_refresh_oauth_token,
                    copilot_api_token_expires_at=copilot_api_token_expires_at,
                    factory_api_url=factory_api_url,
                    proxy_extensions=proxy_extensions,
                ),
            )
            click.echo(_proxy_status_line("Proxy ready", actual_port))
            return proc, actual_port
        except RuntimeError as e:
            click.echo(f"  Error: {e}")
            raise SystemExit(1) from e
    else:
        if require_openai_api_url and openai_api_url:
            # A user-chosen upstream cannot be applied to a proxy wrap does
            # not own; fail closed unless the running one already matches.
            running_config = _require_no_proxy_openai_upstream(port, openai_api_url)
            click.echo(f"  Proxy on port {port} already targets {openai_api_url}")
            _warn_proxy_mode_mismatch(running_config)
        if factory_api_url is not None:
            # Droid is pointed at this port unconditionally, so an unverified
            # listener would receive its Factory credentials. Require a
            # Headroom proxy that serves exactly the requested Factory upstream.
            payload = helpers._query_proxy_health(port) if helpers._check_proxy(port) else None
            running_config = helpers._proxy_health_config(payload)
            if not (
                isinstance(payload, dict)
                and payload.get("service") == "headroom-proxy"
                and running_config is not None
                and _normalize_proxy_api_url(
                    running_config.get("factory_api_url"), strip_provider_v1=False
                )
                == _normalize_proxy_api_url(factory_api_url, strip_provider_v1=False)
            ):
                raise click.ClickException(
                    f"--no-proxy requires a Headroom proxy on port {port} serving Factory "
                    f"upstream {factory_api_url}; start one with headroom proxy "
                    f"--factory-api-url {factory_api_url} or omit --no-proxy."
                )
        elif not helpers._check_proxy(port):
            click.echo(f"  Warning: No proxy detected on port {port}")
        elif (
            vertex_api_url
            or clear_vertex_api_url
            or os.environ.get("HEADROOM_MODE")
            or os.environ.get("HEADROOM_MIN_TOKENS") is not None
            or os.environ.get("HEADROOM_EXCLUDE_TOOLS") is not None
        ):
            health_payload = helpers._query_proxy_health(port)
            running_config = helpers._proxy_health_config(health_payload)
            if running_config is None:
                running_config = helpers._query_proxy_config(port)
            if vertex_api_url or clear_vertex_api_url:
                running_vertex_url = (
                    _normalize_proxy_api_url(running_config.get("vertex_api_url"))
                    if running_config is not None
                    else None
                )
                requested_vertex_url = _normalize_proxy_api_url(vertex_api_url)
                if running_vertex_url != requested_vertex_url:
                    click.echo(
                        "  Warning: --no-proxy is set, but the running proxy does not "
                        "advertise the requested Vertex target. Requests may still go "
                        "to the proxy's existing Vertex upstream."
                    )
            _warn_proxy_mode_mismatch(running_config)
        return None, port


@contextmanager
def _proxy_start_lock(port: int) -> Any:
    """Serialize wrap proxy startup across processes sharing a port.

    A proxy can spend tens of seconds loading optional ML components before it
    binds its socket. Without this lock, two concurrent ``headroom wrap``
    commands both see an unavailable health endpoint, choose the same port,
    and race to spawn a listener. The lock is deliberately held through the
    health/configuration checks and startup, then released once the proxy is
    ready (or startup fails). Lock files are retained so an interrupted
    process cannot create an inode-replacement race for another waiter.
    """
    from headroom import paths as _paths

    lock_path = _paths.proxy_start_lock_path(port)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = open(lock_path, "a+b")  # noqa: SIM115
    except OSError:
        # Locking is a race-prevention enhancement, not a reason to make wrap
        # unusable when a read-only/custom workspace cannot hold state. The
        # existing port bind remains the final safety check in that degraded
        # environment.
        yield
        return
    with _locked_file(lock_file):
        yield


def _proxy_status_line(status: str, port: int) -> str:
    """One banner line for the proxy, naming its host:port once (#3426)."""
    return f"  {status} — dashboard: http://127.0.0.1:{port}/dashboard"


@wraps(_ensure_proxy_unlocked)
def _ensure_proxy(
    port: int,
    no_proxy: bool,
    **kwargs: Any,
) -> tuple[subprocess.Popen | None, int]:
    """Start or reuse a proxy without racing another wrap on the same port."""
    if no_proxy:
        return _ensure_proxy_unlocked(port, no_proxy, **kwargs)
    with _proxy_start_lock(port):
        # Re-checking is part of the lock boundary: a concurrent wrapper may
        # have finished startup while this caller was waiting for the lock.
        return _ensure_proxy_unlocked(port, no_proxy, **kwargs)


def _client_marker_path(port: int) -> Path:
    """Path to this process's wrap-client marker for ``port``.

    Mode 0700: markers carry ``cwd``/``session_token`` the proxy treats as
    an authoritative binding, so only the invoking OS user may read them.
    """
    from headroom import paths as _paths

    d = _paths.proxy_clients_dir(port)
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(d, 0o700)
    except OSError:
        pass
    return d / f"{os.getpid()}.json"


def _proc_identity(pid: int) -> tuple[str, float] | None:
    """Module-level alias of :func:`headroom._subprocess.proc_identity`.

    Kept as a function (not an assignment) so tests can monkeypatch
    ``wrap._proc_identity`` and have ``_identity_mismatch`` pick the patch up
    through the module-global lookup below.
    """
    return proc_identity(pid)


def _register_proxy_client(port: int, *, session_token: str | None = None) -> None:
    """Register this wrap process as a live client of the shared proxy.

    Also records ``cwd`` (wrap is the coding-agent CLI's real blocking
    parent, so this is authoritative) and, if given, ``session_token`` --
    also injected into the wrapped CLI's headers so the proxy can resolve
    which registered cwd a request belongs to.

    Best-effort: a failed write just means our marker is missing, and
    :func:`_live_proxy_clients`'s liveness pruning is the real safety net.
    """
    try:
        payload: dict[str, Any] = {
            "pid": os.getpid(),
            "started_at": time.time(),
            "cwd": os.getcwd(),
        }
        if session_token:
            payload["session_token"] = session_token
        ident = _proc_identity(os.getpid())
        if ident is not None:
            payload["start_src"], payload["start_time"] = ident
        _write_text(_client_marker_path(port), json.dumps(payload))
    except OSError:
        pass


def _unregister_proxy_client(port: int) -> None:
    """Remove this process's client marker (idempotent)."""
    try:
        _client_marker_path(port).unlink(missing_ok=True)
    except OSError:
        pass


def _pid_alive(pid: int) -> bool:
    """Return True if ``pid`` names a live process.

    Thin wrapper over the shared Windows-safe helper so the marker-cleanup path
    and the install/runtime status path use one liveness probe (see #1544).
    """
    return pid_alive(pid)


def _identity_mismatch(src: Any, recorded: Any, pid: int) -> bool:
    """Delegate to the shared comparison, resolving the identity probe through
    this module so monkeypatched ``_proc_identity`` keeps working in tests."""
    return _shared_identity_mismatch(src, recorded, pid, identity_fn=_proc_identity)


def _marker_pid_reused(marker: Path, pid: int) -> bool:
    """True only if the live ``pid`` is *provably* a different process than the
    one that wrote ``marker`` (i.e. the PID was recycled after a crash).
    """
    try:
        rec = json.loads(_read_text(marker))
    except (OSError, ValueError):
        return False
    if not isinstance(rec, dict):
        return False
    return _identity_mismatch(rec.get("start_src"), rec.get("start_time"), pid)


def _live_proxy_clients(port: int, *, exclude_self: bool = True) -> list[int]:
    """Live wrap-client PIDs for ``port``, pruning stale markers as we go."""
    from headroom import paths as _paths

    d = _paths.proxy_clients_dir(port)
    if not d.exists():
        return []
    me = os.getpid()
    live: list[int] = []
    for marker in d.glob("*.json"):
        try:
            pid = int(marker.stem)
        except ValueError:
            continue
        # Stale if the PID is gone, or recycled by an unrelated process.
        if not _pid_alive(pid) or _marker_pid_reused(marker, pid):
            try:
                marker.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        if not (exclude_self and pid == me):
            live.append(pid)
    return live


def _make_cleanup(proxy_proc_holder: list, port: int | list[int] = 8787) -> Any:
    """Create marker cleanup for a successfully launched wrap session.

    ``port`` can be an ``int`` or a ``list[int]``.  When a port fallback occurs
    (``_ensure_proxy`` ups the port because the requested one is busy), the
    caller can update ``port[0]`` in-place and the closure picks it up.

    Normal wrapper exit only unregisters its marker. The wrap-owned proxy's
    watchdog owns final shutdown so active markerless HTTP or WebSocket traffic
    receives a full grace period. Startup rollback and explicit stop commands
    retain direct process termination.
    """

    def cleanup(signum: int | None = None, frame: Any = None) -> None:
        p = port[0] if isinstance(port, list) else port
        _unregister_proxy_client(p)

    return cleanup


def _ignore_child_sigint(signum: int | None = None, frame: Any = None) -> None:
    """Keep the wrapper alive when Ctrl-C is intended for the child CLI."""

    return None


def _exit_on_signal(signum: int | None = None, frame: Any = None) -> None:
    """Unwind on SIGTERM/SIGHUP so the ``finally`` block actually runs.

    Registering ``cleanup`` itself as the handler did not achieve what its call
    site documented. A Python signal handler that returns normally does not
    unwind the stack -- under PEP 475 the interrupted ``waitpid`` is simply
    retried -- so the ``finally`` that restores ``settings.local.json`` never
    ran, while the handler had already terminated the proxy underneath a child
    that was still alive. Raising SystemExit reverses that: the settings are
    restored and cleanup runs exactly once, from ``finally`` (#3205).
    """
    raise SystemExit(128 + int(signum or 0))


def _launch_tool(
    binary: str,
    args: tuple,
    env: dict[str, str],
    port: int,
    no_proxy: bool,
    tool_label: str,
    env_vars_display: list[str],
    *,
    learn: bool = False,
    memory: bool = False,
    agent_type: str = "unknown",
    code_graph: bool = False,
    backend: str | None = None,
    anyllm_provider: str | None = None,
    region: str | None = None,
    openai_api_url: str | None = None,
    anthropic_api_url: str | None = None,
    copilot_api_token: str | None = None,
    copilot_refresh_oauth_token: str | None = None,
    copilot_api_token_expires_at: float | None = None,
    factory_api_url: str | None = None,
    configure_launch: Callable[
        [int, tuple, dict[str, str], list[str]],
        tuple[tuple, dict[str, str], list[str]],
    ]
    | None = None,
) -> None:
    """Common logic: start proxy, launch tool, clean up."""
    proxy_holder: list[subprocess.Popen | None] = [None]
    port_holder: list[int] = [port]
    cleanup = _make_cleanup(proxy_holder, port_holder)
    signal.signal(signal.SIGINT, _ignore_child_sigint)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    # Terminal close / tmux kill-session sends SIGHUP, not SIGTERM. Without
    # this the wrapper dies unhandled, the `finally` below never runs, and
    # the proxy it spawned is reparented to PID 1 and leaks. Mirrors the
    # SIGHUP handling on the `claude` path.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _exit_on_signal)

    try:
        click.echo()
        padded = f"HEADROOM WRAP: {tool_label}".center(47)
        click.echo("  ╔═══════════════════════════════════════════════╗")
        click.echo(f"  ║{padded}║")
        click.echo("  ╚═══════════════════════════════════════════════╝")
        click.echo()

        _register_proxy_client(port)
        proxy_holder[0], actual_port = _ensure_proxy(
            port,
            no_proxy,
            learn=learn,
            memory=memory,
            agent_type=agent_type,
            code_graph=code_graph,
            backend=backend,
            anyllm_provider=anyllm_provider,
            region=region,
            openai_api_url=openai_api_url,
            anthropic_api_url=anthropic_api_url,
            copilot_api_token=copilot_api_token,
            copilot_refresh_oauth_token=copilot_refresh_oauth_token,
            copilot_api_token_expires_at=copilot_api_token_expires_at,
            factory_api_url=factory_api_url,
        )
        if actual_port != port:
            _unregister_proxy_client(port)
            _register_proxy_client(actual_port)
        port_holder[0] = actual_port
        _push_runtime_env(actual_port, no_proxy)

        # Let Headroom commands launched inside the wrapped session target the
        # proxy's actual port, including fallback/dedicated-session ports.
        env["HEADROOM_PORT"] = str(actual_port)

        # If port fell back, update environment URLs to point at the actual port.
        if actual_port != port:
            for k, v in dict(env).items():
                env[k] = v.replace(f"127.0.0.1:{port}", f"127.0.0.1:{actual_port}")
            env_vars_display = [
                line.replace(f"127.0.0.1:{port}", f"127.0.0.1:{actual_port}")
                for line in env_vars_display
            ]

        if configure_launch is not None:
            args, env, env_vars_display = configure_launch(actual_port, args, env, env_vars_display)

        # Reduce-at-source: fill in SAFE quiet-CLI env defaults for the launched
        # agent (git/npm/pip/pytest emit less noise), unless the user opted out.
        # Applies to every wrapped tool since they all launch through here.
        _quiet_written = _configure_quiet_cli_env(env)

        click.echo()
        click.echo(f"  Launching {tool_label} (API routed through Headroom)...")
        for var in env_vars_display:
            click.echo(f"  {var}")
        if _quiet_written:
            click.echo(
                f"  Quiet CLI defaults: {', '.join(_quiet_written)} (opt out: {_QUIET_CLI_ENV}=0)"
            )
        if args:
            click.echo(f"  Extra args: {' '.join(args)}")
        _print_telemetry_notice()
        click.echo()

        result = subprocess.run([binary, *args], env=env)
        raise SystemExit(result.returncode)

    except SystemExit:
        raise
    except Exception as e:
        click.echo(f"  Error: {e}")
        raise SystemExit(1) from e
    finally:
        cleanup()


def _run_checked(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    action: str,
) -> subprocess.CompletedProcess[str]:
    """Run subprocess and raise a ClickException with actionable context on failure."""
    try:
        return run(
            cmd,
            cwd=str(cwd) if cwd else None,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as e:
        raise click.ClickException(f"{action} failed: command not found: {cmd[0]}") from e
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or "").strip()
        stdout = (e.stdout or "").strip()
        details = stderr or stdout or f"exit code {e.returncode}"
        raise click.ClickException(f"{action} failed: {details}") from e


def _resolve_openclaw_extensions_dir(openclaw_bin: str) -> Path:
    """Resolve OpenClaw extension root from active config file path."""
    result = _run_checked([openclaw_bin, "config", "file"], action="openclaw config file")
    lines = result.stdout.strip().splitlines()
    config_path_str = lines[-1].strip() if lines else ""
    if not config_path_str:
        raise click.ClickException(
            "Unable to resolve OpenClaw config path from `openclaw config file`."
        )
    config_path = Path(config_path_str).expanduser()
    return config_path.parent / "extensions"


def _read_openclaw_config_value(openclaw_bin: str, path: str) -> Any | None:
    """Read an OpenClaw config value when present, returning None on missing paths."""
    result = run(
        [openclaw_bin, "config", "get", path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None

    output = result.stdout.strip()
    if not output:
        return None

    try:
        return json.loads(output)
    except json.JSONDecodeError:
        return output


def _decode_openclaw_entry_json(raw_value: str | None) -> Any | None:
    """Decode a JSON payload captured from `openclaw config get` when available."""
    return _decode_openclaw_entry_json_impl(raw_value)


def _build_openclaw_plugin_entry(
    *,
    existing_entry: Any,
    proxy_port: int,
    startup_timeout_ms: int,
    python_path: str | None,
    no_auto_start: bool,
    gateway_provider_ids: tuple[str, ...] | None,
    enabled: bool,
) -> dict[str, object]:
    """Merge managed Headroom plugin settings with any existing entry payload."""
    return _build_openclaw_plugin_entry_impl(
        existing_entry=existing_entry,
        proxy_port=proxy_port,
        startup_timeout_ms=startup_timeout_ms,
        python_path=python_path,
        no_auto_start=no_auto_start,
        gateway_provider_ids=gateway_provider_ids,
        enabled=enabled,
    )


def _build_openclaw_unwrap_entry(existing_entry: Any) -> dict[str, object]:
    """Disable the managed plugin while preserving unrelated user config."""
    return _build_openclaw_unwrap_entry_impl(existing_entry)


def _write_openclaw_plugin_entry(openclaw_bin: str, entry: dict[str, object]) -> None:
    """Persist the Headroom plugin config entry."""
    _run_checked(
        [
            openclaw_bin,
            "config",
            "set",
            "plugins.entries.headroom",
            json.dumps(entry, separators=(",", ":")),
            "--strict-json",
        ],
        action="openclaw config set plugins.entries.headroom",
    )


def _set_openclaw_context_engine_slot(openclaw_bin: str, engine_id: str) -> None:
    """Persist the selected OpenClaw context engine slot."""
    _run_checked(
        [
            openclaw_bin,
            "config",
            "set",
            "plugins.slots.contextEngine",
            json.dumps(engine_id),
            "--strict-json",
        ],
        action="openclaw config set plugins.slots.contextEngine",
    )


def _restart_or_start_openclaw_gateway(openclaw_bin: str) -> tuple[str, str]:
    """Restart the gateway when running, otherwise start it."""
    restart_result = run(
        [openclaw_bin, "gateway", "restart"],
        capture_output=True,
        text=True,
    )
    if restart_result.returncode == 0:
        output = restart_result.stdout.strip() or restart_result.stderr.strip()
        return "restarted", output

    start_result = _run_checked(
        [openclaw_bin, "gateway", "start"],
        action="openclaw gateway start",
    )
    output = start_result.stdout.strip() or start_result.stderr.strip()
    return "started", output


def _copy_openclaw_plugin_into_extensions(
    *,
    plugin_dir: Path,
    openclaw_bin: str,
) -> Path:
    """Fallback install path when `openclaw plugins install` is blocked on linked source."""
    dist_dir = plugin_dir / "dist"
    if not dist_dir.exists():
        raise click.ClickException(
            f"Plugin dist folder missing at {dist_dir}. Build the plugin first."
        )
    hook_shim_dir = plugin_dir / "hook-shim"
    if not hook_shim_dir.exists():
        raise click.ClickException(
            f"Plugin hook-shim folder missing at {hook_shim_dir}. Build the plugin first."
        )

    extensions_dir = _resolve_openclaw_extensions_dir(openclaw_bin)
    target_dir = extensions_dir / "headroom"
    target_dist = target_dir / "dist"
    target_hook_shim = target_dir / "hook-shim"
    target_dir.mkdir(parents=True, exist_ok=True)
    if target_dist.exists():
        shutil.rmtree(target_dist)
    if target_hook_shim.exists():
        shutil.rmtree(target_hook_shim)
    shutil.copytree(dist_dir, target_dist)
    shutil.copytree(hook_shim_dir, target_hook_shim)

    for filename in ("openclaw.plugin.json", "package.json", "README.md"):
        source = plugin_dir / filename
        if source.exists():
            shutil.copy2(source, target_dir / filename)

    return target_dir


@main.group()
@click.pass_context
def wrap(ctx: click.Context) -> None:
    """Wrap CLI tools to run through Headroom.

    \b
    Starts a Headroom proxy, configures the environment, and launches
    the target tool so all API calls route through Headroom automatically.

    \b
    Supported tools (one Click subcommand per tool):
        headroom wrap claude              # Claude Code (Anthropic)
        headroom wrap codex               # OpenAI Codex CLI
        headroom wrap copilot -- --model claude-sonnet-4-20250514
        headroom wrap vscode             # VS Code Copilot (preserves model picker)
        headroom wrap vscode-claude      # VS Code Claude Code extension
        headroom wrap aider               # Aider
        headroom wrap openclaude          # OpenClaude
        headroom wrap vibe                # Mistral Vibe
        headroom wrap grok                # Grok CLI (xAI)
        headroom wrap cursor              # Cursor (prints config instructions)
        headroom wrap antigravity         # Antigravity IDE (prints config instructions)
        headroom wrap grok-build          # Grok Build (updates ~/.grok/config.toml)
        headroom wrap cline               # Cline (VS Code; prints config instructions)
        headroom wrap continue            # Continue (VS Code/JetBrains; injects systemMessage)
        headroom wrap goose               # Goose (Block) CLI
        headroom wrap openhands           # OpenHands CLI
        headroom wrap openclaw            # OpenClaw plugin bootstrap
        headroom wrap opencode            # OpenCode CLI
        headroom wrap omp                 # Oh My Pi CLI
        headroom wrap zcode               # ZCode desktop app setup

    \b
    `wrap` vs `proxy`:
        - `headroom wrap <tool>` — convenience: starts the proxy for you,
          sets the right env vars, and launches the wrapped CLI.
        - `headroom proxy` — just the proxy. Use this with any
          OpenAI/Anthropic-compatible client by setting
          ANTHROPIC_BASE_URL / OPENAI_BASE_URL yourself.

    \b
    `openclaw` is a separate tool — different from opencode.
    """
    if _should_purge_context_tools(ctx):
        _report_context_tool_purge()
    # Every wrap path copies os.environ into the launched agent and the proxy,
    # and probes the proxy over loopback itself, so one fix here covers all.
    added = _ensure_loopback_no_proxy(os.environ)
    if added:
        # stderr: `wrap <tool> --prepare-only` prints machine-read JSON on stdout.
        click.echo(
            f"  Added 127.0.0.1,localhost,::1 to {'/'.join(added)} so the agent reaches "
            "Headroom directly instead of through your HTTP proxy.",
            err=True,
        )


_LOOPBACK_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "::1")


def _ensure_loopback_no_proxy(env: MutableMapping[str, str]) -> list[str]:
    """Exempt loopback from ``HTTP(S)_PROXY`` in ``env``; return the vars written.

    With a corporate proxy exported and no loopback entry in ``NO_PROXY``, an
    agent sends its ``http://127.0.0.1:<port>`` requests to the corporate proxy,
    which cannot reach this machine and answers with a block page or 502.
    ``NO_PROXY`` and ``no_proxy`` are merged before writing both, because tools
    disagree on which spelling wins and dropping either side's entries would
    re-route the user's own internal hosts.
    """
    from headroom.proxy.tls_diagnostics import loopback_no_proxy_gap

    if loopback_no_proxy_gap(env) is None:
        return []
    merged: list[str] = []
    for var in ("NO_PROXY", "no_proxy"):
        for entry in env.get(var, "").split(","):
            entry = entry.strip()
            if entry and entry not in merged:
                merged.append(entry)
    merged.extend(h for h in _LOOPBACK_NO_PROXY_HOSTS if h not in merged)
    value = ",".join(merged)
    written = [var for var in ("NO_PROXY", "no_proxy") if env.get(var) != value]
    for var in written:
        env[var] = value
    return written


@main.group()
@click.pass_context
def unwrap(ctx: click.Context) -> None:
    """Undo durable Headroom wrapping for supported tools."""
    if _should_purge_context_tools(ctx):
        _report_context_tool_purge()


@wrap.command("selfheal", hidden=True)
@click.option("--marker", default=None, hidden=True)
def wrap_selfheal(marker: str | None) -> None:
    """Session-start self-heal for a wrap base_url left by a dead proxy (#2221).

    Installed as a SessionStart-only hook by ``wrap claude`` so a session that
    only ran ``wrap`` (never ``init``) still recovers a stale ``ANTHROPIC_BASE_URL``
    when its proxy died without cleanup. Best-effort and never raises.
    """
    del marker
    _selfheal_dead_wrap_base_url()


# ======================================================================# Claude Code
# ======================================================================
# Hostnames that mean "this machine" — used to avoid feeding the proxy its own
# URL back as the upstream when the user already had ANTHROPIC_BASE_URL pointed
# at a previous Headroom instance.
_LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


def _detect_inbound_anthropic_upstream(port: int) -> str | None:
    """Return a pre-set ANTHROPIC_BASE_URL that is NOT this proxy, else None.

    Issue #1353: users who already route Claude Code at a LiteLLM (or any
    custom Anthropic-compatible) gateway via ``ANTHROPIC_BASE_URL`` lose that
    routing when they run ``headroom wrap claude`` — wrap overwrites
    ANTHROPIC_BASE_URL with the local proxy URL and silently forwards to
    api.anthropic.com instead of the LiteLLM URL the user configured. Treat
    the pre-existing value as the proxy's upstream so compression layers on
    top of the user's gateway instead of replacing it. URLs pointing at this
    proxy instance are ignored to avoid a self-referential forwarding loop.
    """

    base_url = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip()
    if not base_url:
        return None
    try:
        parsed = urllib.parse.urlsplit(base_url)
    except ValueError:
        return None
    hostname = (parsed.hostname or "").lower()
    if hostname in _LOCAL_HOSTNAMES:
        try:
            parsed_port = parsed.port
        except ValueError:
            return None
        if parsed_port == port:
            return None
    return base_url


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@_serena_instructions_option
# no "-p" short alias here: claude's own -p/--print must fall through to CLAUDE_ARGS
@proxy_port_option("--port")
@click.option(
    "--no-mcp",
    is_flag=True,
    help="Skip headroom MCP server registration (compression markers will be unactionable)",
)
@_code_memory_option
@_code_memory_scope_option
@_legacy_code_memory_options
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable the proxy's live code-graph file watcher for the current project.",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option(
    "--project-settings",
    "--project-settings-injection",
    "project_settings",
    is_flag=True,
    help=(
        "Write .claude/settings.local.json so daemon-spawned Claude workers inherit "
        "Headroom routing. Env: HEADROOM_CLAUDE_PROJECT_SETTINGS=1."
    ),
)
@click.option(
    "--learn", is_flag=True, help="Enable live traffic learning (patterns saved to MEMORY.md)"
)
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--tool-search",
    "tool_search",
    default=None,
    metavar="MODE",
    help=(
        "Keep Claude Code's on-demand tool loading (deferral) active through the "
        "proxy. MODE is true (default), auto, auto:N, or false. Without it, a "
        "custom ANTHROPIC_BASE_URL makes Claude Code load every tool schema "
        "eagerly, inflating local context (issue #746). A pre-set "
        "ENABLE_TOOL_SEARCH env var is respected."
    ),
)
@click.option(
    "--backend",
    default=None,
    help="API backend for the proxy: 'anthropic' (default), 'litellm-vertex_ai', etc. "
    "(env: HEADROOM_BACKEND). For Vertex, prefer CLAUDE_CODE_USE_VERTEX=1 (native, "
    "keeps your GCP auth) over a litellm backend.",
)
@click.option(
    "--region",
    default=None,
    help="Cloud region for Vertex/Bedrock backends (env: HEADROOM_REGION).",
)
@click.option(
    "--1m",
    "context_1m",
    is_flag=True,
    help=(
        "Preserve the 1M context window. Behind a custom ANTHROPIC_BASE_URL "
        "Claude Code drops the context-1m beta header and caps at 200k; this "
        "sets ANTHROPIC_MODEL=<opus>[1m] on the launched process so the 1M "
        "window activates through the proxy (issue #1158)."
    ),
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("claude_args", nargs=-1, type=click.UNPROCESSED)
def claude(
    port: int,
    no_mcp: bool,
    no_tokensave: bool,
    serena: bool,
    no_serena: bool,
    code_graph: bool,
    no_proxy: bool,
    project_settings: bool,
    learn: bool,
    memory: bool,
    tool_search: str | None,
    backend: str | None,
    region: str | None,
    context_1m: bool,
    verbose: bool,
    prepare_only: bool,
    claude_args: tuple,
) -> None:
    """Launch Claude Code through Headroom proxy.

    \b
    Sets ANTHROPIC_BASE_URL to route all Anthropic API calls through Headroom.
    All unknown flags are passed through to claude (e.g. --resume, --model).

    \b
    Examples:
        headroom wrap claude                    # Start proxy + claude
        headroom wrap claude --memory           # With persistent memory
        headroom wrap claude --resume <id>      # Resume a session
        headroom wrap claude -- -p              # Claude in print mode
        headroom wrap claude --no-mcp           # Skip MCP retrieve tool registration
        headroom wrap claude --project-settings # Persist proxy routing in .claude/settings.local.json
        headroom wrap claude --code-memory serena  # Also register the Serena code-memory MCP
        headroom wrap claude --code-memory-scope user  # Serena in every session, not just here
        headroom wrap claude --1m               # Preserve the 1M context window
    """
    if prepare_only:
        return

    claude_bin = _require_binary(
        "claude", install_hint="Install Claude Code: https://docs.anthropic.com/en/docs/claude-code"
    )

    # Validate --tool-search up front so a typo fails before we start the proxy.
    if tool_search is not None:
        tool_search = _normalize_tool_search_mode(tool_search)

    proxy_holder: list[subprocess.Popen | None] = [None]
    _saved_base_url: list[str | None] = [None]  # previous settings.json value for restore
    _tool_search_not_written = object()
    _saved_tool_search: list[object | str | None] = [_tool_search_not_written]
    _session_settings_files: list[Path] = []
    _settings_foundry: list[bool] = [False]
    _wrote_project_settings: list[bool] = [False]
    port_holder: list[int] = [port]
    _settings_vertex: list[bool] = [False]
    # Bind before the try so the finally can always reference it. It is otherwise
    # only assigned inside the try (after _ensure_proxy, which can raise), so an
    # early proxy-start failure would make the finally raise UnboundLocalError,
    # masking the real error and skipping cleanup(). Mirrors the holders above.
    _wrap_settings_path = Path.cwd() / ".claude" / "settings.local.json"
    _claude_env_sources = _claude_env_layers(_wrap_settings_path)
    _raise_on_claude_auth_conflict(_claude_env_sources)
    # What Claude Code will see, with the source of each value.
    _claude_env = claude_effective_env(*_claude_env_sources)
    _bedrock_value, _bedrock_source = _claude_env.get(_CLAUDE_BEDROCK_ENV, ("", ""))
    # Claude Code picks Bedrock over Vertex and Foundry when the flags overlap.
    bedrock_on = _is_env_truthy(_bedrock_value)
    cleanup = _make_cleanup(proxy_holder, port_holder)
    signal.signal(signal.SIGINT, _ignore_child_sigint)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    if hasattr(signal, "SIGHUP"):
        # Terminal close / tmux kill-session sends SIGHUP, not SIGTERM — without
        # this, the finally block's base_url restore never runs (issue #1768).
        signal.signal(signal.SIGHUP, _exit_on_signal)

    # Memory sync BEFORE proxy startup — sync headroom DB ↔ Claude's files
    if memory:
        try:
            _sync_db = str(_prepare_project_memory_db())
            _sync_user = os.environ.get("USER", os.environ.get("USERNAME", "default"))

            click.echo(f"  Syncing memory (user={_sync_user})...")
            sync_result = run(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "headroom.memory.sync",
                    "--db",
                    _sync_db,
                    "--user",
                    _sync_user,
                    "--agent",
                    "claude",
                    "--force",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                env=python_child_env(),
            )
            if sync_result.returncode == 0 and sync_result.stdout.strip():
                import json as _json

                stats = _json.loads(sync_result.stdout.strip().split("\n")[-1])
                imp, exp, ms = stats["imported"], stats["exported"], stats["ms"]
                if imp or exp:
                    click.echo(f"  Memory synced: {imp} imported, {exp} exported ({ms}ms)")
                else:
                    click.echo(f"  Memory: up to date ({ms}ms)")
            elif sync_result.returncode != 0:
                click.echo(f"  Warning: memory sync error: {sync_result.stderr[-200:]}")
        except Exception as e:
            click.echo(f"  Warning: memory sync failed: {e}")

    try:
        click.echo()
        click.echo("  ╔═══════════════════════════════════════════════╗")
        click.echo("  ║            HEADROOM WRAP: CLAUDE              ║")
        click.echo("  ╚═══════════════════════════════════════════════╝")
        click.echo()

        # Detect Foundry mode: Claude Code uses ANTHROPIC_FOUNDRY_BASE_URL instead of
        # ANTHROPIC_BASE_URL when CLAUDE_CODE_USE_FOUNDRY=1 is set.
        # Users typically set ANTHROPIC_FOUNDRY_RESOURCE (the resource name) rather
        # than the full ANTHROPIC_FOUNDRY_BASE_URL.  When the URL is absent we derive
        # it from the resource name so the proxy has an upstream to forward to.
        foundry_upstream = None
        if os.environ.get("CLAUDE_CODE_USE_FOUNDRY") and not bedrock_on:
            foundry_upstream = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
            if not foundry_upstream:
                resource = os.environ.get("ANTHROPIC_FOUNDRY_RESOURCE", "").strip()
                if resource:
                    foundry_upstream = _foundry_upstream_url(resource)

        # Detect Vertex mode: with CLAUDE_CODE_USE_VERTEX=1, Claude Code IGNORES
        # ANTHROPIC_BASE_URL and authenticates to Google Vertex with GCP ADC. The
        # documented way to route its Vertex :rawPredict / :streamRawPredict
        # traffic through a gateway is ANTHROPIC_VERTEX_BASE_URL. Point it at
        # Headroom and the proxy compresses the request, then forwards to the
        # real regional Vertex host (derived per-request from the path's
        # location) using Claude Code's own ADC token — no API key, no creds held
        # by Headroom. This is the turnkey Vertex compression path.
        use_vertex = bool(os.environ.get("CLAUDE_CODE_USE_VERTEX")) and not bedrock_on
        proxy_url = _claude_proxy_base_url(port)
        vertex_upstream = _vertex_target_api_url_from_claude_env(proxy_url) if use_vertex else None

        # Bedrock mode: with CLAUDE_CODE_USE_BEDROCK=1, Claude Code ignores
        # ANTHROPIC_BASE_URL and calls AWS itself, so Headroom saw nothing. Run
        # it in Anthropic mode against a proxy on the Bedrock backend instead;
        # the proxy calls Bedrock with the user's AWS credentials. The flag
        # often lives in a settings file, which outranks the shell, so it is
        # overridden with --settings below.
        # When that cannot be done safely, say Headroom is bypassed instead.
        bedrock_bypass = (
            _claude_bedrock_bypass_reason(
                _claude_env,
                managed_source=str(_claude_managed_settings_path()),
                backend=backend or os.environ.get("HEADROOM_BACKEND"),
                no_proxy=no_proxy,
                claude_args=claude_args,
            )
            if bedrock_on
            else None
        )
        use_bedrock = bedrock_on and bedrock_bypass is None
        if use_bedrock:
            # The proxy runs on the shell environment; give it the AWS settings
            # Claude Code would have used, including ones a settings file cleared.
            for key in _CLAUDE_BEDROCK_AWS_KEYS:
                if key in _claude_env:
                    os.environ[key] = _claude_env[key][0]
                else:
                    os.environ.pop(key, None)
            backend = backend or os.environ.get("HEADROOM_BACKEND") or "bedrock"
            # _start_proxy falls back to HEADROOM_REGION itself; it is repeated
            # here so AWS_REGION only applies when neither is set.
            region = (
                region
                or os.environ.get("HEADROOM_REGION")
                or os.environ.get("AWS_REGION")
                or os.environ.get("AWS_DEFAULT_REGION")
            )

        # Issue #1353: when none of the explicit override channels (Foundry,
        # Vertex, ANTHROPIC_TARGET_API_URL) apply, inherit a pre-existing
        # ANTHROPIC_BASE_URL as the upstream so wrap doesn't silently revert
        # the user's LiteLLM/custom-gateway routing back to api.anthropic.com.
        custom_upstream: str | None = None
        if (
            not foundry_upstream
            and not use_vertex
            and not use_bedrock
            and not os.environ.get("ANTHROPIC_TARGET_API_URL")
        ):
            custom_upstream = _detect_inbound_anthropic_upstream(port)

        upstream_for_proxy = foundry_upstream or custom_upstream

        # One token for the whole session -- written into the marker below
        # and, further down, into the header the wrapped CLI sends.
        _session_token = secrets.token_urlsafe(32)
        _register_proxy_client(port, session_token=_session_token)
        proxy_holder[0], actual_port = _ensure_proxy(
            port,
            no_proxy,
            learn=learn,
            memory=memory,
            agent_type="claude",
            code_graph=code_graph,
            backend=backend,
            region=region,
            anthropic_api_url=upstream_for_proxy,
            vertex_api_url=vertex_upstream,
            clear_vertex_api_url=use_vertex and vertex_upstream is None,
        )
        if actual_port != port:
            _unregister_proxy_client(port)
            _register_proxy_client(actual_port, session_token=_session_token)
        port_holder[0] = actual_port
        _push_runtime_env(actual_port, no_proxy)

        if not no_mcp and not file_retrieval_requested():
            from headroom.mcp_registry import ClaudeRegistrar

            _setup_headroom_mcp(ClaudeRegistrar(), actual_port, verbose=verbose)
        elif verbose:
            click.echo("  Skipping MCP retrieve tool (--no-mcp or file retrieval)")

        # Coding-task compressor: Serena (retires any legacy tokensave entry).
        # Registered per project by default so a Serena that cannot start takes
        # down this project's sessions only, never every Claude Code session on
        # the machine (#2787). --code-memory-scope user restores the old
        # machine-wide registration. The Headroom MCP registrar above keeps user
        # scope: it is our own server and every wrap exercises it.
        from headroom.mcp_registry import CLAUDE_SERENA_CONTEXT, ClaudeRegistrar

        _setup_coding_compressor(
            ClaudeRegistrar(scope=_claude_code_memory_scope()),
            serena_context=CLAUDE_SERENA_CONTEXT,
            serena=serena,
            no_serena=no_serena,
            no_tokensave=no_tokensave,
            verbose=verbose,
        )

        proxy_url = _claude_proxy_base_url(actual_port)
        click.echo()
        click.echo("  Launching Claude Code (API routed through Headroom)...")
        if use_vertex:
            click.echo(
                f"  Vertex mode: ANTHROPIC_VERTEX_BASE_URL={proxy_url} "
                "→ compress, then forward to Vertex with your GCP ADC token"
            )
        elif foundry_upstream:
            click.echo(
                f"  Foundry mode: ANTHROPIC_FOUNDRY_BASE_URL={_foundry_proxy_url(proxy_url)} → upstream {foundry_upstream}"
            )
        elif use_bedrock:
            click.echo(
                f"  Bedrock mode: ANTHROPIC_BASE_URL={proxy_url} → Bedrock "
                f"[{region or 'proxy default region'}] with your AWS credentials"
            )
            click.echo(
                f"  ({_CLAUDE_BEDROCK_ENV}={_bedrock_value} from {_bedrock_source}; "
                "set to 0 for this session so requests go through Headroom)"
            )
        elif custom_upstream:
            click.echo(f"  ANTHROPIC_BASE_URL={proxy_url} → upstream {custom_upstream}")
        else:
            click.echo(f"  ANTHROPIC_BASE_URL={proxy_url}")
            # Issue #1779: Claude Code 2.1.196+ deterministically disables
            # first-party Remote Control (/rc) behind a custom ANTHROPIC_BASE_URL.
            # Warn accurately — but only for subscription sessions that ever had
            # RC (skip API-key/cloud auth) and only when the installed version is
            # at/after the gate (or unknown). The gate is upstream; Headroom
            # cannot restore RC, so this is a launch-time notice, not a fix.
            # Detecting the version shells out to `claude --version`, so skip that
            # subprocess for auth modes we would never warn about anyway.
            _cc_version = (
                detect_claude_code_version(claude_bin)
                if remote_control_applies_to_auth(os.environ)
                else None
            )
            _rc_gated = remote_control_gate_active(proxy_url, os.environ, _cc_version)
            if _rc_gated and not verbose:
                # Issue #3426: one actionable line by default; -v restores the
                # full explanation (versions, sibling gates) below.
                click.echo("  " + remote_control_gate_short_message(version=_cc_version))
            elif _rc_gated:
                click.echo(
                    "  "
                    + remote_control_gate_message(
                        f"the wrapped Claude session's {REMOTE_CONTROL_BASE_URL_ENV}",
                        version=_cc_version,
                    )
                )
                # Session-accurate sibling co-report: reflect what THIS launch
                # actually does with #746/#1158 (never claim deferral is on for
                # a --tool-search false session, never advise --1m twice).
                click.echo(
                    "  "
                    + remote_control_sibling_gate_note(
                        tool_search_active=_tool_search_mode_is_active(
                            _resolved_tool_search_mode(tool_search)
                        ),
                        context_1m_enabled=context_1m,
                    )
                )
        if not bedrock_bypass and code_mode_requested(
            shell=os.environ,
            user_settings=_claude_settings_env(claude_user_settings_path()),
            managed_settings=_claude_managed_settings_env(_claude_managed_settings_path()),
        ):
            # Issue #4951: Claude Code does not offer Code Mode through a proxy;
            # tell the user who turned it on why this routed session lacks it.
            click.echo(
                "  " + code_mode_gate_short_message(version=detect_claude_code_version(claude_bin))
            )
        if bedrock_bypass:
            click.echo(
                f"  Warning: Claude Code is in Bedrock mode ({_CLAUDE_BEDROCK_ENV} from "
                f"{_bedrock_source}) and will call Bedrock directly, so Headroom will see "
                f"none of its traffic: {bedrock_bypass}."
            )
        if claude_args:
            click.echo(f"  Extra args: {' '.join(claude_args)}")
        _print_telemetry_notice()
        click.echo()

        env = os.environ.copy()
        env["HEADROOM_PORT"] = str(actual_port)
        if use_vertex:
            # Claude Code stays in Vertex mode (keeps CLAUDE_CODE_USE_VERTEX,
            # ANTHROPIC_VERTEX_PROJECT_ID, CLOUD_ML_REGION, ADC — all inherited);
            # we only redirect its Vertex endpoint to Headroom.
            env["ANTHROPIC_VERTEX_BASE_URL"] = proxy_url
        elif foundry_upstream:
            # ANTHROPIC_FOUNDRY_BASE_URL is the base URL the Anthropic SDK
            # appends /v1/messages to.  The real Foundry URL includes /anthropic,
            # so the proxy URL must mirror that structure.
            env["ANTHROPIC_FOUNDRY_BASE_URL"] = _foundry_proxy_url(proxy_url)
        else:
            env["ANTHROPIC_BASE_URL"] = proxy_url
        if use_bedrock:
            # Settings files outrank the shell, so the session's route goes in a
            # --settings override (only managed settings outrank it, and those
            # were checked above): every cloud mode off, base URL on the proxy.
            session_env = dict.fromkeys(_CLAUDE_CLOUD_MODE_ENVS, "0")
            session_env["ANTHROPIC_BASE_URL"] = proxy_url
            # Anthropic mode needs a credential to start; the proxy ignores it
            # and signs its Bedrock calls with the AWS credentials. The
            # placeholder goes in the override too, or a settings file that
            # cleared the credential would clear it as well; a shell key that
            # file cleared must not reach Claude Code next to it.
            if not any(key in _claude_env for key in CLAUDE_AUTH_KEYS):
                for key in CLAUDE_AUTH_KEYS:
                    env.pop(key, None)
                session_env["ANTHROPIC_AUTH_TOKEN"] = "headroom-bedrock"
            env.update(session_env)
            claude_args = (
                "--settings",
                json.dumps({"env": session_env}),
                *claude_args,
            )

        # Recover an older crashed wrap even when new project settings writes
        # are disabled. The marker records the prior value to restore; without
        # one, default wraps leave project settings untouched (#1599).
        _settings_vertex[0] = bool(use_vertex)
        _settings_foundry[0] = bool(foundry_upstream) and not _settings_vertex[0]
        _check_and_clear_stale_wrap_marker(
            _wrap_settings_path,
            key=_claude_wrap_base_url_env_key(
                foundry_mode=_settings_foundry[0], vertex_mode=_settings_vertex[0]
            ),
        )
        if use_bedrock and _claude_project_settings_enabled(project_settings):
            # Workers started outside this launch read only the settings files,
            # where Bedrock mode stays on, so a persisted base URL would do nothing.
            click.echo(
                "  Skipping project-local Claude settings in Bedrock mode; "
                "daemon-spawned workers will call Bedrock directly."
            )
        elif _claude_project_settings_enabled(project_settings):
            _commit_status: list[bool | None] = [None]
            _saved_base_url[0] = _write_claude_wrap_base_url(
                (
                    _foundry_proxy_url(proxy_url)
                    if _settings_foundry[0]
                    else env["ANTHROPIC_VERTEX_BASE_URL"]
                    if _settings_vertex[0]
                    else proxy_url
                ),
                foundry_mode=_settings_foundry[0],
                vertex_mode=_settings_vertex[0],
                settings_path=_wrap_settings_path,
                port=actual_port,
                _committed=_commit_status,
            )
            # ``None`` means a stubbed helper (tests) that did not report status;
            # preserve its historical "wrote" behavior. The real helper always
            # sets False on a skipped write and True when it committed.
            _wrote_project_settings[0] = (
                _commit_status[0] if _commit_status[0] is not None else True
            )
            if _wrote_project_settings[0]:
                # Issue #2221: pair the marker just written with a reader. wrap
                # installs no hook of its own, so a session that only ran `wrap`
                # (never `init`) had nothing to clear a dead-proxy base_url.
                # SessionStart-only; never installed for a skipped write.
                _ensure_claude_wrap_selfheal_hook(_wrap_settings_path)
        elif verbose:
            skip_reason = _claude_project_settings_skip_reason()
            click.echo(
                "  Skipping project-local Claude settings "
                f"({skip_reason}); daemon-spawned workers may not inherit Headroom."
            )
        if (
            not use_bedrock
            and _claude_project_settings_enabled(project_settings)
            and not _wrote_project_settings[0]
        ):
            # Recovery state could not be stored, so the project file stayed
            # untouched. Settings files outrank the child env; a session-scoped
            # --settings override routes Claude Code without editing the project.
            claude_args = _claude_session_route_args(
                claude_args,
                route_key=_claude_wrap_base_url_env_key(
                    foundry_mode=_settings_foundry[0], vertex_mode=_settings_vertex[0]
                ),
                route_url=(_foundry_proxy_url(proxy_url) if _settings_foundry[0] else proxy_url),
                managed_env=_claude_managed_settings_env(_claude_managed_settings_path()),
                managed_source=str(_claude_managed_settings_path()),
                temp_files=_session_settings_files,
            )

        # Per-project savings attribution: tag every request with the launch
        # directory's name via X-Headroom-Project (user override wins).
        _apply_project_header_env(env)
        # Same token written into the marker above.
        _apply_session_token_header_env(env, _session_token)

        # Issue #746: keep Claude Code's on-demand tool loading on through the
        # proxy so tool schemas are not eagerly materialized into local context.
        _tool_search_value = _configure_tool_search_env(env, tool_search)
        if _wrote_project_settings[0]:
            _resolved_tool_search_value = env.get(_TOOL_SEARCH_ENV, "")
            _saved_tool_search[0] = _write_claude_wrap_tool_search(
                _resolved_tool_search_value,
                settings_path=_wrap_settings_path,
            )
        if _tool_search_value is not None:
            # Describe what the written value actually does: --tool-search
            # false/0/no/off turns deferral OFF, and the banner must say so
            # rather than repeat "kept on" (issue #1779 accuracy rule).
            _tool_search_active = _tool_search_mode_is_active(_tool_search_value)
            if verbose:
                _tool_search_state = (
                    "on-demand tool loading kept on"
                    if _tool_search_active
                    else "on-demand tool loading DISABLED per your setting"
                )
                click.echo(
                    f"  {_TOOL_SEARCH_ENV}={_tool_search_value} ({_tool_search_state}; issue #746)"
                )
            else:
                # Issue #3426: state the outcome once; -v shows the env var and issue.
                click.echo(
                    "  On-demand tool loading: kept on (this session)"
                    if _tool_search_active
                    else "  On-demand tool loading: off (this session)"
                )
        elif verbose:
            click.echo(
                f"  {_TOOL_SEARCH_ENV}={env.get(_TOOL_SEARCH_ENV)} "
                "(using your existing environment value)"
            )

        # Issue #1158: opt-in 1M context window. Claude Code only sends the
        # context-1m beta header when the model id carries the [1m] suffix, so
        # force it via ANTHROPIC_MODEL on the launched process.
        if context_1m:
            env[_ANTHROPIC_MODEL_ENV] = _resolve_1m_model(env.get(_ANTHROPIC_MODEL_ENV))
            # An explicit pass-through --model outranks ANTHROPIC_MODEL in Claude
            # Code, so add the suffix there too or the env var is silently
            # shadowed and the window stays 200k (#2915). Report what will
            # actually take effect rather than the shadowed env value.
            claude_args, _model_flag_1m = _apply_1m_to_claude_args(claude_args)
            if _model_flag_1m is not None:
                click.echo(f"  --model {_model_flag_1m} (1M context window; issue #1158)")
            else:
                click.echo(
                    f"  {_ANTHROPIC_MODEL_ENV}={env[_ANTHROPIC_MODEL_ENV]} "
                    "(1M context window; issue #1158)"
                )

        result = subprocess.run([claude_bin, *claude_args], env=env)
        raise SystemExit(result.returncode)

    except SystemExit:
        raise
    except Exception as e:
        click.echo(f"  Error: {e}")
        raise SystemExit(1) from e
    finally:
        if _saved_tool_search[0] is not _tool_search_not_written:
            _restore_claude_wrap_tool_search(
                cast(str | None, _saved_tool_search[0]),
                settings_path=_wrap_settings_path,
            )
        if _wrote_project_settings[0]:
            _restore_claude_wrap_base_url(
                _saved_base_url[0],
                foundry_mode=_settings_foundry[0],
                vertex_mode=_settings_vertex[0],
                settings_path=_wrap_settings_path,
            )
        for _temp_settings in _session_settings_files:
            try:
                _temp_settings.unlink(missing_ok=True)
            except OSError:
                pass
        cleanup()


# ======================================================================# Claude Code (unwrap)
# ======================================================================


def _other_profile_manifest_on_port(port: int) -> bool:
    """True when a persistent manifest for a non-user profile occupies *port*."""
    from headroom.cli.init import _GLOBAL_PROFILE

    manifest = _find_persistent_manifest(port)
    if manifest is None:
        return False
    return str(getattr(manifest, "profile", "") or "") not in {_GLOBAL_PROFILE, "default"}


def _claude_user_route_points_to_port(port: int) -> bool:
    """True when user settings still hold a bare loopback route to *port*."""
    from headroom.cli.init import _claude_proxy_url

    path = claude_user_settings_path()
    payload = _read_settings_dict(path)
    if payload is None:
        return False
    env = payload.get("env")
    url = env.get("ANTHROPIC_BASE_URL") if isinstance(env, dict) else None
    return isinstance(url, str) and url == _claude_proxy_url(port)


def _warn_if_proxy_env_leaked(port: int) -> None:
    """Issue #2238: surface a proxy URL that survived unwrap in the live shell.

    ``unwrap_claude`` restores settings.local.json, but if ``ANTHROPIC_BASE_URL``
    (or the Foundry/Vertex equivalents) was exported into the current shell or a
    persistent profile, it outlives the JSON edit and Claude keeps trying to reach
    the (now unwrapped) proxy, failing with a connection error. The user previously
    had to discover ``Remove-Item Env:ANTHROPIC_BASE_URL`` by hand — emit it here.
    """
    proxy_host = f"127.0.0.1:{port}"
    leaked = []
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_FOUNDRY_BASE_URL", "ANTHROPIC_VERTEX_BASE_URL"):
        value = os.environ.get(name, "").strip()
        if proxy_host in value:
            leaked.append((name, value))
    if not leaked:
        return
    click.echo("  ⚠ Headroom's proxy URL is still exported in this shell's environment:")
    for name, value in leaked:
        click.echo(f"      {name}={value}")
    click.echo(
        "    Claude will keep routing through the (now unwrapped) proxy and fail to connect."
    )
    click.echo("    Clear it for the current shell, then restart Claude Code:")
    click.echo("      PowerShell:  Remove-Item Env:ANTHROPIC_BASE_URL")
    click.echo("      bash/zsh:    unset ANTHROPIC_BASE_URL")
    click.echo(
        "    If it reappears after restart, remove it from your shell profile "
        "(e.g. $PROFILE / ~/.bashrc / ~/.zshrc)."
    )


@unwrap.command("claude")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
@click.option("--keep-mcp", is_flag=True, help="Keep Headroom MCP registrations")
@click.option(
    "--reset-tool-search",
    is_flag=True,
    help="Also remove ENABLE_TOOL_SEARCH from user settings.json without an init ownership record",
)
@click.pass_context
def unwrap_claude(
    ctx: click.Context,
    port: int,
    no_stop_proxy: bool,
    keep_mcp: bool,
    reset_tool_search: bool,
) -> None:
    """Undo durable setup from ``headroom wrap claude``."""
    from click.core import ParameterSource

    # The explicit --port names the proxy to stop; settings cleanup always
    # derives its route from Claude's saved init URL.
    explicit_port = ctx.get_parameter_source("port") is not ParameterSource.DEFAULT
    recorded_init_port = None if explicit_port else _recorded_claude_init_port()
    if not explicit_port and recorded_init_port is not None:
        port = recorded_init_port
    deferred_port = (
        None if (explicit_port or recorded_init_port is not None) else _pending_claude_route_port()
    )
    stop_port = deferred_port or port
    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║          HEADROOM UNWRAP: CLAUDE              ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()

    if not keep_mcp:
        from headroom.mcp_registry import ClaudeRegistrar

        registrar = ClaudeRegistrar()
        if registrar.detect():
            removed_headroom = registrar.unregister_server("headroom")
            removed_code_graph = registrar.unregister_server(_CBM_MCP_SERVER_NAME)
            tokensave_status = _remove_headroom_installed_tokensave_mcp(registrar)
            serena_status = _remove_headroom_installed_serena_mcp(registrar)
            if removed_headroom:
                click.echo("  Removed Headroom MCP retrieve tool from Claude.")
            else:
                click.echo("  Headroom MCP retrieve tool was not registered in Claude.")
            if removed_code_graph:
                click.echo("  Removed legacy codebase-memory-mcp code graph server from Claude.")
            if tokensave_status == "removed":
                click.echo("  Removed Headroom-installed tokensave MCP server from Claude.")
            elif tokensave_status == "failed":
                click.echo(
                    "  tokensave MCP server matched Headroom ledger but could not be removed."
                )
            if serena_status == "removed":
                click.echo("  Removed Headroom-installed Serena MCP server from Claude.")
            elif serena_status == "failed":
                click.echo("  Serena MCP server matched Headroom ledger but could not be removed.")
        else:
            click.echo("  Claude Code not detected; skipped MCP cleanup.")
    else:
        click.echo("  Kept Claude MCP registrations (--keep-mcp).")

    if _remove_claude_managed_hooks(port=port, allow_port_fallback=explicit_port):
        click.echo("  Removed Headroom-managed hooks and proxy env from settings.json.")
    else:
        click.echo("  No Headroom-managed hooks found in settings.json.")

    _unwrap_settings_path = Path.cwd() / ".claude" / "settings.local.json"
    _managed_local_route = _claude_project_managed_route(_unwrap_settings_path, port)
    for _foundry, _vertex in ((False, False), (True, False), (False, True)):
        _key = _claude_wrap_base_url_env_key(foundry_mode=_foundry, vertex_mode=_vertex)
        _marker = _read_wrap_marker(_unwrap_settings_path)
        _trusted = (
            _marker is not None
            and _marker.get("key") == _key
            and _wrap_marker_is_trusted(_unwrap_settings_path, _marker)
        )
        raw_prior = _marker.get("previous") if _marker is not None and _trusted else None
        _prior = raw_prior if isinstance(raw_prior, str) else None
        _restore_kwargs: dict[str, Any] = {
            "foundry_mode": _foundry,
            "vertex_mode": _vertex,
            "settings_path": _unwrap_settings_path,
            # unwrap is the user asking for their settings back, so it drops
            # every wrap session's claim rather than deferring to a live
            # sibling and silently doing nothing (#3205).
            "force": True,
        }
        if _trusted and _marker is not None:
            _restore_kwargs["_expected_marker"] = _marker
        if _managed_local_route is not None and _key == "ANTHROPIC_BASE_URL":
            _restore_kwargs["_allowed_route_url"] = _managed_local_route
        _restore_claude_wrap_base_url(_prior, **_restore_kwargs)
        if _marker is not None and _marker.get("key") == _key and not _trusted:
            with _wrap_settings_lock(_unwrap_settings_path):
                if _read_wrap_marker(_unwrap_settings_path) == _marker:
                    _retire_untrusted_wrap_marker_locked(
                        _unwrap_settings_path, key=_key, marker=_marker
                    )
    # Restore transient wrap state before stripping local init config, so the
    # owners record's original init URL is removed instead of left behind.
    _recover_claude_wrap_tool_search(_unwrap_settings_path)
    if _remove_claude_wrap_selfheal_hook(_unwrap_settings_path):
        click.echo("  Removed Headroom wrap self-heal SessionStart hook (issue #2221).")
    if _managed_local_route is None:
        # A wrap on another port hid init's route until the restore above.
        _managed_local_route = _claude_project_managed_route(_unwrap_settings_path, port)
    if _remove_claude_project_init_config(_unwrap_settings_path, _managed_local_route):
        click.echo("  Removed Headroom init configuration from project settings.local.json.")

    # Issue #2238: unwrap restores settings.local.json, but a proxy URL that was
    # exported into the live shell (or a persistent profile) survives unwrap and
    # leaves Claude unable to reach the real API ("connection error" until the
    # user manually runs `Remove-Item Env:ANTHROPIC_BASE_URL`). Warn loudly and
    # give the exact per-shell fix instead of leaving the user to discover it.
    _warn_if_proxy_env_leaked(port)

    click.echo()
    clean_unwrap = True
    if no_stop_proxy:
        click.echo("  Kept proxy stop disabled (--no-stop-proxy).")
        clean_unwrap = False
    elif _claude_user_route_points_to_port(stop_port):
        click.echo(
            f"  Kept local proxy on port {stop_port} running: user settings still route to "
            "it (pending route confirmation)."
        )
        clean_unwrap = False
    elif (
        deferred_port is not None or recorded_init_port is not None
    ) and _other_profile_manifest_on_port(stop_port):
        click.echo(
            f"  Kept local proxy on port {stop_port} running: a deployment for another "
            "profile is listening on it."
        )
        clean_unwrap = False
    else:
        clean_unwrap = _echo_claude_unwrap_route_cleanup(
            _unwrap_claude_route_cleanup(stop_port), stop_port
        )
    if reset_tool_search:
        _reset_unrecorded_claude_tool_search()
    if clean_unwrap:
        click.echo("✓ Claude is no longer durably wrapped by Headroom.")
    else:
        click.echo(
            "  Claude local wrap settings were removed, but effective routing residue remains."
        )
    click.echo()


# ======================================================================# GitHub Copilot CLI
# ======================================================================


def _require_copilot_subscription_resolution() -> CopilotSubscriptionTokenResolution:
    resolution = resolve_subscription_bearer_token_details()
    if resolution is None:
        raise click.ClickException(
            "GitHub Copilot subscription mode requires a reusable GitHub/Copilot bearer "
            "token, but none could be resolved. Run `headroom copilot-auth login` first, or set "
            "GITHUB_COPILOT_TOKEN / GITHUB_COPILOT_GITHUB_TOKEN."
        )
    return resolution


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option(
    "--backend",
    default=None,
    help="API backend for the proxy: 'anthropic', 'anyllm', 'litellm-vertex', etc. (env: HEADROOM_BACKEND)",
)
@click.option(
    "--anyllm-provider",
    default=None,
    help="Provider for any-llm backend: openai, mistral, groq, etc. (env: HEADROOM_ANYLLM_PROVIDER)",
)
@click.option(
    "--region", default=None, help="Cloud region for Bedrock/Vertex (env: HEADROOM_REGION)"
)
@click.option(
    "--provider-type",
    type=click.Choice(["auto", "anthropic", "openai"]),
    default="auto",
    show_default=True,
    help="Copilot BYOK provider mode. 'auto' uses anthropic for the default proxy backend and openai for translated backends.",
)
@click.option(
    "--wire-api",
    type=click.Choice(["completions", "responses"]),
    default=None,
    help="OpenAI-compatible Copilot wire API. Defaults to 'completions' when provider-type resolves to openai.",
)
@click.option(
    "--subscription",
    is_flag=True,
    help=(
        "Experimental: route GitHub-authenticated Copilot CLI traffic through Headroom "
        "without requiring a provider API key."
    ),
)
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--native",
    is_flag=True,
    help=(
        "Route Copilot's own GitHub-authenticated API through Headroom instead of "
        "the single-model BYOK override. Keeps native model aliases and /model switching."
    ),
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.argument("copilot_args", nargs=-1, type=click.UNPROCESSED)
def copilot(
    port: int,
    no_proxy: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    provider_type: str,
    wire_api: str | None,
    subscription: bool,
    memory: bool,
    native: bool,
    verbose: bool,
    copilot_args: tuple[str, ...],
) -> None:
    """Launch GitHub Copilot CLI through Headroom proxy.

    \b
    Configures Copilot CLI BYOK provider variables so Copilot routes through
    the local Headroom proxy. In auto mode, the wrapper uses Anthropic-style
    routing for the stock proxy backend and OpenAI-compatible routing for
    translated backends such as any-llm and LiteLLM.

    \b
    Examples:
        headroom wrap copilot -- --model claude-sonnet-4-20250514
        headroom wrap copilot --backend anyllm --anyllm-provider groq -- --model gpt-4o
        headroom wrap copilot --provider-type openai --wire-api responses -- --model gpt-5.4
        headroom wrap copilot --subscription -- --model gpt-4.1

    \b
    Copilot hosted API: --subscription routes Business / Enterprise seats to
    the plan host GitHub advertises (GITHUB_COPILOT_USE_ADVERTISED_HOST=0 folds
    them back to the generic host) and individual seats to the generic host
    https://api.githubcopilot.com; the implicit OAuth path always uses the
    generic host. Data-residency accounts provisioned on a dedicated host pin
    it explicitly with GITHUB_COPILOT_API_URL (the override flows through to
    upstream). See TESTING-copilot-subscription.md for details.
    """
    copilot_bin = _require_binary(
        "copilot",
        install_hint=(
            "Install GitHub Copilot CLI: "
            "https://docs.github.com/en/copilot/how-tos/copilot-cli/set-up-copilot-cli/install-copilot-cli"
        ),
    )

    explicit_subscription = subscription
    effective_backend = backend or os.environ.get("HEADROOM_BACKEND")
    if _check_proxy(port):
        running_backend = _detect_running_proxy_backend(port)
        if effective_backend and running_backend and effective_backend != running_backend:
            raise click.ClickException(
                f"Proxy already running on port {port} with backend '{running_backend}'. "
                f"Stop it or rerun with --backend {running_backend}."
            )
        effective_backend = running_backend or effective_backend

    if native:
        subscription = True
        if provider_type == "anthropic":
            raise click.ClickException(
                "--native does not use the BYOK provider override; drop --provider-type anthropic."
            )
        if wire_api is not None:
            raise click.ClickException(
                "--native selects the wire per request; drop the BYOK-only --wire-api option."
            )

    effective_provider_type = _resolve_copilot_provider_type(effective_backend, provider_type)
    if subscription:
        if effective_backend not in (None, "", "anthropic"):
            raise click.ClickException(
                "--subscription routes to GitHub Copilot's hosted API and cannot be combined "
                "with translated backends such as anyllm or litellm-*."
            )
        if provider_type == "anthropic":
            raise click.ClickException(
                "--subscription uses Copilot's OpenAI-compatible hosted API path; "
                "do not combine it with --provider-type anthropic."
            )
        effective_provider_type = "openai"
    _validate_copilot_configuration(
        provider_type=effective_provider_type,
        wire_api=wire_api,
        backend=effective_backend,
    )

    env = os.environ.copy()
    _scrub_copilot_proxy_seed_env(env)
    openai_api_url: str | None = None
    copilot_proxy_token: str | None = None
    copilot_refresh_oauth_token: str | None = None
    copilot_api_token_expires_at: float | None = None
    client_bearer: str | None = None
    subscription_resolution: CopilotSubscriptionTokenResolution | None = None
    anthropic_api_url: str | None = None
    use_copilot_oauth = _should_use_copilot_oauth(
        backend=effective_backend,
        provider_type=provider_type,
        env=env,
        force_subscription=subscription,
    )
    # Without a provider key, the old implicit OAuth lane still configured
    # Copilot as a one-model BYOK client. Native aliases (and runtime /model
    # switches) were then forwarded literally and rejected by GitHub (#1910).
    # Explicit --subscription remains on its existing fixed-wire behavior;
    # implicit GitHub OAuth uses Copilot's own routing automatically.
    if use_copilot_oauth and not explicit_subscription:
        native = True

    if use_copilot_oauth:
        if subscription:
            subscription_resolution = _require_copilot_subscription_resolution()
            client_bearer = subscription_resolution.token
        else:
            client_bearer = resolve_client_bearer_token()
        if not client_bearer:
            raise click.ClickException(
                "GitHub Copilot subscription mode requires a reusable GitHub/Copilot bearer "
                "token, but none could be resolved. Run `headroom copilot-auth login` first, or set "
                "GITHUB_COPILOT_TOKEN / GITHUB_COPILOT_GITHUB_TOKEN."
            )

        if native:
            openai_api_url = (
                subscription_resolution.api_url
                if subscription_resolution is not None
                else resolve_copilot_api_url(client_bearer)
            )
            env, env_vars_display = _build_copilot_native_launch_env(
                port=port,
                environ=env,
                project=_project_name_from_cwd(),
            )
            env["GITHUB_COPILOT_API_URL"] = openai_api_url
            env["OPENAI_TARGET_API_URL"] = openai_api_url
            env["ANTHROPIC_TARGET_API_URL"] = openai_api_url
            anthropic_api_url = openai_api_url
            copilot_proxy_token = client_bearer
            if subscription_resolution is not None:
                copilot_refresh_oauth_token = subscription_resolution.refresh_oauth_token
                copilot_api_token_expires_at = subscription_resolution.api_token_expires_at
            support = _native_api_url_supported(environ=os.environ)
            if support is False:
                raise click.ClickException(
                    "This Copilot CLI build does not reference COPILOT_API_URL; refusing "
                    "a native launch that could silently bypass Headroom."
                )
            if support is None and verbose:
                click.echo("  Note: could not verify this Copilot CLI's COPILOT_API_URL support.")
        else:
            selected_model = _copilot_model_from_args(copilot_args, env)

        # ``--model auto`` is a Copilot-internal routing token that the BYOK
        # API rejects with ``400 The requested model is not supported``.  In
        # subscription/OAuth mode we route to the real Copilot hosted API, so
        # Copilot's own native auto-selection works fine — we just need to
        # strip the ``--model auto`` flag before launch so Copilot doesn't
        # forward it to the provider endpoint.
        if not native and _is_auto_model(selected_model):
            copilot_args = _strip_auto_model_args(copilot_args)
            selected_model = None
            click.echo(
                "  Note: '--model auto' is not forwarded to the Copilot API "
                "(it would cause a 400). Removed it; Copilot will use its own "
                "automatic model selection."
            )

        if not native:
            effective_wire_api = wire_api or env.get("COPILOT_PROVIDER_WIRE_API") or ""
            if effective_wire_api not in {"completions", "responses"}:
                # Copilot's /models names the endpoints each model is served on
                # (GPT-5+ only on /responses); an explicit wire still wins.
                models = (
                    fetch_copilot_models(subscription_resolution.api_url, client_bearer)
                    if subscription_resolution is not None and selected_model
                    else None
                )
                effective_wire_api = _copilot_default_wire_api_for_model(selected_model, models)
            env["COPILOT_PROVIDER_TYPE"] = "openai"
            # Per-project savings: the Copilot CLI cannot send custom headers, so
            # the project rides as a /p/<name> base-URL prefix the proxy strips.
            env["COPILOT_PROVIDER_BASE_URL"] = _with_project_prefix(
                f"http://127.0.0.1:{port}/v1", _project_name_from_cwd()
            )
            env["COPILOT_PROVIDER_WIRE_API"] = effective_wire_api
            env["COPILOT_PROVIDER_BEARER_TOKEN"] = client_bearer
            env["GITHUB_COPILOT_USE_TOKEN_EXCHANGE"] = "false"
            env.pop("COPILOT_PROVIDER_API_KEY", None)
            # Hand the exact token we resolved (and, for --subscription, validated
            # against GitHub) to the proxy explicitly via copilot_proxy_token below.
            # The proxy pins it as GITHUB_COPILOT_API_TOKEN, so upstream auth is
            # deterministic instead of the proxy re-running unvalidated discovery
            # (read_cached_oauth_token returns the *first* candidate, which may not
            # be the one the wrapper approved → environment-dependent 401s). Passing
            # it as a launch argument — rather than mutating this process's global
            # os.environ — keeps the token off shared state and out of unrelated
            # code paths.
            copilot_proxy_token = client_bearer
            if subscription_resolution is not None:
                copilot_refresh_oauth_token = subscription_resolution.refresh_oauth_token
                copilot_api_token_expires_at = subscription_resolution.api_token_expires_at
            env_vars_display = [
                "COPILOT_PROVIDER_TYPE=openai",
                f"COPILOT_PROVIDER_BASE_URL={env['COPILOT_PROVIDER_BASE_URL']}",
                f"COPILOT_PROVIDER_WIRE_API={effective_wire_api}",
                (
                    "COPILOT_AUTH_MODE=github-subscription-experimental"
                    if subscription
                    else "COPILOT_AUTH_MODE=github-oauth"
                ),
            ]
            # Non-subscription OAuth keeps upstream's generic-host policy from
            # #610. Subscription mode can use the endpoint returned by the Copilot
            # token exchange, which is how Business accounts advertise their API
            # host without requiring users to configure it manually.
            openai_api_url = (
                subscription_resolution.api_url
                if subscription_resolution is not None
                else resolve_copilot_api_url(client_bearer)
            )
            env["GITHUB_COPILOT_API_URL"] = openai_api_url
            env["OPENAI_TARGET_API_URL"] = openai_api_url
            env_vars_display.append(f"COPILOT_PROVIDER_API_URL={openai_api_url}")
    else:
        env, env_vars_display = _build_copilot_launch_env(
            port=port,
            provider_type=effective_provider_type,
            wire_api=wire_api,
            environ=env,
            project=_project_name_from_cwd(),
        )

        if not env.get("COPILOT_PROVIDER_API_KEY"):
            src = _copilot_provider_key_source(effective_provider_type)
            click.echo(
                f"\n  Error: Copilot BYOK mode requires a provider API key.\n"
                f"  `headroom wrap copilot` uses Copilot's BYOK mode, which bypasses GitHub's\n"
                f"  Copilot API and routes requests directly to the model provider through the\n"
                f"  Headroom proxy. A GitHub Copilot subscription alone is not sufficient.\n\n"
                f"  Set one of:\n"
                f"    export {src}=sk-...          # recommended\n"
                f"    export COPILOT_PROVIDER_API_KEY=sk-...  # also works\n"
            )
            raise SystemExit(1)

    if not subscription and not native and not _copilot_model_configured(copilot_args, env):
        # Distinguish between "--model auto" (wrong model for BYOK) and
        # genuinely missing model (no --model flag at all).
        raw_model = _copilot_model_from_args(copilot_args, env)
        if _is_auto_model(raw_model):
            click.echo(
                "  Error: '--model auto' is not supported in Copilot BYOK mode.\n"
                "  BYOK routes to an external provider (Anthropic/OpenAI) which\n"
                "  does not recognise 'auto' as a model name — the request will\n"
                "  fail with a 400 error.\n"
                "  Options:\n"
                "    • Use a concrete model: --model gpt-4o\n"
                "    • Use subscription mode for native auto-routing:\n"
                "      headroom wrap copilot --subscription -- --model auto"
            )
            raise SystemExit(1)
        else:
            click.echo(
                "  Note: Copilot BYOK requires a model. Pass `--model <name>` "
                "or set `COPILOT_MODEL` / `COPILOT_PROVIDER_MODEL_ID`."
            )

    _launch_tool(
        binary=copilot_bin,
        args=copilot_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="COPILOT",
        env_vars_display=env_vars_display,
        learn=False,
        memory=memory,
        agent_type="copilot",
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        openai_api_url=openai_api_url,
        anthropic_api_url=anthropic_api_url,
        copilot_api_token=copilot_proxy_token,
        copilot_refresh_oauth_token=copilot_refresh_oauth_token,
        copilot_api_token_expires_at=copilot_api_token_expires_at,
    )


# ======================================================================# GitHub Copilot CLI (unwrap)
# ======================================================================


@wrap.command("vscode")
@proxy_port_option()
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--settings-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Override settings.json path (Insiders, VSCodium, portable profiles)",
)
@click.option(
    "--configure/--no-configure",
    default=True,
    help="Safely add/update Headroom's transparent Copilot proxy settings",
)
def vscode_copilot(
    port: int,
    memory: bool,
    settings_file: Path | None,
    configure: bool,
) -> None:
    """Run Headroom for GitHub Copilot inside Visual Studio Code.

    Transparently overrides Copilot's proxy and CAPI endpoints, preserving the
    model selected in VS Code. It does not edit Codex settings.
    """
    resolution = _require_copilot_subscription_resolution()
    target_settings = settings_file or vscode_settings_path()

    def _print_setup(actual_port: int) -> None:
        if configure:
            action = configure_vscode_proxy_settings(
                target_settings,
                vscode_proxy_url(actual_port, _project_name_from_cwd()),
            )
            click.echo(f"  VS Code Copilot proxy settings {action}: {target_settings}")
            for name, profile_settings in unrouted_vscode_profiles(target_settings.parent):
                click.echo(
                    f"  Warning: VS Code profile '{name}' keeps its own settings, so Copilot "
                    "there still bypasses Headroom. Route it with: headroom wrap vscode "
                    f'--settings-file "{profile_settings}"'
                )
            click.echo(
                "  Keep using Copilot's normal model picker; the selected model is preserved."
            )
            bypassing = copilot_harness_settings_enabled(target_settings)
            for key in bypassing:
                local = LOCAL_HARNESS_SETTINGS[key]
                click.echo(
                    f'  Warning: {target_settings} sets "{key}": {json.dumps(not local)}, so '
                    "chats on the Copilot harness bypass Headroom. Set it to "
                    f"{json.dumps(local)} to route them."
                )
            if not bypassing:
                click.echo(
                    "  New chats stay on VS Code's Local harness; a chat keeps the engine it "
                    "started with, so start a new chat."
                )
            return
        click.echo("  Add these user settings to VS Code:")
        click.echo(
            f'  "github.copilot.advanced.debug.overrideProxyUrl": "{vscode_proxy_url(actual_port, _project_name_from_cwd())}",'
        )
        click.echo(
            f'  "github.copilot.advanced.debug.overrideCapiUrl": "{vscode_proxy_url(actual_port, _project_name_from_cwd())}",'
        )
        harness = list(LOCAL_HARNESS_SETTINGS.items())
        for index, (key, value) in enumerate(harness):
            comma = "," if index < len(harness) - 1 else ""
            click.echo(f"  {json.dumps(key)}: {json.dumps(value)}{comma}")

    _run_proxy_only_watcher(
        agent_label="VS CODE COPILOT",
        port=port,
        no_proxy=False,
        learn=False,
        memory=memory,
        agent_type="copilot",
        print_setup_lines=_print_setup,
        openai_api_url=resolution.api_url,
        copilot_api_token=resolution.token,
        copilot_refresh_oauth_token=resolution.refresh_oauth_token,
        copilot_api_token_expires_at=resolution.api_token_expires_at,
    )


@unwrap.command("vscode")
@click.option(
    "--settings-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Override settings.json path",
)
def unwrap_vscode_copilot(settings_file: Path | None) -> None:
    """Remove only Headroom's transparent VS Code Copilot proxy settings."""
    target_settings = settings_file or vscode_settings_path()
    if remove_vscode_proxy_settings(target_settings):
        click.echo(f"Removed Headroom Copilot proxy settings from {target_settings}")
    else:
        click.echo(f"No Headroom Copilot proxy settings found in {target_settings}")


# ======================================================================# Claude Code for VS Code
# ======================================================================


@wrap.command("vscode-claude")
@proxy_port_option()
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--settings-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Override Claude Code user settings.json path",
)
@click.option(
    "--configure/--no-configure",
    default=True,
    help="Safely add/update Claude Code's proxy environment settings",
)
@click.option(
    "--1m",
    "context_1m",
    is_flag=True,
    help=(
        "Persist Claude Code's [1m] model selector in settings for the 1M "
        "context window (issue #3360)."
    ),
)
def vscode_claude(
    port: int,
    memory: bool,
    settings_file: Path | None,
    configure: bool,
    context_1m: bool,
) -> None:
    """Route VS Code's official Claude Code extension through Headroom.

    Run this from your project, reload VS Code after first setup, and keep this
    command running while using Claude Code. Authentication and model selection
    remain unchanged. Use --1m to opt into Claude Code's client-owned 1M model
    selector. Run `headroom unwrap vscode-claude` to restore settings.
    """
    target_settings = settings_file or claude_user_settings_path()

    def _print_setup(actual_port: int) -> None:
        proxy_url = vscode_claude_proxy_url(actual_port, _project_name_from_cwd())
        if configure:
            action = configure_vscode_claude_settings(
                target_settings, proxy_url, context_1m=context_1m
            )
            click.echo(f"  VS Code Claude Code proxy settings {action}: {target_settings}")
            if context_1m:
                click.echo(
                    f"  1M context model persisted: {resolve_vscode_claude_model(target_settings)}"
                )
            click.echo("  Next: Reload VS Code, then use the Claude Code panel.")
            click.echo("  Keep this command running. Press Ctrl+C to stop the proxy.")
            if context_1m:
                click.echo("  Authentication is preserved; the 1M model selector is enabled.")
            else:
                click.echo("  Authentication and the selected Claude model are preserved.")
            click.echo("  Undo later with: headroom unwrap vscode-claude")
            click.echo("  Guide: https://docs.headroomlabs.ai/docs/vscode-claude-code")
            return
        click.echo(f"  Add these values under 'env' in {target_settings}:")
        click.echo(f'  "ANTHROPIC_BASE_URL": "{proxy_url}",')
        click.echo(f'  "{_TOOL_SEARCH_ENV}": "{VSCODE_CLAUDE_TOOL_SEARCH}"')
        if context_1m:
            click.echo(f"  Add this top-level setting to {target_settings}:")
            click.echo(
                f'  "model": "{resolve_vscode_claude_model_for_instructions(target_settings)}"'
            )

    _run_proxy_only_watcher(
        agent_label="VS CODE CLAUDE",
        port=port,
        no_proxy=False,
        learn=False,
        memory=memory,
        agent_type="claude",
        print_setup_lines=_print_setup,
    )


@unwrap.command("vscode-claude")
@click.option(
    "--settings-file",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help="Override Claude Code user settings.json path",
)
def unwrap_vscode_claude(settings_file: Path | None) -> None:
    """Restore settings saved by `headroom wrap vscode-claude`.

    Reload the VS Code window afterward. If setup used --settings-file, pass the
    same path here.
    """
    target_settings = settings_file or claude_user_settings_path()
    if remove_vscode_claude_settings(target_settings):
        click.echo(f"Restored Claude Code settings in {target_settings}")
        click.echo("Reload the VS Code window to apply the restored settings.")
    else:
        click.echo(f"No Headroom VS Code Claude settings found for {target_settings}")


# ======================================================================# GitHub Copilot CLI (unwrap)
# ======================================================================


@unwrap.command("copilot")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_copilot(port: int, no_stop_proxy: bool) -> None:
    """Undo durable setup from ``headroom wrap copilot``."""
    if not no_stop_proxy:
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)


# ======================================================================# OpenAI Codex CLI
# ======================================================================


def _prepare_codex_wrap_state(
    *,
    port: int,
    no_mcp: bool,
    no_tokensave: bool,
    serena: bool,
    no_serena: bool,
    memory: bool,
    verbose: bool,
    persistent_routing: bool = True,
) -> None:
    """Prepare the active Codex home for a wrap or prepare-only invocation."""
    # Ensure the Codex home exists before anything tries to detect or write it.
    # ``CodexRegistrar.detect()`` is just ``self._config_dir.is_dir()``, and until
    # now the directory was created as a *side effect* of injecting the rtk
    # guidance into ``$CODEX_HOME/AGENTS.md``. With the CLI context tools removed
    # nothing creates it, so on a machine where Codex is installed but has never
    # been launched, detect() returned False and Headroom silently skipped the
    # MCP registration — no ``headroom_retrieve``, so every compression marker
    # the proxy emits would be unresolvable. (Latent since #2344 made rtk
    # opt-in; the wrap e2e only masked it by exporting HEADROOM_RTK=1.)
    _codex_home_dir().mkdir(parents=True, exist_ok=True)

    # Snapshot Codex config.toml BEFORE any wrap-time mutation so
    # `headroom unwrap codex` can restore the user's pre-wrap state
    # byte-for-byte. The snapshot is a no-op if the backup already exists
    # or if the file already has Headroom markers, so this is safe to
    # call repeatedly. Crucially this must run before MCP install, which
    # writes its marker block to the same file.
    if persistent_routing:
        _codex_config_file, _codex_backup_file = _codex_config_paths()
        _snapshot_codex_config_if_unwrapped(_codex_config_file, _codex_backup_file)

    # Register headroom MCP server in Codex config.toml so Codex can
    # call headroom_retrieve on compression markers from the proxy.
    if not no_mcp and not file_retrieval_requested():
        from headroom.mcp_registry import CodexRegistrar

        # Codex starts a long-lived local MCP subprocess from config.toml.
        # If a previous wrap used another port, retrieval can silently point
        # at the wrong proxy while model traffic uses the right one.
        _setup_headroom_mcp(CodexRegistrar(), port, verbose=verbose, force=True)
    elif verbose:
        click.echo("  Skipping MCP retrieve tool (--no-mcp or file retrieval)")

    # Coding-task compressor: Serena (retires any legacy tokensave entry). Codex
    # starts long-lived MCP subprocesses from config.toml, so force re-registration.
    from headroom.mcp_registry import CodexRegistrar

    _setup_coding_compressor(
        CodexRegistrar(),
        serena_context="codex",
        serena=serena,
        no_serena=no_serena,
        no_tokensave=no_tokensave,
        verbose=verbose,
        force=True,
    )

    # Setup memory MCP server for Codex (native tool integration)
    memory_storage_ready = False
    if memory:
        click.echo("  Setting up memory for Codex...")
        try:
            db_path = str(_prepare_project_memory_db())
        except OSError as exc:
            click.echo(f"  Warning: refusing project memory store: {exc}")
        else:
            memory_storage_ready = True
            mem_user = os.environ.get("USER", os.environ.get("USERNAME", "default"))

            # Register MCP server in Codex config
            _inject_memory_mcp_config(mem_user)

            # Inject memory guidance into project AGENTS.md
            agents_md = Path.cwd() / "AGENTS.md"
            _inject_memory_agents_md(agents_md)

            # Sync Claude's memories → DB so MCP search finds them
            try:
                import asyncio

                from headroom.memory.sync import _build_sync_backend, sync_import
                from headroom.memory.sync_adapters.claude_code import (
                    ClaudeCodeAdapter,
                    get_claude_memory_dir,
                )

                claude_memory_dir = get_claude_memory_dir()

                async def _import_claude_memories() -> int:
                    backend = _build_sync_backend(db_path)
                    await backend._ensure_initialized()
                    adapter = ClaudeCodeAdapter(claude_memory_dir)
                    count = await sync_import(backend, adapter, mem_user)
                    await backend.close()
                    return count

                imported = asyncio.run(_import_claude_memories())
                if imported:
                    click.echo(f"  Memory: imported {imported} memories from Claude")
            except Exception as e:
                click.echo(f"  Warning: Claude memory import failed: {e}")

    # Inject Headroom provider into Codex config so WebSocket traffic also
    # routes through the proxy.  Codex ignores OPENAI_BASE_URL for its WS
    # transport unless a custom provider declares supports_websockets = true
    # (false in stateless mode: see codex_supports_websockets).
    # NOTE: this must run BEFORE _inject_memory_mcp_config because it rewrites
    # the config file.  Re-inject MCP config after if memory is enabled.
    if persistent_routing:
        _inject_codex_provider_config(port)
        if memory and memory_storage_ready:
            _inject_memory_mcp_config(os.environ.get("USER", os.environ.get("USERNAME", "default")))


def _run_codex_wrap(
    *,
    port: int,
    no_mcp: bool,
    no_tokensave: bool,
    serena: bool,
    no_serena: bool,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    verbose: bool,
    prepare_only: bool,
    codex_args: tuple,
) -> None:
    """Execute the Codex wrap flow against the durable Codex home."""
    if not no_proxy:
        ensure_proxy_dependencies()

    if prepare_only:
        _prepare_codex_wrap_state(
            port=port,
            no_mcp=no_mcp,
            no_tokensave=no_tokensave,
            serena=serena,
            no_serena=no_serena,
            memory=memory,
            verbose=verbose,
        )
        return

    codex_bin = _require_binary(
        "codex", install_hint="Install Codex CLI: npm install -g @openai/codex"
    )

    active_codex_home = _codex_home_dir()
    _offer_dangling_codex_recovery(active_codex_home)
    _prepare_codex_wrap_state(
        port=port,
        no_mcp=no_mcp,
        no_tokensave=no_tokensave,
        serena=serena,
        no_serena=no_serena,
        memory=memory,
        verbose=verbose,
        persistent_routing=False,
    )

    env, env_vars_display = _build_codex_launch_env(port, os.environ)
    env["CODEX_HOME"] = str(active_codex_home)

    def configure_codex_launch(
        actual_port: int,
        current_args: tuple,
        current_env: dict[str, str],
        current_display: list[str],
    ) -> tuple[tuple, dict[str, str], list[str]]:
        del current_display
        return _codex_session_launch_settings(
            port=actual_port,
            codex_args=current_args,
            environ=current_env,
        )

    _launch_tool(
        binary=codex_bin,
        args=codex_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="CODEX",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="codex",
        code_graph=code_graph,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        configure_launch=configure_codex_launch,
    )


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@_serena_instructions_option
@proxy_port_option()
@click.option(
    "--no-mcp",
    is_flag=True,
    help="Skip headroom MCP server registration (compression markers will be unactionable)",
)
@_code_memory_option
@_legacy_code_memory_options
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable the proxy's live code-graph file watcher for the current project.",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option(
    "--learn", is_flag=True, help="Enable live traffic learning (patterns saved to AGENTS.md)"
)
@click.option(
    "--backend",
    default=None,
    help="API backend for the proxy: 'anthropic', 'anyllm', 'litellm-vertex', etc. (env: HEADROOM_BACKEND)",
)
@click.option(
    "--anyllm-provider",
    default=None,
    help="Provider for any-llm backend: openai, mistral, groq, etc. (env: HEADROOM_ANYLLM_PROVIDER)",
)
@click.option(
    "--region", default=None, help="Cloud region for Bedrock/Vertex (env: HEADROOM_REGION)"
)
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("codex_args", nargs=-1, type=click.UNPROCESSED)
def codex(
    port: int,
    no_mcp: bool,
    no_tokensave: bool,
    serena: bool,
    no_serena: bool,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    verbose: bool,
    prepare_only: bool,
    codex_args: tuple,
) -> None:
    """Launch OpenAI Codex CLI through Headroom proxy.

    \b
    Sets OPENAI_BASE_URL to route all OpenAI API calls through Headroom.
    Also registers the headroom MCP server in the active Codex config file
    so Codex can call ``headroom_retrieve`` on compression markers.

    \b
    Examples:
        headroom wrap codex                         # Start proxy + mcp + codex
        headroom wrap codex -- "fix the bug"        # Pass prompt to codex
        headroom wrap codex --no-mcp                # Skip MCP retrieve tool registration
        headroom wrap codex --code-memory serena    # Also register the Serena code-memory MCP
        headroom wrap codex --port 9999             # Custom proxy port
        headroom wrap codex --backend anyllm --anyllm-provider groq
    """
    return _run_codex_wrap(
        port=port,
        no_mcp=no_mcp,
        no_tokensave=no_tokensave,
        serena=serena,
        no_serena=no_serena,
        code_graph=code_graph,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        verbose=verbose,
        prepare_only=prepare_only,
        codex_args=codex_args,
    )


# ======================================================================# Aider
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable code graph indexing via codebase-memory-mcp (optional)",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--backend", default=None, help="API backend: 'anthropic', 'anyllm', 'litellm-vertex', etc."
)
@click.option("--anyllm-provider", default=None, help="Provider for any-llm backend")
@click.option("--region", default=None, help="Cloud region for Bedrock/Vertex")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("aider_args", nargs=-1, type=click.UNPROCESSED)
def aider(
    port: int,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    verbose: bool,
    prepare_only: bool,
    aider_args: tuple,
) -> None:
    """Launch aider through Headroom proxy.

    \b
    Sets OPENAI_API_BASE to route all API calls through Headroom.

    \b
    Examples:
        headroom wrap aider                              # Start proxy + aider
        headroom wrap aider -- --model gpt-4o            # Use GPT-4o
        headroom wrap aider -- --model claude-sonnet-4   # Use Claude
        headroom wrap aider --backend litellm-vertex --region us-central1
    """
    if prepare_only:
        return

    aider_bin = _require_binary("aider", install_hint="Install aider: pip install aider-chat")

    env, env_vars_display = _build_aider_launch_env(
        port, os.environ, project=_project_name_from_cwd()
    )

    _launch_tool(
        binary=aider_bin,
        args=aider_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="AIDER",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="aider",
        code_graph=code_graph,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
    )


# ======================================================================# Mistral Vibe
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable code graph indexing via codebase-memory-mcp (optional)",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("vibe_args", nargs=-1, type=click.UNPROCESSED)
def vibe(
    port: int,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
    vibe_args: tuple,
) -> None:
    """Launch Mistral Vibe through Headroom proxy.

    \b
    Sets VIBE_PROVIDERS to route all Mistral API calls through Headroom.
    Requires a Mistral API key: Vibe's OIDC sign-in only sends its credential
    to Mistral origins, not to the local proxy.

    \b
    Examples:
        headroom wrap vibe                         # Start proxy + vibe
        headroom wrap vibe -- "fix the bug"        # Pass prompt to vibe
        headroom wrap vibe --port 9999             # Custom proxy port
    """
    if prepare_only:
        return

    vibe_bin = _require_binary(
        "vibe", install_hint="Install Mistral Vibe: https://github.com/mistralai/mistral-vibe"
    )

    if _vibe_args_request_help_or_version(vibe_args):
        # Help/version exit during Vibe's argument parsing without needing an
        # upstream, so run the binary directly instead of starting the proxy.
        result = subprocess.run([vibe_bin, *vibe_args], env=dict(os.environ))
        raise SystemExit(result.returncode)

    if _vibe_uses_oidc_auth(
        os.environ,
        programmatic=_vibe_args_are_programmatic(vibe_args),
    ):
        raise click.ClickException(
            "Mistral Vibe is configured for OIDC sign-in, which cannot be used "
            "through the local Headroom proxy: Vibe only sends its OIDC "
            "credential to Mistral origins, so it rejects the loopback proxy URL, "
            "leaves the model catalog empty, and falls back to the built-in "
            "Mistral Large 4 only. Use a Mistral API key instead (run "
            "`vibe --setup` and choose API-key sign-in, or set MISTRAL_API_KEY "
            "and run with VIBE_AUTH_MECHANISM=api_key), or run `vibe` without "
            "Headroom."
        )

    env, env_vars_display = _build_mistral_vibe_launch_env(
        port, os.environ, project=_project_name_from_cwd()
    )

    _launch_tool(
        binary=vibe_bin,
        args=vibe_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="VIBE",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="vibe",
        code_graph=code_graph,
        openai_api_url="https://api.mistral.ai",
    )


# ======================================================================# Kimi CLI
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable code graph indexing via codebase-memory-mcp (optional)",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option(
    "--kimi-api-url",
    default="https://api.kimi.com/coding/v1",
    help="Upstream Kimi coding endpoint (default: https://api.kimi.com/coding/v1)",
)
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("kimi_args", nargs=-1, type=click.UNPROCESSED)
def kimi(
    port: int,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    kimi_api_url: str,
    prepare_only: bool,
    kimi_args: tuple,
) -> None:
    """Launch Kimi CLI through Headroom proxy.

    \b
    Sets KIMI_CODE_BASE_URL for managed Kimi Code and KIMI_BASE_URL for legacy
    kimi-cli to route OpenAI-compatible /chat/completions traffic through
    Headroom. Managed Kimi Code needs one `/login` after the proxy URL changes
    so its OAuth slot matches that URL; legacy kimi-cli keeps its existing login.

    \b
    Examples:
        headroom wrap kimi                         # Start proxy + kimi
        headroom wrap kimi -- -m kimi-for-coding   # Pass args to kimi
        headroom wrap kimi --port 9999             # Custom proxy port
        headroom wrap kimi --kimi-api-url https://api.moonshot.ai/v1
    """
    if prepare_only:
        return

    kimi_bin = _require_binary(
        "kimi", "kimi-cli", install_hint="Install Kimi CLI: https://github.com/MoonshotAI/kimi-cli"
    )

    project = _project_name_from_cwd()
    env, env_vars_display = _build_kimi_launch_env(port, os.environ, project=project)

    def configure_kimi_launch(
        actual_port: int,
        current_args: tuple,
        current_env: dict[str, str],
        current_display: list[str],
    ) -> tuple[tuple, dict[str, str], list[str]]:
        del current_display
        updated_env, updated_display = _build_kimi_launch_env(
            actual_port, current_env, project=project
        )
        return current_args, updated_env, updated_display

    _launch_tool(
        binary=kimi_bin,
        args=kimi_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="KIMI",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="kimi",
        code_graph=code_graph,
        openai_api_url=kimi_api_url,
        configure_launch=configure_kimi_launch,
    )


# ======================================================================# Grok CLI
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@_serena_instructions_option
@proxy_port_option()
@click.option("--no-mcp", is_flag=True, help="Skip headroom MCP server registration")
@_code_memory_option
@_legacy_code_memory_options
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable the proxy's live code-graph file watcher for the current project.",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--backend",
    default=None,
    help="API backend for the proxy: 'anthropic' (default), 'litellm-xai', etc.",
)
@click.option("--anyllm-provider", default=None, help="Provider for any-llm backend")
@click.option("--region", default=None, help="Cloud region for Vertex/Bedrock backends")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("grok_args", nargs=-1, type=click.UNPROCESSED)
def grok(
    port: int,
    no_mcp: bool,
    no_tokensave: bool,
    serena: bool,
    no_serena: bool,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    verbose: bool,
    prepare_only: bool,
    grok_args: tuple,
) -> None:
    """Launch Grok CLI through Headroom proxy.

    \b
    Sets ``GROK_MODELS_BASE_URL`` so Grok routes inference traffic through
    Headroom while preserving native settings and authentication routing.
    Registers the headroom MCP server in ``~/.grok/config.toml`` so Grok can
    call ``headroom_retrieve`` on compression markers.

    \b
    Examples:
        headroom wrap grok                         # Start proxy + grok
        headroom wrap grok -- -p "fix the bug"     # Pass prompt to grok
        headroom wrap grok --no-mcp                # Skip MCP retrieve tool registration
        headroom wrap grok --code-memory serena    # Also register the Serena code-memory MCP
        headroom wrap grok --port 9999             # Custom proxy port
    """
    if not no_mcp and not file_retrieval_requested():
        from headroom.mcp_registry import GrokRegistrar

        _setup_headroom_mcp(GrokRegistrar(), port, verbose=verbose, force=True)
    elif verbose:
        click.echo("  Skipping MCP retrieve tool (--no-mcp or file retrieval)")

    from headroom.mcp_registry import GrokRegistrar

    _setup_coding_compressor(
        GrokRegistrar(),
        serena_context="grok",
        serena=serena,
        no_serena=no_serena,
        no_tokensave=no_tokensave,
        verbose=verbose,
        force=True,
    )

    if prepare_only:
        return

    grok_bin = _require_binary(
        "grok", install_hint="Install Grok CLI: https://docs.x.ai/docs/grok-cli"
    )

    env, env_vars_display = _build_grok_launch_env(
        port, os.environ, project=_project_name_from_cwd()
    )

    _launch_tool(
        binary=grok_bin,
        args=grok_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="GROK",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="grok",
        code_graph=code_graph,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        openai_api_url=_GROK_DEFAULT_API_URL,
    )


# ======================================================================# Cursor
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option(
    "--learn", is_flag=True, help="Enable live traffic learning (patterns saved to .cursor/rules/)"
)
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
def cursor(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
) -> None:
    """Start Headroom proxy for use with Cursor.

    \b
    Cursor reads its API configuration from its settings UI, not from
    environment variables. This command starts the proxy and prints the Cursor
    settings.

    \b
    After running this command, open Cursor and configure:
        Settings > Models > OpenAI API Key > Advanced > Override Base URL

    \b
    Example:
        headroom wrap cursor                # Start proxy + Cursor settings
        headroom wrap cursor --port 9999    # Custom proxy port
    """
    if prepare_only:
        return

    def _print_cursor_setup(actual_port: int) -> None:
        for line in _render_cursor_setup_lines(actual_port, project=_project_name_from_cwd()):
            click.echo(line)

    _run_proxy_only_watcher(
        agent_label="cursor",
        port=port,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        agent_type="cursor",
        print_setup_lines=_print_cursor_setup,
    )


# ======================================================================# Antigravity IDE
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
def antigravity(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
) -> None:
    """Start Headroom proxy for use with the Antigravity IDE.

    \b
    The Antigravity IDE does not support third-party model providers —
    its agent models are Google-managed. This command starts the proxy
    and prints what the integration actually covers: MCP server
    registration (`headroom mcp install --agent antigravity`) and the
    native `POST /v1internal:streamGenerateContent` endpoint for
    `google-antigravity` clients.

    \b
    Example:
        headroom wrap antigravity                # Start proxy + Antigravity setup
        headroom wrap antigravity --port 9999    # Custom proxy port
    """
    if prepare_only:
        return

    def _print_antigravity_setup(actual_port: int) -> None:
        for line in _render_antigravity_setup_lines(actual_port, project=_project_name_from_cwd()):
            click.echo(line)

    _run_proxy_only_watcher(
        agent_label="antigravity",
        port=port,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        agent_type="antigravity",
        print_setup_lines=_print_antigravity_setup,
    )


# ======================================================================# Grok Build
# ======================================================================


@wrap.command("grok-build", context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
def grok_build(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
) -> None:
    """Start Headroom proxy for use with Grok Build.

    \b
    Grok Build reads model endpoints from ``~/.grok/config.toml``. This
    command starts the proxy (upstream ``https://api.x.ai``, same as
    ``wrap grok``), injects a Headroom-managed ``[model.grok-build]``
    override, and prints next steps.

    \b
    Example:
        headroom wrap grok-build
        headroom wrap grok-build --port 9999
    """
    project = _project_name_from_cwd()
    if prepare_only:
        try:
            config_file = inject_grok_provider_config(port, project=project)
            click.echo(f"  Grok config: injected Headroom proxy override into {config_file}")
        except Exception as e:
            click.echo(f"  Warning: could not update Grok config {grok_config_paths()[0]}: {e}")
        return

    def _print_grok_build_setup(actual_port: int) -> None:
        try:
            config_file = inject_grok_provider_config(actual_port, project=project)
            click.echo(f"  Grok config: injected Headroom proxy override into {config_file}")
            click.echo()
        except Exception as e:
            click.echo(f"  Warning: could not update Grok config {grok_config_paths()[0]}: {e}")
            click.echo()
        for line in _render_grok_build_setup_lines(actual_port, project=project):
            click.echo(line)

    # Client hop is local proxy via config.toml; upstream must be xAI (not
    # the OpenAI default). Omitting this caused 401s with Grok auth headers.
    _run_proxy_only_watcher(
        agent_label="grok-build",
        port=port,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        agent_type="grok_build",
        print_setup_lines=_print_grok_build_setup,
        openai_api_url=_GROK_DEFAULT_API_URL,
    )


# ======================================================================# Cline (VS Code extension)
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
def cline(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
) -> None:
    """Start Headroom proxy for use with Cline (VS Code extension).

    \b
    Cline is a VS Code extension that reads its API configuration from the
    VS Code settings UI, not from environment variables. This command starts
    the proxy and prints the Cline settings the user should configure.

    \b
    After running this command, open Cline's settings in VS Code and configure
    the API Base URL to point at the local Headroom proxy.

    \b
    Uninstall: there is no ``headroom unwrap cline`` subcommand — nothing is
    written to the project.

    \b
    Examples:
        headroom wrap cline                  # Start proxy + Cline settings
        headroom wrap cline --port 9999      # Custom proxy port
    """
    if prepare_only:
        return

    def _print_cline_setup(actual_port: int) -> None:
        anthropic_base = _claude_proxy_base_url(actual_port)
        openai_base = f"http://127.0.0.1:{actual_port}/v1"
        click.echo("  Configure Cline in VS Code:")
        click.echo("    Settings > Cline > API Provider")
        click.echo(f"    Anthropic Base URL: {anthropic_base}")
        click.echo(f"    OpenAI Compatible Base URL: {openai_base}")

    _run_proxy_only_watcher(
        agent_label="cline",
        port=port,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        agent_type="cline",
        print_setup_lines=_print_cline_setup,
    )


# ======================================================================# ZCode (zcode.z.ai desktop app)
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
def zcode(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
) -> None:
    """Start Headroom proxy for use with ZCode (zcode.z.ai desktop app).

    \b
    ZCode is a desktop Electron app that reads its API configuration from
    the settings UI, not from environment variables. This command starts the
    proxy and prints the ZCode settings the user should configure.

    \b
    After running this command, open ZCode and configure:
        Settings > Model Settings > Add Provider
        Set OpenAI Base URL and/or Anthropic Base URL to the proxy URLs.

    \b
    Example:
        headroom wrap zcode                # Start proxy + ZCode settings
        headroom wrap zcode --port 9999    # Custom proxy port
    """
    if prepare_only:
        return

    # _ensure_proxy moves to another port when the requested one is held by a
    # non-Headroom service. Resolve that port first so the upstream is chosen
    # against the port the proxy will actually bind.
    if not no_proxy and not (_check_proxy(port) and not _foreign_listener(port)):
        try:
            port = _find_available_port(port)
        except (OSError, RuntimeError):
            pass  # _ensure_proxy reports the same error
    upstream = _detect_zcode_upstream(proxy_port=port)
    anthropic_url, openai_url = _zcode_upstream_to_urls(upstream)

    def _print_zcode_setup(actual_port: int = port) -> None:
        click.echo(f"  Detected provider: {upstream.provider_name}")
        click.echo(f"  Upstream: {upstream.base_url}")
        click.echo()
        for line in _render_zcode_setup_lines(actual_port):
            click.echo(line)

    _run_proxy_only_watcher(
        agent_label="zcode",
        port=port,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        agent_type="zcode",
        print_setup_lines=_print_zcode_setup,
        anthropic_api_url=anthropic_url,
        openai_api_url=openai_url,
    )


# ======================================================================# Continue (VS Code / JetBrains extension)
# ======================================================================


@wrap.command("continue", context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, file_okay=True, dir_okay=False),
    default=None,
    help="Path to Continue config.json (default: ./.continue/config.json)",
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
def continue_dev(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    config_path: Path | None,
    verbose: bool,
    prepare_only: bool,
) -> None:
    """Start Headroom proxy for use with Continue (VS Code / JetBrains).

    \b
    Continue reads its model configuration from .continue/config.json (a JSON
    document with a top-level ``systemMessage`` and a ``models`` array). This
    command starts the proxy and prints the per-model ``apiBase`` the user
    should configure manually.

    \b
    Continue is an IDE extension — its API base URL is configured per-model
    in config.json (or via the IDE UI), not via environment variables. The
    config file is overridable via --config.

    \b
    Uninstall: there is no ``headroom unwrap continue`` subcommand — the config
    file is left untouched.

    \b
    Examples:
        headroom wrap continue                # Start proxy + print apiBase
        headroom wrap continue --port 9999    # Custom proxy port
        headroom wrap continue --config path/to/config.json
    """
    config_file = config_path or (Path.cwd() / ".continue" / "config.json")

    if prepare_only:
        return

    def _print_continue_setup(actual_port: int) -> None:
        anthropic_base = _claude_proxy_base_url(actual_port)
        openai_base = f"http://127.0.0.1:{actual_port}/v1"
        click.echo("  Configure Continue in your IDE:")
        click.echo(f"    Edit {config_file} and set, per model:")
        click.echo(f'      "apiBase": "{openai_base}"          # OpenAI-compatible models')
        click.echo(f'      "apiBase": "{anthropic_base}"       # Anthropic models')

    _run_proxy_only_watcher(
        agent_label="continue",
        port=port,
        no_proxy=no_proxy,
        learn=learn,
        memory=memory,
        agent_type="continue",
        print_setup_lines=_print_continue_setup,
    )


# =============================================================================
# Hermes (Nous Research)
# =============================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--code-graph", is_flag=True, help="Enable code graph indexing")
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--backend", default=None, help="API backend")
@click.option("--anyllm-provider", default=None, help="Provider for any-llm backend")
@click.option("--region", default=None, help="Cloud region for Bedrock/Vertex")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("hermes_args", nargs=-1, type=click.UNPROCESSED)
def hermes(
    port: int,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    verbose: bool,
    prepare_only: bool,
    hermes_args: tuple,
) -> None:
    """Launch the Hermes agent through the Headroom proxy."""
    if prepare_only:
        return

    hermes_found = which_outside_cwd("hermes")
    hermes_bin = str(hermes_found) if hermes_found else None
    if not hermes_bin:
        click.echo("Error: 'hermes' not found in PATH.")
        click.echo("Install Hermes: https://hermes-agent.nousresearch.com/")
        raise SystemExit(1)

    provider_error = _hermes_provider_error(hermes_args)
    if provider_error:
        click.echo(provider_error)
        raise SystemExit(1)

    env, env_vars_display = _build_hermes_launch_env(port, os.environ)
    _launch_tool(
        binary=hermes_bin,
        args=hermes_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="HERMES",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="hermes",
        code_graph=code_graph,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
    )


# =============================================================================
# OpenClaw
# ======================================================================


@wrap.command("openclaw")
@_retired_context_tool_option
@click.option(
    "--plugin-path",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=None,
    help="Path to local OpenClaw plugin source directory (advanced/dev override)",
)
@click.option(
    "--plugin-spec",
    default=OPENCLAW_NPM_PACKAGE,
    show_default=True,
    help="NPM plugin spec for OpenClaw install (used when --plugin-path is omitted)",
)
@click.option(
    "--skip-build",
    is_flag=True,
    help="Skip npm install/build in local source mode (--plugin-path)",
)
@click.option(
    "--copy",
    is_flag=True,
    help="Install by copying plugin path instead of using --link",
)
@proxy_port_option(
    "--proxy-port", help_text="Headroom proxy port (default: $HEADROOM_PORT, else 8787)"
)
@click.option("--startup-timeout-ms", default=20000, type=int, help="Proxy startup timeout")
@click.option(
    "--gateway-provider-id",
    "gateway_provider_ids",
    multiple=True,
    help="OpenClaw provider id to route through Headroom (repeatable; default: openai-codex)",
)
@click.option(
    "--python-path",
    default=None,
    help="Optional Python executable for proxy launcher fallback",
)
@click.option(
    "--no-auto-start",
    is_flag=True,
    help="Disable plugin auto-start of local headroom proxy",
)
@click.option(
    "--no-restart",
    is_flag=True,
    help="Do not restart OpenClaw gateway at the end",
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.option("--existing-entry-json", default=None, hidden=True)
def openclaw(
    plugin_path: Path | None,
    plugin_spec: str,
    skip_build: bool,
    copy: bool,
    proxy_port: int,
    startup_timeout_ms: int,
    gateway_provider_ids: tuple[str, ...],
    python_path: str | None,
    no_auto_start: bool,
    no_restart: bool,
    verbose: bool,
    prepare_only: bool,
    existing_entry_json: str | None,
) -> None:
    """Install and configure Headroom OpenClaw plugin in one command.

    \b
    What this command does:
      1. Installs OpenClaw plugin from npm (or local --plugin-path)
      2. Builds plugin source if --plugin-path is used
      3. Writes minimal plugin config and sets contextEngine slot
      4. Validates config
      5. Restarts OpenClaw gateway (unless --no-restart)

    \b
    Example:
      headroom wrap openclaw
      headroom wrap openclaw --plugin-path C:\\git\\headroom\\plugins\\openclaw
    """
    if prepare_only:
        entry = _build_openclaw_plugin_entry(
            existing_entry=_decode_openclaw_entry_json(existing_entry_json),
            proxy_port=proxy_port,
            startup_timeout_ms=startup_timeout_ms,
            python_path=python_path,
            no_auto_start=no_auto_start,
            gateway_provider_ids=gateway_provider_ids,
            enabled=True,
        )
        click.echo(json.dumps(entry, separators=(",", ":")))
        return

    openclaw_found = which_outside_cwd("openclaw")
    openclaw_bin = str(openclaw_found) if openclaw_found else None
    if not openclaw_bin:
        raise click.ClickException("'openclaw' not found in PATH. Install OpenClaw CLI first.")

    plugin_dir = plugin_path.resolve() if plugin_path else None
    local_source_mode = plugin_dir is not None
    if plugin_dir:
        if not plugin_dir.exists():
            raise click.ClickException(f"Plugin path not found: {plugin_dir}.")
        if not (plugin_dir / "package.json").exists():
            raise click.ClickException(f"Invalid plugin path (missing package.json): {plugin_dir}")
        if not (plugin_dir / "openclaw.plugin.json").exists():
            raise click.ClickException(
                f"Invalid plugin path (missing openclaw.plugin.json): {plugin_dir}"
            )

    npm_found = which_outside_cwd("npm")
    npm_bin = str(npm_found) if npm_found else None
    if local_source_mode and not skip_build and not npm_bin:
        raise click.ClickException(
            "'npm' not found in PATH. Install Node/npm or rerun with --skip-build."
        )

    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║           HEADROOM WRAP: OPENCLAW             ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()
    if local_source_mode:
        click.echo(f"  Plugin source: local ({plugin_dir})")
    else:
        click.echo(f"  Plugin source: npm ({plugin_spec})")

    if local_source_mode and not skip_build and npm_bin:
        click.echo("  Building OpenClaw plugin (npm install + npm run build)...")
        _run_checked([npm_bin, "install"], cwd=plugin_dir, action="npm install")
        _run_checked([npm_bin, "run", "build"], cwd=plugin_dir, action="npm run build")
    elif not local_source_mode and skip_build:
        click.echo("  Skipping build: npm install mode does not build local source.")

    effective_python_path = python_path
    if effective_python_path is None and not no_auto_start and sys.executable:
        effective_python_path = sys.executable

    existing_entry = _read_openclaw_config_value(openclaw_bin, "plugins.entries.headroom")
    entry = _build_openclaw_plugin_entry(
        existing_entry=existing_entry,
        proxy_port=proxy_port,
        startup_timeout_ms=startup_timeout_ms,
        python_path=effective_python_path,
        no_auto_start=no_auto_start,
        gateway_provider_ids=gateway_provider_ids,
        enabled=True,
    )

    install_cmd = [
        openclaw_bin,
        "plugins",
        "install",
        "--dangerously-force-unsafe-install",
    ]
    if local_source_mode:
        if copy:
            install_cmd.append(str(plugin_dir))
            install_cwd = None
        else:
            install_cmd.extend(["--link", "."])
            install_cwd = plugin_dir
    else:
        install_cmd.append(plugin_spec)
        install_cwd = None

    click.echo("  Installing OpenClaw plugin...")
    install_result = run(
        install_cmd,
        cwd=str(install_cwd) if install_cwd else None,
        capture_output=True,
        text=True,
    )
    if install_result.returncode != 0:
        combined_error = "\n".join(
            x for x in [install_result.stderr.strip(), install_result.stdout.strip()] if x
        )
        # New OpenClaw releases retired the legacy scan override and require
        # source/capability confirmation instead. Retry only this explicit CLI
        # migration request for the selected plugin, preserving older releases
        # and terminal install-policy blocks.
        if (
            "--dangerously-force-unsafe-install is deprecated" in combined_error
            and "Install cancelled; rerun with --force" in combined_error
        ):
            install_cmd[3:4] = ["--force", "--accept-capabilities"]
            click.echo("  Confirming the selected plugin source and its declared capabilities...")
            install_result = run(
                install_cmd,
                cwd=str(install_cwd) if install_cwd else None,
                capture_output=True,
                text=True,
            )

    if install_result.returncode != 0:
        combined_error = "\n".join(
            x for x in [install_result.stderr.strip(), install_result.stdout.strip()] if x
        )
        plugin_already_exists = "plugin already exists" in combined_error.lower()
        linked_install_bug = (
            "also not a valid hook pack" in combined_error.lower()
            and "--dangerously-force-unsafe-install" in " ".join(install_cmd)
        )
        if plugin_already_exists:
            click.echo("  Plugin already installed; continuing with configuration/update steps.")
        elif linked_install_bug and local_source_mode and plugin_dir is not None:
            click.echo(
                "  OpenClaw linked-path install bug detected; applying extension-path fallback..."
            )
            target_dir = _copy_openclaw_plugin_into_extensions(
                plugin_dir=plugin_dir,
                openclaw_bin=openclaw_bin,
            )
            click.echo(f"  Fallback plugin copy completed: {target_dir}")
        else:
            details = combined_error or f"exit code {install_result.returncode}"
            raise click.ClickException(f"openclaw plugins install failed: {details}")
    elif verbose and install_result.stdout.strip():
        click.echo(install_result.stdout.strip())

    # Write the managed plugin entry only after a successful (or recoverable)
    # install, so a hard install failure leaves no stale
    # plugins.entries.headroom config behind.
    click.echo("  Writing plugin configuration...")
    _write_openclaw_plugin_entry(openclaw_bin, entry)

    _set_openclaw_context_engine_slot(openclaw_bin, "headroom")
    _run_checked(
        [openclaw_bin, "config", "validate"],
        action="openclaw config validate",
    )

    if no_restart:
        click.echo("  Skipping gateway restart (--no-restart).")
        click.echo(
            "  Run `openclaw gateway restart` (or `openclaw gateway start`) to apply plugin changes."
        )
    else:
        click.echo("  Applying plugin changes to OpenClaw gateway...")
        gateway_action, gateway_output = _restart_or_start_openclaw_gateway(openclaw_bin)
        click.echo(f"  Gateway {gateway_action}.")
        if verbose and gateway_output:
            click.echo(gateway_output)

    inspect_result = _run_checked(
        [openclaw_bin, "plugins", "inspect", "headroom"],
        action="openclaw plugins inspect headroom",
    )
    if verbose and inspect_result.stdout.strip():
        click.echo(inspect_result.stdout.strip())

    click.echo()
    click.echo("✓ OpenClaw is configured to use Headroom context compression.")
    click.echo("  Plugin: headroom")
    click.echo("  Slot:   plugins.slots.contextEngine = headroom")
    click.echo()


# ======================================================================# OpenCode
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@_serena_instructions_option
@proxy_port_option()
@click.option("--no-mcp", is_flag=True, help="Skip headroom MCP server registration")
@_code_memory_option
@click.option(
    "--no-serena",
    is_flag=True,
    hidden=True,
    help="Deprecated: Serena is off by default. Register no code-memory MCP.",
)
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable code graph indexing via codebase-memory-mcp (optional)",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option(
    "--copilot-subscription",
    is_flag=True,
    help="Route headroom/* models through the authenticated GitHub Copilot subscription",
)
@click.option(
    "--openai-api-url",
    default=None,
    envvar="OPENAI_TARGET_API_URL",
    help=(
        "Upstream base URL for OpenAI-compatible traffic, e.g. "
        "https://api.deepseek.com/v1. Without it the proxy forwards to "
        "https://api.openai.com/v1 (env: OPENAI_TARGET_API_URL)."
    ),
)
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--backend", default=None, help="API backend: 'anthropic', 'anyllm', 'litellm-vertex', etc."
)
@click.option("--anyllm-provider", default=None, help="Provider for any-llm backend")
@click.option("--region", default=None, help="Cloud region for Bedrock/Vertex")
@click.option(
    "--extra-model",
    "extra_model_specs",
    multiple=True,
    help=(
        "Extra model for the headroom provider, format "
        "id[=name[=context_window[=output_limit]]] (repeatable; "
        "env: HEADROOM_OPENCODE_EXTRA_MODELS, comma-separated)"
    ),
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("opencode_args", nargs=-1, type=click.UNPROCESSED)
def opencode(
    port: int,
    no_mcp: bool,
    no_serena: bool,
    code_graph: bool,
    no_proxy: bool,
    copilot_subscription: bool,
    openai_api_url: str | None,
    learn: bool,
    memory: bool,
    backend: str | None,
    anyllm_provider: str | None,
    region: str | None,
    extra_model_specs: tuple,
    verbose: bool,
    prepare_only: bool,
    opencode_args: tuple,
) -> None:
    """Launch OpenCode through Headroom proxy.

    \b
    Sets OPENCODE_CONFIG_CONTENT to route all OpenCode API calls through
    Headroom. Configures a headroom provider via @ai-sdk/openai-compatible.
    Also sets OPENAI_BASE_URL and ANTHROPIC_BASE_URL as fallbacks.
    On OpenCode 2.x, adds --standalone (unless --server is given) so a private
    server loads that config instead of a running background service.

    \b
    Examples:
        headroom wrap opencode                         # Start proxy + opencode
        headroom wrap opencode -- "fix the bug"        # Pass prompt to opencode
        headroom wrap opencode --no-mcp                # Skip MCP retrieve tool registration
        headroom wrap opencode --code-memory serena    # Also register the Serena MCP
        headroom wrap opencode --port 9999             # Custom proxy port
        headroom wrap opencode --backend anyllm --anyllm-provider groq
        headroom wrap opencode --copilot-subscription # Use a GitHub Copilot subscription
        headroom wrap opencode --extra-model "qwen2.5-coder:7b=Qwen Coder=32768"
        headroom wrap opencode --openai-api-url https://api.deepseek.com/v1

    \b
    Without --openai-api-url the proxy forwards OpenAI-compatible traffic to
    https://api.openai.com/v1, so a third-party key (DeepSeek, Together,
    OpenRouter, ...) is rejected upstream with OpenAI's 401 "Incorrect API key
    provided". Point the proxy at the real upstream instead:

    \b
        headroom wrap opencode --openai-api-url https://api.deepseek.com/v1
        OPENAI_TARGET_API_URL=https://api.deepseek.com/v1 headroom wrap opencode
    """
    # Env-provided extras persist across re-wraps; flag specs win on id collision.
    try:
        extra_models = extra_models_from_env()
        for spec in extra_model_specs:
            model_id, entry = parse_extra_model_spec(spec)
            extra_models[model_id] = entry
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--extra-model") from exc

    subscription_resolution = None
    if copilot_subscription:
        if openai_api_url:
            raise click.ClickException(
                "--openai-api-url cannot be combined with --copilot-subscription; "
                "the subscription resolves its own upstream."
            )
        effective_backend = backend or os.environ.get("HEADROOM_BACKEND")
        if effective_backend not in (None, "", "anthropic"):
            raise click.ClickException(
                "--copilot-subscription cannot be combined with translated backends "
                "such as anyllm or litellm-*; use the anthropic backend."
            )
        if no_proxy:
            raise click.ClickException(
                "--copilot-subscription cannot be combined with --no-proxy because "
                "it requires a private seeded proxy."
            )
        if prepare_only:
            raise click.ClickException(
                "--copilot-subscription cannot be combined with --prepare-only because "
                "it requires a running private seeded proxy."
            )
        subscription_resolution = _require_copilot_subscription_resolution()

    # Verify the opencode binary exists BEFORE mutating any config. Otherwise a
    # missing binary leaves headroom MCP/Serena/memory entries in the user's
    # opencode config and an injected AGENTS.md, then errors with no cleanup --
    # the config-before-verify anti-pattern (#1614). Siblings (claude, codex,
    # goose, omp) already check first. `--prepare-only` intentionally writes
    # config without launching, so it is exempt.
    opencode_bin: str | None = None
    if not prepare_only:
        opencode_bin = _require_binary(
            "opencode", install_hint="Install OpenCode: https://opencode.ai"
        )

    # Likewise refuse a reused proxy that cannot honor --openai-api-url before
    # touching OpenCode's config or registering a client marker; the same check
    # inside _ensure_proxy would only fire after those edits.
    if not prepare_only and no_proxy and openai_api_url:
        _require_no_proxy_openai_upstream(port, openai_api_url)

    # Snapshot OpenCode config.json BEFORE any wrap-time mutation so
    # `headroom unwrap opencode` can restore the user's pre-wrap state.
    _opencode_config_file, _opencode_backup_file = opencode_config_paths()
    snapshot_opencode_config_if_unwrapped(_opencode_config_file, _opencode_backup_file)
    # Without a pre-wrap file there is no backup to restore, so record that
    # Headroom owns the file it is about to create.
    record_opencode_config_origin(_opencode_config_file)

    # Register headroom MCP server in OpenCode config so OpenCode can
    # call headroom_retrieve on compression markers from the proxy.
    if not no_mcp and not file_retrieval_requested():
        from headroom.mcp_registry import OpencodeRegistrar

        _setup_headroom_mcp(OpencodeRegistrar(), port, verbose=verbose, force=True)
    elif verbose:
        click.echo("  Skipping MCP retrieve tool (--no-mcp or file retrieval)")

    from headroom.mcp_registry import OpencodeRegistrar

    # Serena ships no "opencode" context (only agent/codex/claude-code/ide/…);
    # passing --context opencode crashes Serena on launch (#1549/#1572). Use
    # the generic "agent" context, which OpenCode is.
    _setup_coding_compressor(
        OpencodeRegistrar(),
        serena_context="agent",
        no_serena=no_serena,
        verbose=verbose,
        force=True,
    )

    # Launch-time memory setup must follow the temporary provider check.
    def setup_opencode_memory() -> None:
        click.echo("  Setting up memory for OpenCode...")
        try:
            _prepare_project_memory_db()
        except OSError as exc:
            click.echo(f"  Warning: refusing project memory store: {exc}")
            return
        mem_user = os.environ.get("USER", os.environ.get("USERNAME", "default"))
        _inject_memory_mcp_config(mem_user)
        agents_md = Path.cwd() / "AGENTS.md"
        _inject_memory_agents_md(agents_md)

    if prepare_only:
        if memory:
            setup_opencode_memory()
        inject_opencode_provider_config(port, extra_models, keep_user_entries=bool(openai_api_url))
        return

    # Past the prepare-only return the launch path always ran the binary check
    # above, so opencode_bin is resolved.
    assert opencode_bin is not None

    # Register our proxy client marker BEFORE _ensure_proxy so that another
    # wrapper's cleanup sees us as an active client and doesn't terminate a
    # shared proxy during the startup gap.
    #
    # Mirrors claude()'s token minting; only reaches OpenCode when the
    # plugin layer is loaded (see build_launch_env).
    _session_token = secrets.token_urlsafe(32)
    _register_proxy_client(port, session_token=_session_token)

    # Resolve port before config injection so the provider block and MCP
    # URL both point at the port the proxy will actually be on.
    _opencode_proxy, actual_port = _ensure_proxy(
        port,
        no_proxy,
        learn=learn,
        memory=memory,
        agent_type="opencode",
        code_graph=code_graph,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        openai_api_url=(
            subscription_resolution.api_url if subscription_resolution else openai_api_url
        ),
        require_openai_api_url=bool(openai_api_url),
        copilot_api_token=(subscription_resolution.token if subscription_resolution else None),
        copilot_refresh_oauth_token=(
            subscription_resolution.refresh_oauth_token if subscription_resolution else None
        ),
        copilot_api_token_expires_at=(
            subscription_resolution.api_token_expires_at if subscription_resolution else None
        ),
    )

    launch_started = False
    try:
        # If the proxy fell back to a different port, move our marker so
        # cleanup tracking stays accurate and update MCP config.
        if actual_port != port:
            _unregister_proxy_client(port)
            _register_proxy_client(actual_port, session_token=_session_token)
            if not no_mcp and not file_retrieval_requested():
                from headroom.mcp_registry import OpencodeRegistrar

                _setup_headroom_mcp(OpencodeRegistrar(), actual_port, verbose=verbose, force=True)

        launch_environ = os.environ.copy()
        if subscription_resolution is not None:
            _scrub_copilot_subscription_launch_env(launch_environ)
        env, env_vars_display = _build_opencode_launch_env(
            actual_port,
            launch_environ,
            project=_project_name_from_cwd(),
            include_mcp=not no_mcp and not file_retrieval_requested(),
            extra_models=extra_models,
            session_token=_session_token,
        )

        # OPENCODE_CONFIG_CONTENT already points this launch at the temporary
        # port. Leave the persistent provider pointing at the shared proxy.
        if actual_port == port or not file_retrieval_requested():
            inject_opencode_provider_config(
                actual_port, extra_models, keep_user_entries=bool(openai_api_url)
            )
        elif not openai_api_url and _opencode_config_file.exists():
            # OpenCode merges the launch provider into the saved provider.
            # Overriding baseURL alone keeps any saved third-party credentials.
            from headroom.providers.opencode.config import load_user_opencode_config

            saved = load_user_opencode_config(
                fsutil.read_text(_opencode_config_file), _opencode_config_file
            )
            providers = saved.get("provider")
            stored_provider = providers.get("headroom") if isinstance(providers, dict) else None
            stored_options = (
                stored_provider.get("options") if isinstance(stored_provider, dict) else None
            )
            if isinstance(stored_options, dict) and any(
                value
                for key, value in stored_options.items()
                if key not in {"baseURL", "timeout", "chunkTimeout", "includeUsage"}
            ):
                raise click.ClickException(
                    "OpenCode has saved Headroom provider options. Specify --openai-api-url "
                    "for their intended upstream or remove those options before using a "
                    "temporary file retrieval proxy."
                )
        if memory:
            setup_opencode_memory()

        # OpenCode 2.x otherwise attaches to an already-running background
        # service that never sees this launch's OPENCODE_CONFIG_CONTENT.
        launch_args = with_opencode_standalone(opencode_args, opencode_major_version(opencode_bin))
        if verbose and launch_args != tuple(opencode_args):
            click.echo("  OpenCode 2.x: adding --standalone so it loads Headroom's config")

        # Proxy already started by _ensure_proxy above; tell _launch_tool to
        # skip duplicate startup.
        launch_started = True
        try:
            _launch_tool(
                binary=opencode_bin,
                args=launch_args,
                env=env,
                port=actual_port,
                no_proxy=True,
                tool_label="OPENCODE",
                env_vars_display=env_vars_display,
                learn=learn,
                memory=memory,
                agent_type="opencode",
                code_graph=code_graph,
                backend=backend,
                anyllm_provider=anyllm_provider,
                region=region,
            )
        except SystemExit as exc:
            # _launch_tool raises plain SystemExit after a child exits, but
            # chains pre-launch failures as the cause.
            if exc.__cause__ is not None:
                launch_started = False
            raise
        except BaseException:
            launch_started = False
            raise
    finally:
        if not launch_started and _opencode_proxy and _opencode_proxy.poll() is None:
            _other = _live_proxy_clients(actual_port, exclude_self=True)
            if not _other:
                _opencode_proxy.terminate()
                try:
                    _opencode_proxy.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _opencode_proxy.kill()


# =============================================================================
# OpenCode (unwrap)
# =============================================================================


@unwrap.command("opencode")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_opencode(port: int, no_stop_proxy: bool) -> None:
    """Undo ``headroom wrap opencode`` edits to the active OpenCode config file.

    Behaviour:

    * If a pre-wrap backup (``opencode.json.headroom-backup``) exists, the
      original file is restored byte-for-byte and the backup is removed.
    * Otherwise, if Headroom recorded what it owns in the config (the
      ``opencode.json.headroom-managed.json`` sidecar), the injected model
      ids and baseURL are removed and the rest of the file is preserved.
    * Otherwise, if the config file still contains the Headroom-managed
      block, that block is stripped out and the rest of the file is
      preserved.
    * If the config only ever contained Headroom-written content, the file
      is removed entirely so OpenCode falls back to its defaults.
    * If none of the above applies, this is a safe no-op.
    """
    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║         HEADROOM UNWRAP: OPENCODE             ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()

    config_file, backup_file = opencode_config_paths()
    migrate_legacy_opencode_jsonc_backup(config_file, backup_file)
    managed_state = read_managed_state(config_file)
    removed_managed = False

    if backup_file.exists():
        try:
            shutil.copy2(backup_file, config_file)
            backup_file.unlink()
            click.echo(f"  Restored prior {config_file} from pre-wrap backup.")
            status = "restored"
        except OSError as exc:
            raise click.ClickException(
                f"could not restore OpenCode config from backup: {exc}"
            ) from exc
        clear_managed_state(config_file)
    elif config_file.exists() and managed_state is not None:
        # Headroom wrote this file (or part of it) and recorded what it owns:
        # undo exactly that, and keep everything the user added.
        content = _read_text(config_file)
        data = _parse_json_loose(content)
        if not data and content.strip():
            # Unparseable config: leave it alone rather than rewrite it.
            click.echo(f"  Nothing to undo: {config_file} is not valid JSON.")
            status = "noop"
        elif remove_managed_opencode_provider(data, managed_state):
            _write_text(config_file, json.dumps(data, indent=2) + "\n", root=None)
            click.echo(
                f"  Removed Headroom's provider entry from {config_file}; other content preserved."
            )
            status = "cleaned"
            removed_managed = True
            clear_managed_state(config_file)
        else:
            click.echo(f"  Nothing to undo: {config_file} has no Headroom-managed provider entry.")
            status = "noop"
            clear_managed_state(config_file)
    elif config_file.exists():
        content = _read_text(config_file)
        if _PROVIDER_MARKER_START in content or _MCP_MARKER_START in content:
            cleaned = strip_opencode_headroom_blocks(content)
            if cleaned.strip():
                _write_text(config_file, cleaned + "\n", root=None)
                click.echo(f"  Removed Headroom block from {config_file}; other content preserved.")
                status = "cleaned"
            else:
                config_file.unlink()
                click.echo(f"  Removed {config_file} (contained only Headroom-written config).")
                status = "removed"
        else:
            click.echo(f"  Nothing to undo: {config_file} has no Headroom wrap markers.")
            status = "noop"
    else:
        click.echo(f"  Nothing to undo: {config_file} does not exist.")
        status = "noop"
        clear_managed_state(config_file)

    # Remove Serena MCP if it was installed by Headroom.
    # Also remove the headroom MCP server itself.
    from headroom.mcp_registry import OpencodeRegistrar

    opencode_registrar = OpencodeRegistrar()
    if opencode_registrar.detect():
        if opencode_registrar.unregister_server("headroom"):
            click.echo("  Removed Headroom MCP server from OpenCode.")
        serena_status = _remove_headroom_installed_serena_mcp(opencode_registrar)
        if serena_status == "removed":
            click.echo("  Removed Headroom-installed Serena MCP server from OpenCode.")
        elif serena_status == "failed":
            click.echo("  Serena MCP server matched Headroom ledger but could not be removed.")

    # A config Headroom created has no pre-wrap content to restore, so it is
    # removed once the Headroom-owned entries are gone.
    if (
        removed_managed
        and managed_state is not None
        and managed_state.created_file
        and config_file.exists()
        and opencode_config_is_empty(config_file)
    ):
        config_file.unlink()
        click.echo(f"  Removed {config_file} (contained only Headroom-written config).")
        status = "removed"

    click.echo()
    click.echo("✓ OpenCode is no longer routed through the Headroom proxy.")
    if not no_stop_proxy and status != "noop":
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)
    click.echo()


@unwrap.command("openclaw")
@click.option(
    "--proxy-port", default=8787, type=click.IntRange(1, 65535), help="Headroom proxy port"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
@click.option("--no-restart", is_flag=True, help="Do not restart OpenClaw gateway at the end")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.option("--existing-entry-json", default=None, hidden=True)
def unwrap_openclaw(
    proxy_port: int,
    no_stop_proxy: bool,
    no_restart: bool,
    verbose: bool,
    prepare_only: bool,
    existing_entry_json: str | None,
) -> None:
    """Disable the Headroom OpenClaw plugin and restore the legacy engine slot."""
    if prepare_only:
        click.echo(
            json.dumps(
                _build_openclaw_unwrap_entry(_decode_openclaw_entry_json(existing_entry_json)),
                separators=(",", ":"),
            )
        )
        return

    openclaw_found = which_outside_cwd("openclaw")
    openclaw_bin = str(openclaw_found) if openclaw_found else None
    if not openclaw_bin:
        raise click.ClickException("'openclaw' not found in PATH. Install OpenClaw CLI first.")

    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║          HEADROOM UNWRAP: OPENCLAW            ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()
    click.echo("  Disabling Headroom plugin and removing engine mapping...")

    existing_entry = _read_openclaw_config_value(openclaw_bin, "plugins.entries.headroom")
    entry = _build_openclaw_unwrap_entry(existing_entry)
    _write_openclaw_plugin_entry(openclaw_bin, entry)
    _set_openclaw_context_engine_slot(openclaw_bin, "legacy")
    _run_checked(
        [openclaw_bin, "config", "validate"],
        action="openclaw config validate",
    )

    if no_restart:
        click.echo("  Skipping gateway restart (--no-restart).")
        click.echo(
            "  Run `openclaw gateway restart` (or `openclaw gateway start`) to apply unwrap changes."
        )
    else:
        click.echo("  Applying unwrap changes to OpenClaw gateway...")
        gateway_action, gateway_output = _restart_or_start_openclaw_gateway(openclaw_bin)
        click.echo(f"  Gateway {gateway_action}.")
        if verbose and gateway_output:
            click.echo(gateway_output)

    if verbose:
        inspect_result = _run_checked(
            [openclaw_bin, "plugins", "inspect", "headroom"],
            action="openclaw plugins inspect headroom",
        )
        if inspect_result.stdout.strip():
            click.echo(inspect_result.stdout.strip())

    click.echo()
    click.echo("✓ OpenClaw Headroom wrap removed.")
    click.echo("  Plugin: headroom (installed, disabled)")
    click.echo("  Slot:   plugins.slots.contextEngine = legacy")
    if not no_stop_proxy:
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(proxy_port), proxy_port)
    click.echo()


# ======================================================================# OpenAI Codex CLI (unwrap)
# ======================================================================


@unwrap.command("grok-build")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_grok_build(port: int, no_stop_proxy: bool) -> None:
    """Undo ``headroom wrap grok-build`` edits to the active Grok config file."""
    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║         HEADROOM UNWRAP: GROK BUILD          ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()

    try:
        status, config_file = restore_grok_provider_config()
    except Exception as e:  # pragma: no cover - filesystem-level errors
        raise click.ClickException(f"could not unwrap Grok Build config: {e}") from e

    if status == "restored":
        click.echo(f"  Restored prior {config_file} from pre-wrap backup.")
    elif status == "cleaned":
        click.echo(f"  Removed Headroom block from {config_file}; other content preserved.")
    elif status == "removed":
        click.echo(f"  Removed {config_file} (contained only Headroom-written config).")
    else:
        if not os.environ.get("GROK_HOME"):
            click.echo(
                "  Warning: found no Headroom wrap markers in the default Grok config. "
                "If you wrapped Grok Build with GROK_HOME, rerun unwrap with the same "
                "environment variable, e.g. GROK_HOME=/path/to/grok-home "
                "headroom unwrap grok-build."
            )
        click.echo(f"  Nothing to undo: {config_file} has no Headroom wrap markers.")

    click.echo()
    click.echo("✓ Grok Build is no longer routed through the Headroom proxy.")
    if not no_stop_proxy and status != "noop":
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)
    click.echo()


@unwrap.command("codex")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_codex(port: int, no_stop_proxy: bool) -> None:
    """Undo ``headroom wrap codex`` and ``headroom init codex`` routing in the Codex config.

    Behaviour:

    * If a pre-wrap backup (``config.toml.headroom-backup``) exists, the
      original file is restored byte-for-byte and the backup is removed.
    * Otherwise, if the config file still contains the Headroom-managed
      block, that block is stripped out and the rest of the file is
      preserved.
    * If the config only ever contained Headroom-written content, the file
      is removed entirely so Codex falls back to its defaults.
    * If neither a backup nor a Headroom block is present, this is a safe
      no-op (the user either never wrapped that config, or already unwrapped
      it). When ``CODEX_HOME`` is unset, print a warning hint because Headroom
      may be looking at the default config while Codex was wrapped with a
      custom home.
    """
    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║           HEADROOM UNWRAP: CODEX              ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()

    from headroom.cli.init import _codex_hooks_path

    try:
        _refuse_broken_codex_config()
    except OSError as e:
        raise click.ClickException(f"could not unwrap Codex config: {e}") from e

    # `headroom init codex` also adds hooks that start the proxy on every Codex
    # session. Remove them first: whether other hooks remain decides if init's
    # `[features].hooks` flag can go with the routing.
    hooks_file = _codex_hooks_path(True)
    try:
        # The removal skips a file it cannot read or parse, so check that here.
        if hooks_file.exists() and (hooks_text := _read_text(hooks_file).strip()):
            json.loads(hooks_text)
        hooks_removed = _remove_codex_managed_hooks(hooks_file)
    except (OSError, ValueError) as e:
        # Still undo the routing; the flag stays while these hooks remain.
        hooks_removed = False
        click.echo(f"  Warning: could not remove Headroom init hooks from {hooks_file}: {e}")
    try:
        status, config_file = _restore_codex_provider_config(
            keep_feature_flag=_hooks_file_has_hooks(hooks_file)
        )
    except Exception as e:  # pragma: no cover - filesystem-level errors
        raise click.ClickException(f"could not unwrap Codex config: {e}") from e

    if hooks_removed:
        click.echo(f"  Removed Headroom init hooks from {hooks_file}.")
    if status == "restored":
        click.echo(f"  Restored prior {config_file} from pre-wrap backup.")
    elif status == "cleaned":
        click.echo(f"  Removed Headroom block from {config_file}; other content preserved.")
    elif status == "removed":
        click.echo(f"  Removed {config_file} (contained only Headroom-written config).")
    elif not hooks_removed:
        if not os.environ.get("CODEX_HOME"):
            click.echo(
                "  Warning: found no Headroom wrap markers in the default Codex config. "
                "If you wrapped Codex with CODEX_HOME, rerun unwrap with the same "
                "environment variable, e.g. CODEX_HOME=/path/to/codex-home "
                "headroom unwrap codex."
            )
        click.echo(f"  Nothing to undo: {config_file} has no Headroom wrap markers.")

    # tokensave and Serena are each written as their own [mcp_servers.<name>]
    # table with Headroom markers, separate from the provider block handled
    # above — a "cleaned" restore leaves them behind. Remove them explicitly
    # (only if we installed them), mirroring unwrap_claude. Runs after the
    # restore so a backup-restore that already dropped them is a safe no-op.
    from headroom.mcp_registry import CodexRegistrar

    codex_registrar = CodexRegistrar()
    if codex_registrar.detect():
        tokensave_status = _remove_headroom_installed_tokensave_mcp(codex_registrar)
        if tokensave_status == "removed":
            click.echo("  Removed Headroom-installed tokensave MCP server from Codex.")
        elif tokensave_status == "failed":
            click.echo("  tokensave MCP server matched Headroom ledger but could not be removed.")

        serena_status = _remove_headroom_installed_serena_mcp(codex_registrar)
        if serena_status == "removed":
            click.echo("  Removed Headroom-installed Serena MCP server from Codex.")
        elif serena_status == "failed":
            click.echo("  Serena MCP server matched Headroom ledger but could not be removed.")

    if status in {"restored", "cleaned", "removed"}:
        # Hand the threads back to the native-provider menu so the full history
        # stays visible once Codex no longer routes through Headroom. Best-effort.
        retag_to_native(_codex_home_dir())

    click.echo()
    click.echo("✓ Codex is no longer routed through the Headroom proxy.")
    if not no_stop_proxy and status != "noop":
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)
    click.echo()


# ======================================================================# Oh My Pi (omp)
# ======================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option(
    "--code-graph",
    is_flag=True,
    help="Enable code graph indexing via codebase-memory-mcp (optional)",
)
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("omp_args", nargs=-1, type=click.UNPROCESSED)
def omp(
    port: int,
    code_graph: bool,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    verbose: bool,
    prepare_only: bool,
    omp_args: tuple,
) -> None:
    """Launch Oh My Pi (omp) through Headroom proxy.

    \b
    Points omp's built-in `anthropic`, `openai` (API-key), and `openai-codex`
    (OAuth) providers at Headroom by injecting marker-fenced base-URL overrides
    into ~/.omp/agent/models.yml (pre-wrap file backed up byte-for-byte; undo
    with `headroom unwrap omp`). omp resolves these endpoints from models.yml —
    ANTHROPIC_BASE_URL only affects its web-search helper — and same-ID
    overrides keep omp's bundled model catalog and stored credentials. OMP
    Codex appends `/codex/responses`, which Headroom already aliases. Gemini
    and other providers keep their normal endpoints.

    \b
    Examples:
        headroom wrap omp                       # Start proxy + omp
        headroom wrap omp -- -p "fix the bug"   # omp in non-interactive print mode
        headroom wrap omp -- --model opus       # Pick a model (fuzzy match)
        headroom unwrap omp                     # Restore pre-wrap models.yml
    """
    if prepare_only:
        _inject_omp_models_override(port, _project_name_from_cwd())
        return

    omp_bin = _require_binary(
        "omp", install_hint="Install Oh My Pi: npm install -g @oh-my-pi/pi-coding-agent"
    )

    env, env_vars_display = _build_omp_launch_env(
        port, os.environ, project=_project_name_from_cwd()
    )

    # Durable endpoint redirect (survives omp-spawned child sessions, which
    # re-read models.yml rather than inheriting a parent env) — same durable
    # wrap + backup + unwrap contract as the Codex config.toml injection.
    models_file, _ = _inject_omp_models_override(port, _project_name_from_cwd())
    click.echo(f"  models.yml override written: {models_file}")

    _launch_tool(
        binary=omp_bin,
        args=omp_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="OMP",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="omp",
        code_graph=code_graph,
    )


@unwrap.command("omp")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_omp(port: int, no_stop_proxy: bool) -> None:
    """Undo ``headroom wrap omp`` edits to omp's models.yml.

    Restores the byte-for-byte pre-wrap backup when one exists, or removes the
    wrap-created file when there was no models.yml before wrapping. A
    models.yml the wrap does not manage is never touched.
    """
    status = _restore_omp_models_override()
    if status == "restored":
        click.echo(f"  Restored pre-wrap models.yml from backup: {_omp_models_yml_path()}")
    elif status == "removed":
        click.echo(f"  Removed wrap-created models.yml: {_omp_models_yml_path()}")
    else:
        click.echo("  No Headroom-managed models.yml found — nothing to restore.")

    click.echo()
    click.echo("✓ omp is no longer routed through the Headroom proxy.")
    if not no_stop_proxy and status != "noop":
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)
    click.echo()


# =============================================================================
# Factory Droid
# =============================================================================


@wrap.command(context_settings={"ignore_unknown_options": True})
@_retired_context_tool_option
@proxy_port_option()
@click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)")
@click.option("--learn", is_flag=True, help="Enable live traffic learning")
@click.option("--memory", is_flag=True, help="Enable persistent cross-session memory")
@click.option(
    "--factory-api-url",
    default=None,
    help=(
        "Real Factory upstream the proxy forwards to (default: $FACTORY_API_BASE_URL, "
        f"else {DEFAULT_FACTORY_API_URL})"
    ),
)
@click.option("--verbose", "-v", is_flag=True, help="Verbose output")
@click.option("--prepare-only", is_flag=True, hidden=True)
@click.argument("droid_args", nargs=-1, type=click.UNPROCESSED)
def droid(
    port: int,
    no_proxy: bool,
    learn: bool,
    memory: bool,
    factory_api_url: str | None,
    verbose: bool,
    prepare_only: bool,
    droid_args: tuple,
) -> None:
    """Launch Factory Droid through Headroom proxy.

    \b
    Sets FACTORY_API_BASE_URL for the droid process only, pointing it at the
    proxy, which forwards to the real Factory upstream. The Anthropic-shaped
    /api/llm/a/v1/messages route is compressed; every other /api/* path is
    forwarded verbatim (OpenAI-shaped /api/llm/o/* traffic is not compressed
    yet). Nothing durable is written: no Droid config, no customModels.

    \b
    Examples:
        headroom wrap droid                          # Start proxy + droid
        headroom wrap droid -- exec "fix the bug"    # Non-interactive run
        headroom wrap droid --factory-api-url https://factory.example.com
    """
    upstream = canonical_factory_api_url(resolve_factory_upstream(factory_api_url))
    if upstream is None:
        raise click.ClickException(
            "Factory upstream must be an http(s) URL with a non-loopback host and no "
            "credentials, query or fragment (from --factory-api-url, else "
            "FACTORY_API_BASE_URL). If FACTORY_API_BASE_URL still points at a local "
            "proxy from an earlier session, unset it."
        )

    if prepare_only:
        click.echo(f"FACTORY_API_BASE_URL={droid_proxy_base_url(port)}")
        click.echo(f"upstream={upstream}")
        return

    droid_found = which_outside_cwd("droid")
    droid_bin = str(droid_found) if droid_found else None
    if not droid_bin:
        click.echo("Error: 'droid' not found in PATH.")
        click.echo("Install Factory Droid: see https://docs.factory.ai")
        raise SystemExit(1)

    env = os.environ.copy()
    env["FACTORY_API_BASE_URL"] = droid_proxy_base_url(port)
    env_vars_display = [
        f"FACTORY_API_BASE_URL={env['FACTORY_API_BASE_URL']}",
        f"Factory upstream: {upstream}",
    ]

    _launch_tool(
        binary=droid_bin,
        args=droid_args,
        env=env,
        port=port,
        no_proxy=no_proxy,
        tool_label="DROID",
        env_vars_display=env_vars_display,
        learn=learn,
        memory=memory,
        agent_type="droid",
        factory_api_url=upstream,
    )


# =============================================================================
# Grok CLI (unwrap)


@unwrap.command("grok")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_grok(port: int, no_stop_proxy: bool) -> None:
    """Undo durable ``headroom wrap grok`` MCP and guidance edits.

    Grok inference routing is session-scoped via ``GROK_MODELS_BASE_URL`` and
    does not require config restoration. Native settings and authentication
    routing stay unchanged. This command removes Headroom MCP servers from
    ``~/.grok/config.toml``.
    """
    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║            HEADROOM UNWRAP: GROK              ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()

    from headroom.mcp_registry import GrokRegistrar

    grok_registrar = GrokRegistrar()
    removed_any = False
    if grok_registrar.detect():
        tokensave_status = _remove_headroom_installed_tokensave_mcp(grok_registrar)
        if tokensave_status == "removed":
            click.echo("  Removed Headroom-installed tokensave MCP server from Grok.")
            removed_any = True
        elif tokensave_status == "failed":
            click.echo("  tokensave MCP server matched Headroom ledger but could not be removed.")

        serena_status = _remove_headroom_installed_serena_mcp(grok_registrar)
        if serena_status == "removed":
            click.echo("  Removed Headroom-installed Serena MCP server from Grok.")
            removed_any = True
        elif serena_status == "failed":
            click.echo("  Serena MCP server matched Headroom ledger but could not be removed.")

        if grok_registrar.unregister_server("headroom"):
            click.echo("  Removed Headroom MCP server from Grok config.")
            removed_any = True

    if not removed_any:
        click.echo("  Nothing to undo: no Headroom MCP markers found.")

    click.echo()
    click.echo("✓ Grok is no longer configured for Headroom MCP retrieval.")
    click.echo("  Start Grok without `headroom wrap grok` so API traffic skips the proxy.")
    if not no_stop_proxy and removed_any:
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)
    click.echo()


# ======================================================================# ZCode (unwrap)
# ======================================================================


@unwrap.command("zcode")
@click.option(
    "--port", "-p", default=8787, type=click.IntRange(1, 65535), help="Proxy port (default: 8787)"
)
@click.option("--no-stop-proxy", is_flag=True, help="Do not stop the local Headroom proxy")
def unwrap_zcode(port: int, no_stop_proxy: bool) -> None:
    """Stop routing ZCode through Headroom.

    ``wrap zcode`` only prints settings for ZCode's UI (it writes no ZCode
    config), so there is nothing to restore — this stops the local proxy.
    """
    click.echo()
    click.echo("  ╔═══════════════════════════════════════════════╗")
    click.echo("  ║           HEADROOM UNWRAP: ZCODE             ║")
    click.echo("  ╚═══════════════════════════════════════════════╝")
    click.echo()

    click.echo("  Remove the Headroom base URLs from ZCode's provider settings.")
    click.echo()
    click.echo("✓ ZCode is no longer routed through the Headroom proxy.")
    if not no_stop_proxy:
        _echo_unwrap_proxy_stop_status(_stop_local_proxy_for_unwrap(port), port)
    click.echo()


def _warn_proxy_mode_mismatch(running_config: dict[str, Any] | None) -> None:
    """Warn when reuse ignores this session's startup-only settings.

    Do not restart a shared proxy: other clients may be attached to it.
    """
    config = running_config or {}
    mismatches: list[str] = []
    requested_min = os.environ.get("HEADROOM_MIN_TOKENS")
    running_min = config.get("min_tokens_to_crush")
    if requested_min is not None and isinstance(running_min, int):
        try:
            requested_min_value = int(requested_min)
        except ValueError:
            requested_min_value = None
        if requested_min_value is not None and requested_min_value != running_min:
            mismatches.append(f"HEADROOM_MIN_TOKENS={requested_min_value} (running: {running_min})")

    requested_excludes = os.environ.get("HEADROOM_EXCLUDE_TOOLS")
    running_excludes = config.get("exclude_tools")
    if (
        requested_excludes is not None
        and isinstance(running_excludes, list)
        and all(isinstance(name, str) for name in running_excludes)
    ):
        from headroom.config import DEFAULT_EXCLUDE_TOOLS

        defaults = {name.lower() for name in DEFAULT_EXCLUDE_TOOLS}
        requested_names = {
            name.strip().lower() for name in requested_excludes.split(",") if name.strip()
        }
        running_names = {name.lower() for name in running_excludes}
        if requested_names | defaults != running_names | defaults:
            mismatches.append(
                f"HEADROOM_EXCLUDE_TOOLS={sorted(requested_names)!r} "
                f"(running: {sorted(running_names)!r})"
            )

    if mismatches:
        click.echo(
            "  Warning: this session requested "
            + "; ".join(mismatches)
            + ", but those settings are fixed at proxy startup. "
            "Restart the proxy, or use --port for a separate one."
        )
    requested = os.environ.get("HEADROOM_MODE")
    running = (running_config or {}).get("mode")
    if not requested or not isinstance(running, str):
        return
    from headroom.proxy.proxy_mode_policy import normalize_proxy_mode_decision

    decision = normalize_proxy_mode_decision(requested, default=running)
    if not decision.unknown and decision.normalized != running:
        click.echo(
            f"  Warning: this session requested {decision.normalized!r} mode but the "
            f"running proxy is in {running!r} mode (mode is fixed at proxy startup). "
            "Restart the proxy, or use --port for a separate one."
        )


# ======================================================================# Registry-generated wrap commands
# ======================================================================# Env-var tools are described declaratively in headroom.providers.wrap_registry;
# one click command per WrapTarget is generated here.


def _make_registry_command(target: WrapTarget) -> click.Command:
    def _run(
        port: int,
        code_graph: bool,
        no_proxy: bool,
        learn: bool,
        memory: bool,
        backend: str | None,
        anyllm_provider: str | None,
        region: str | None,
        verbose: bool,
        prepare_only: bool,
        tool_args: tuple,
    ) -> None:
        if prepare_only:
            return

        tool_bin = _require_binary(target.binary, install_hint=target.install_hint)

        # Exported before proxy startup so _start_proxy forwards it as --mode;
        # an explicit HEADROOM_MODE always wins.
        if target.default_mode and not os.environ.get("HEADROOM_MODE"):
            os.environ["HEADROOM_MODE"] = target.default_mode

        env, env_vars_display = _build_registry_launch_env(
            target,
            port,
            os.environ,
            project=_project_name_from_cwd() if target.project_prefix else None,
        )

        configure_launch = None
        if target.preflight is not None:
            preflight = target.preflight

            def configure_launch(
                actual_port: int, args: tuple, env: dict[str, str], display: list[str]
            ) -> tuple[tuple, dict[str, str], list[str]]:
                # Runs on the final env: _ensure_proxy may have moved to another
                # port, and the saved-gateway comparison must use that URL.
                # Raising here still tears the proxy down via _launch_tool's
                # cleanup.
                if problem := preflight(env):
                    raise click.ClickException(problem)
                return args, env, display

        _launch_tool(
            binary=tool_bin,
            args=tool_args,
            env=env,
            port=port,
            no_proxy=no_proxy,
            tool_label=target.name.upper(),
            env_vars_display=env_vars_display,
            learn=learn,
            memory=memory,
            agent_type=target.name,
            code_graph=code_graph,
            backend=backend,
            anyllm_provider=anyllm_provider,
            region=region,
            openai_api_url=target.openai_api_url,
            configure_launch=configure_launch,
        )

    _run.__doc__ = target.help_text
    command: Any = _run
    # Same option surface as the hand-written commands these replaced.
    for decorator in (
        click.argument(
            "tool_args",
            nargs=-1,
            type=click.UNPROCESSED,
            metavar=f"[{target.name.upper()}_ARGS]...",
        ),
        click.option("--prepare-only", is_flag=True, hidden=True),
        click.option("--verbose", "-v", is_flag=True, help="Verbose output"),
        click.option("--region", default=None, help="Cloud region for Bedrock/Vertex"),
        click.option("--anyllm-provider", default=None, help="Provider for any-llm backend"),
        click.option(
            "--backend",
            default=None,
            help="API backend: 'anthropic', 'anyllm', 'litellm-vertex', etc.",
        ),
        click.option("--memory", is_flag=True, help="Enable persistent cross-session memory"),
        click.option("--learn", is_flag=True, help="Enable live traffic learning"),
        click.option("--no-proxy", is_flag=True, help="Skip proxy startup (use existing proxy)"),
        click.option(
            "--code-graph",
            is_flag=True,
            help="Enable code graph indexing via codebase-memory-mcp (optional)",
        ),
        proxy_port_option(),
        _retired_context_tool_option,
    ):
        command = decorator(command)
    return click.command(target.name, context_settings={"ignore_unknown_options": True})(command)


for _target in WRAP_TARGETS.values():
    wrap.add_command(_make_registry_command(_target))
