"""Canonical filesystem contract for Headroom.

This module defines the single source of truth for where Headroom reads and
writes files. It introduces two canonical roots:

* ``HEADROOM_CONFIG_DIR`` -- read-mostly configuration (defaults to
  ``~/.headroom/config``). Holds model catalogs, plugin settings, and other
  configuration that users or admins edit.
* ``HEADROOM_WORKSPACE_DIR`` -- read-write state (defaults to ``~/.headroom``).
  Holds runtime caches, telemetry outputs, logs, savings history, memory
  databases, and anything else that the running proxy/CLI writes to.

Precedence for every per-resource helper is::

    explicit argument > per-resource env var > derived from canonical root >
    default

Adding the canonical root env vars is strictly additive: every existing
per-resource override (``HEADROOM_SAVINGS_PATH``, ``HEADROOM_TOIN_PATH``,
``HEADROOM_SUBSCRIPTION_STATE_PATH``, ``HEADROOM_MODEL_LIMITS``, ...)
continues to take precedence with identical semantics.

Implementation notes:

* Helpers return ``Path`` (never ``str``). Callers that need a string cast
  at the callsite.
* Helpers are pure -- they never call ``mkdir``. Use the ``ensure_*``
  variants when the caller needs the directory to exist.
* No caching. Every call re-reads the environment so that ``monkeypatch``
  in tests works without extra hoops.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

# ---------------------------------------------------------------------------
# Canonical env var names
# ---------------------------------------------------------------------------

HEADROOM_CONFIG_DIR_ENV = "HEADROOM_CONFIG_DIR"
HEADROOM_WORKSPACE_DIR_ENV = "HEADROOM_WORKSPACE_DIR"

# ---------------------------------------------------------------------------
# Legacy per-resource env vars (kept for backward compatibility)
# ---------------------------------------------------------------------------

HEADROOM_SAVINGS_PATH_ENV = "HEADROOM_SAVINGS_PATH"
HEADROOM_SAVINGS_EVENTS_PATH_ENV = "HEADROOM_SAVINGS_EVENTS_PATH"
HEADROOM_TOIN_PATH_ENV = "HEADROOM_TOIN_PATH"
HEADROOM_SUBSCRIPTION_STATE_PATH_ENV = "HEADROOM_SUBSCRIPTION_STATE_PATH"
HEADROOM_SETTINGS_PATH_ENV = "HEADROOM_SETTINGS_PATH"

# ---------------------------------------------------------------------------
# Default sub-path fragments
# ---------------------------------------------------------------------------

_WORKSPACE_DIR_DEFAULT = ".headroom"
_CONFIG_DIR_DEFAULT_SUFFIX = "config"

# Resource file/sub-dir names (kept here so nothing else has to hardcode them)
_SAVINGS_FILE = "proxy_savings.json"
_SETTINGS_FILE = "settings.json"
_TOIN_FILE = "toin.json"
_MODELS_FILE = "models.json"
_SUBSCRIPTION_FILE = "subscription_state.json"
_MEMORY_DB_FILE = "memory.db"
_MEMORIES_DIR = "memories"
_LICENSE_CACHE_FILE = "license_cache.json"
_SESSION_STATS_FILE = "session_stats.jsonl"
_SAVINGS_EVENTS_FILE = "savings_events.jsonl"
_SYNC_STATE_FILE = "sync_state.json"
_BRIDGE_STATE_FILE = "bridge_state.json"
_LOGS_DIR = "logs"
# Legacy shared runtime-log filename. Kept only as the readers' backward-compat
# fallback; live proxies now write per-port files (see ``proxy_log_path``).
_PROXY_LOG_FILE = "proxy.log"
_PROXY_STDIO_LOG_FILE = "proxy-stdio.log"
_DEBUG_400_DIR = "debug_400"
_CODEX_WIRE_DEBUG_DIR = "codex_wire"
_BIN_DIR = "bin"
_PROXY_CLIENTS_DIR = "clients"
_DEPLOY_DIR = "deploy"
_PLUGINS_DIR = "plugins"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _env(name: str) -> str:
    """Return a trimmed environment value, or ``""`` when unset/blank."""

    return os.environ.get(name, "").strip()


# ---------------------------------------------------------------------------
# Process-wide stateless flag
# ---------------------------------------------------------------------------
# Stateless mode forbids writes to the workspace. Many persisters are
# module-level singletons reached without a config object, so the proxy records
# the mode here once at startup and writers consult ``process_is_stateless()``.

_PROCESS_STATELESS: bool = False


def set_process_stateless(value: bool) -> None:
    """Record process-wide stateless mode (set once at proxy startup)."""

    global _PROCESS_STATELESS
    _PROCESS_STATELESS = bool(value)


# Ordered from most to least retained; the strictest level is last.
STATE_LEVELS = ("full", "no_content", "none")

# One-time deprecation/conflict notices for deprecated env var aliases, so
# repeated hot-path checks do not spam logs.
_DEPRECATION_NOTICED: set[str] = set()


def _reset_deprecation_notices() -> None:
    """Forget which env-var deprecation notices were logged. For tests."""

    _DEPRECATION_NOTICED.clear()


def _preset_set_vars(environ: Mapping[str, str]) -> set[str]:
    return {v for v in (environ.get("_HEADROOM_PRESET_SET") or "").split(",") if v}


def _warn_once(key: str, message: str, *args: object) -> None:
    if key in _DEPRECATION_NOTICED:
        return
    _DEPRECATION_NOTICED.add(key)
    import logging

    logging.getLogger(__name__).warning(message, *args)


def state_level(environ: Mapping[str, str] | None = None) -> str:
    """How much customer content the process may keep: ``HEADROOM_STATE``.

    ``full`` (default) keeps session and cache memory between requests.
    ``no_content`` keeps content only in short-lived process memory (session
    trackers, compression caches, CCR): never on disk, in shared stores or in
    logs, and implies stateless.
    ``none`` keeps no prompt, compressed text or response beyond the request
    that carried it, and implies stateless (no workspace writes).

    ``HEADROOM_STATELESS`` is a deprecated alias: ``HEADROOM_STATELESS=1`` (or
    ``true``/``yes``/``on``) is read as ``HEADROOM_STATE=no_content`` when
    ``HEADROOM_STATE`` is unset.
    """

    from headroom.exceptions import ConfigurationError

    env = os.environ if environ is None else environ
    raw_state = (env.get("HEADROOM_STATE") or "").strip().lower()
    raw_stateless = (env.get("HEADROOM_STATELESS") or "").strip()
    preset_set = _preset_set_vars(env)

    if raw_state:
        if raw_state not in STATE_LEVELS:
            raise ConfigurationError(
                f"HEADROOM_STATE={raw_state!r} is not a state level; "
                f"use one of {', '.join(STATE_LEVELS)}."
            )
        if (
            raw_stateless
            and "HEADROOM_STATELESS" not in preset_set
            and (env.get("_HEADROOM_CLI_STATELESS") or "").strip() != "1"
        ):
            legacy_stateless = stateless_env_enabled(raw_stateless)
            canonical_stateless = raw_state != "full"
            if legacy_stateless != canonical_stateless:
                _warn_once(
                    f"state_conflict:{raw_state}:{raw_stateless.lower()}",
                    "event=state_env_conflict using=HEADROOM_STATE=%s "
                    "ignored=HEADROOM_STATELESS=%s "
                    "hint=unset_HEADROOM_STATELESS_it_is_deprecated",
                    raw_state,
                    raw_stateless,
                )
        return raw_state

    if raw_stateless:
        # Flag-only ``headroom proxy --stateless`` exports HEADROOM_STATELESS=1
        # so child processes skip workspace writes, without opting into the
        # stricter HEADROOM_STATE=no_content retention guards.
        if env.get("_HEADROOM_CLI_STATELESS") == "1" and stateless_env_enabled(raw_stateless):
            return "full"
        if stateless_env_enabled(raw_stateless):
            if "HEADROOM_STATELESS" not in preset_set:
                _warn_once(
                    "HEADROOM_STATELESS:on",
                    "event=state_env_deprecated variable=HEADROOM_STATELESS "
                    "replacement=HEADROOM_STATE=no_content "
                    "hint=use_HEADROOM_STATE_no_content_instead",
                )
            return "no_content"
        if "HEADROOM_STATELESS" not in preset_set:
            _warn_once(
                "HEADROOM_STATELESS:off",
                "event=state_env_deprecated variable=HEADROOM_STATELESS "
                "replacement=HEADROOM_STATE=full "
                "hint=use_HEADROOM_STATE_full_instead",
            )
        return "full"

    return "full"


def retains_content() -> bool:
    """Whether customer content may outlive the request that carried it.

    Every in-memory or shared store that keeps prompt text, compressed text or
    responses across requests in process memory consults this; ``False`` only in
    ``HEADROOM_STATE=none``. Disk is governed by :func:`process_is_stateless`.
    """

    # Never raises on the hot path: an unknown value keeps nothing, so a typo
    # fails closed. ``state_level()`` reports bad values at startup.
    return _env("HEADROOM_STATE").lower() in ("", "full", "no_content")


def logs_content() -> bool:
    """Whether upstream text (error bodies) may appear in logs.

    Only at ``HEADROOM_STATE=full``; an unknown value fails closed.
    ``HEADROOM_STATELESS=1`` (deprecated alias for ``HEADROOM_STATE=no_content``)
    also withholds content from logs when ``HEADROOM_STATE`` is unset.
    """

    raw_state = _env("HEADROOM_STATE").lower()
    if raw_state:
        return raw_state == "full"
    if _env("_HEADROOM_CLI_STATELESS") == "1":
        return True
    return not stateless_env_enabled(os.environ.get("HEADROOM_STATELESS"))


def process_is_stateless() -> bool:
    """True when the process must not write to the workspace.

    True if ``set_process_stateless(True)`` was called, the ``HEADROOM_STATELESS``
    environment variable is set, or ``HEADROOM_STATE`` is anything but ``full``,
    so non-proxy entrypoints honor it too.
    """

    return _PROCESS_STATELESS or environ_is_stateless(os.environ)


def environ_is_stateless(environ: Mapping[str, str]) -> bool:
    """Whether *environ* turns stateless mode on: the explicit ``--stateless``
    CLI flag (``_HEADROOM_CLI_STATELESS=1`` with ``HEADROOM_STATELESS=1``),
    any ``HEADROOM_STATE`` other than ``full``, or the deprecated
    ``HEADROOM_STATELESS`` alias when ``HEADROOM_STATE`` is unset. Lets a
    preset check judge settings before they are exported, as startup will."""
    if (environ.get("_HEADROOM_CLI_STATELESS") or "").strip() == "1" and stateless_env_enabled(
        environ.get("HEADROOM_STATELESS")
    ):
        return True
    raw_state = environ.get("HEADROOM_STATE", "").strip().lower()
    if raw_state:
        return raw_state != "full"
    return stateless_env_enabled(environ.get("HEADROOM_STATELESS"))


def stateless_env_enabled(value: str | None) -> bool:
    """Whether a ``HEADROOM_STATELESS`` value turns stateless mode on.

    The one parser for that variable, so the CLI, presets and persisters agree.
    """
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


# Purposes for which a "skipped because stateless" notice has already been
# logged, so a busy proxy says it once per persister, not once per turn.
_PERSISTENCE_NOTICED: set[str] = set()


def persistence_allowed(purpose: str) -> bool:
    """Whether a runtime persister may write *purpose* to the workspace now.

    This is the one predicate every on-disk store consults before it creates or
    writes a file under the workspace: the CCR retrieval store, the licence
    cache, MCP session stats, the savings ledger, subscription state, memory
    sync state, the update-check cache. Returns ``False`` in stateless mode
    (``--stateless`` or ``HEADROOM_STATELESS``), in which case the caller keeps
    its in-memory state and skips the write. The first refusal for each
    *purpose* is logged at INFO so an operator can see what stateless mode
    turned off; later refusals are silent.

    Use this rather than checking :func:`process_is_stateless` inline so the
    stateless guarantee ("writes nothing to the workspace") is enforced in one
    place and its coverage can be read off the call sites.
    """

    if not process_is_stateless():
        return True
    if purpose not in _PERSISTENCE_NOTICED:
        _PERSISTENCE_NOTICED.add(purpose)
        import logging

        logging.getLogger(__name__).info(
            "Stateless mode: not persisting %s to disk (kept in memory only).", purpose
        )
    return False


def _reset_persistence_notices() -> None:
    """Forget which stateless notices were logged. For tests."""

    _PERSISTENCE_NOTICED.clear()


def _resolve(explicit: str | os.PathLike[str] | None, env_var: str, derived: Path) -> Path:
    """Apply the standard precedence: explicit > env > derived.

    ``explicit`` and the env-var value are both passed through ``expanduser()``
    so that callers can pass ``"~/foo/bar"`` and have it resolve naturally.
    """

    if explicit is not None and str(explicit) != "":
        return Path(explicit).expanduser()
    env_value = _env(env_var)
    if env_value:
        return Path(env_value).expanduser()
    return derived


# ---------------------------------------------------------------------------
# Canonical roots
# ---------------------------------------------------------------------------


def workspace_dir() -> Path:
    """Return the workspace (read-write state) root directory.

    Resolution order:

    1. ``$HEADROOM_WORKSPACE_DIR`` (trimmed, tilde-expanded) if set.
    2. ``~/.headroom`` otherwise.
    """

    env_value = _env(HEADROOM_WORKSPACE_DIR_ENV)
    if env_value:
        return Path(env_value).expanduser()
    return Path.home() / _WORKSPACE_DIR_DEFAULT


def config_dir() -> Path:
    """Return the config (read-mostly) root directory.

    Resolution order:

    1. ``$HEADROOM_CONFIG_DIR`` (trimmed, tilde-expanded) if set.
    2. ``$HEADROOM_WORKSPACE_DIR/config`` when the workspace env var is set
       so that a single override relocates both roots coherently.
    3. ``~/.headroom/config`` otherwise.
    """

    env_value = _env(HEADROOM_CONFIG_DIR_ENV)
    if env_value:
        return Path(env_value).expanduser()
    workspace_env = _env(HEADROOM_WORKSPACE_DIR_ENV)
    if workspace_env:
        return Path(workspace_env).expanduser() / _CONFIG_DIR_DEFAULT_SUFFIX
    return Path.home() / _WORKSPACE_DIR_DEFAULT / _CONFIG_DIR_DEFAULT_SUFFIX


def ensure_workspace_dir() -> Path:
    """Return :func:`workspace_dir`, creating it if it does not yet exist."""

    path = workspace_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_config_dir() -> Path:
    """Return :func:`config_dir`, creating it if it does not yet exist."""

    path = config_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Per-resource helpers -- workspace bucket
# ---------------------------------------------------------------------------


def savings_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return the path for the proxy savings JSON ledger."""

    return _resolve(
        explicit,
        HEADROOM_SAVINGS_PATH_ENV,
        workspace_dir() / _SAVINGS_FILE,
    )


def settings_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return the path for the dashboard-managed settings JSON file."""

    return _resolve(
        explicit,
        HEADROOM_SETTINGS_PATH_ENV,
        workspace_dir() / _SETTINGS_FILE,
    )


def toin_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return the path for the TOIN telemetry JSON file.

    TOIN is classified as workspace state because it is actively written by
    the running proxy (it's a compression feedback loop). The default stays
    ``~/.headroom/toin.json`` to preserve byte-for-byte backward compat.

    This is the *configured* path, not the file the current release writes.
    ``FileSystemTOINBackend`` appends the layout version (``toin.v3.json``)
    and keeps this path read-only as the pre-upgrade store, so a rolled-back
    release still reads its own layout. Read the versioned write path from
    the backend (``backend.path``) rather than re-deriving it here.
    """

    return _resolve(
        explicit,
        HEADROOM_TOIN_PATH_ENV,
        workspace_dir() / _TOIN_FILE,
    )


def subscription_state_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return the path for the subscription tracker state JSON."""

    return _resolve(
        explicit,
        HEADROOM_SUBSCRIPTION_STATE_PATH_ENV,
        workspace_dir() / _SUBSCRIPTION_FILE,
    )


def memory_db_path() -> Path:
    """Return the default memory SQLite path."""

    return workspace_dir() / _MEMORY_DB_FILE


def native_memory_dir() -> Path:
    """Return the default native-memory directory."""

    return workspace_dir() / _MEMORIES_DIR


def license_cache_path() -> Path:
    """Return the path for the cached license envelope."""

    return workspace_dir() / _LICENSE_CACHE_FILE


def session_stats_path() -> Path:
    """Return the path for the per-session stats JSONL file."""

    return workspace_dir() / _SESSION_STATS_FILE


def savings_events_path(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Return the path for the durable append-only savings event ledger.

    Unlike :func:`session_stats_path` (pruned to a short rolling window), this
    file accrues one line per compression across proxy restarts and concurrent
    MCP processes, and is the source of truth for ``headroom savings``.
    """

    return _resolve(
        explicit,
        HEADROOM_SAVINGS_EVENTS_PATH_ENV,
        workspace_dir() / _SAVINGS_EVENTS_FILE,
    )


def sync_state_path() -> Path:
    """Return the path for memory sync state."""

    return workspace_dir() / _SYNC_STATE_FILE


def bridge_state_path() -> Path:
    """Return the path for the memory bridge state."""

    return workspace_dir() / _BRIDGE_STATE_FILE


def log_dir() -> Path:
    """Return the directory for Headroom log files."""

    return workspace_dir() / _LOGS_DIR


def proxy_log_path(port: int | None = None, *, process_id: int | None = None) -> Path:
    """Return the path for the proxy runtime log file.

    Multi-worker processes pass both values and write
    ``proxy-<port>-<pid>.log``. Omitting *process_id* returns the standard
    per-port name; omitting *port* returns the legacy shared name. Readers
    honor all three.
    """

    if port is None:
        name = _PROXY_LOG_FILE
    elif process_id is None:
        name = f"proxy-{port}.log"
    else:
        name = f"proxy-{port}-{process_id}.log"
    return log_dir() / name


def proxy_stdio_log_path(port: int | None = None) -> Path:
    """Return the path for the proxy stdout/stderr capture file.

    Per-port for the same reason as :func:`proxy_log_path`; the legacy
    ``proxy-stdio.log`` name is used when *port* is omitted.
    """

    name = f"proxy-stdio-{port}.log" if port is not None else _PROXY_STDIO_LOG_FILE
    return log_dir() / name


def debug_400_dir() -> Path:
    """Return the directory used to stash HTTP 400 debug payloads."""

    return log_dir() / _DEBUG_400_DIR


def codex_wire_debug_dir() -> Path:
    """Return the directory used for opt-in Codex wire debug captures."""

    return log_dir() / _CODEX_WIRE_DEBUG_DIR


def bin_dir() -> Path:
    """Return the directory where Headroom ships vendored binaries."""

    return workspace_dir() / _BIN_DIR


def proxy_clients_dir(port: int) -> Path:
    """Per-port dir of live wrap-client markers (one file per client PID)."""

    return workspace_dir() / _PROXY_CLIENTS_DIR / str(port)


def deploy_root() -> Path:
    """Return the root directory for persistent deployment profiles."""

    return workspace_dir() / _DEPLOY_DIR


def beacon_lock_path(port: int) -> Path:
    """Return the per-port proxy beacon lock file path."""

    return workspace_dir() / f".beacon_lock_{int(port)}"


def proxy_start_lock_path(port: int) -> Path:
    """Return the per-port lock used to serialize wrap proxy startup."""

    return workspace_dir() / f".proxy_start_{int(port)}.lock"


# ---------------------------------------------------------------------------
# Per-resource helpers -- config bucket
# ---------------------------------------------------------------------------


def models_config_path() -> Path:
    """Return the default path for the models catalog JSON.

    Note: the ``HEADROOM_MODEL_LIMITS`` env var is a *content* override
    (it can hold either a JSON string or a filesystem path) and is handled
    by the provider layer. This helper only returns the default file
    location and deliberately ignores ``HEADROOM_MODEL_LIMITS``.
    """

    return config_dir() / _MODELS_FILE


# ---------------------------------------------------------------------------
# Plugin-author entry points
# ---------------------------------------------------------------------------


def _validate_plugin_name(plugin_name: str) -> None:
    """Reject plugin names that would escape the ``plugins/`` sandbox.

    Path separators (``/``, ``\\``) are rejected so a name cannot address a
    subdirectory. ``.`` and ``..`` are rejected because ``plugins / ".."``
    resolves to the plugins-parent (i.e. the whole config/workspace root),
    handing a plugin read/write access to every other plugin's state and the
    workspace's savings ledger, memory DB, license cache, and logs. NUL is
    rejected because it terminates paths on POSIX APIs.
    """

    if (
        not plugin_name
        or plugin_name in {".", ".."}
        or "/" in plugin_name
        or "\\" in plugin_name
        or "\x00" in plugin_name
    ):
        raise ValueError(f"invalid plugin name: {plugin_name!r}")


def plugin_config_dir(plugin_name: str) -> Path:
    """Return the config directory for a named plugin."""

    _validate_plugin_name(plugin_name)
    return config_dir() / _PLUGINS_DIR / plugin_name


def plugin_workspace_dir(plugin_name: str) -> Path:
    """Return the workspace directory for a named plugin."""

    _validate_plugin_name(plugin_name)
    return workspace_dir() / _PLUGINS_DIR / plugin_name


__all__ = [
    "HEADROOM_CONFIG_DIR_ENV",
    "HEADROOM_WORKSPACE_DIR_ENV",
    "HEADROOM_SAVINGS_PATH_ENV",
    "HEADROOM_SAVINGS_EVENTS_PATH_ENV",
    "HEADROOM_TOIN_PATH_ENV",
    "HEADROOM_SUBSCRIPTION_STATE_PATH_ENV",
    "HEADROOM_SETTINGS_PATH_ENV",
    "set_process_stateless",
    "process_is_stateless",
    "persistence_allowed",
    "config_dir",
    "workspace_dir",
    "ensure_config_dir",
    "ensure_workspace_dir",
    "savings_path",
    "toin_path",
    "subscription_state_path",
    "memory_db_path",
    "native_memory_dir",
    "license_cache_path",
    "session_stats_path",
    "savings_events_path",
    "settings_path",
    "sync_state_path",
    "bridge_state_path",
    "log_dir",
    "proxy_log_path",
    "proxy_stdio_log_path",
    "debug_400_dir",
    "codex_wire_debug_dir",
    "bin_dir",
    "proxy_clients_dir",
    "deploy_root",
    "beacon_lock_path",
    "proxy_start_lock_path",
    "models_config_path",
    "plugin_config_dir",
    "plugin_workspace_dir",
]
