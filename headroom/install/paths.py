"""Path helpers for persistent deployments."""

from __future__ import annotations

import logging
import os
import re
import stat
import sys
from pathlib import Path

import click

from headroom import paths as _paths

logger = logging.getLogger(__name__)

_PROFILE_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# A deployment profile directory holds secrets. `headroom install --env
# KEY=VALUE` is the supported way to give a supervised proxy a provider API key
# — supervisors (launchd, systemd, Task Scheduler, cron) start from a bare
# environment, so nothing else reaches the process — and every such value is
# persisted verbatim, both into `manifest.json` and into the generated runner
# scripts that `export` it before the exec. Those files are therefore written
# owner-only rather than at the process umask (which leaves them world-readable
# at the common 022). The supervisor always runs them as the installing user
# (user scope) or as root (system scope), and neither needs the group/other
# bits, so this is not a functional restriction.
#
# SECURITY.md documents these modes; `tests/test_packaging_extras_and_security_docs.py`
# reads the octal values back out of that document and compares them with what
# an install actually writes, so the policy and the code cannot drift apart.
# Named for what they ARE -- a permission mode -- not for what the files they
# protect contain. The previous SECRET_* spelling read as a credential to
# CodeQL's sensitive-data heuristic, so `logger.warning("... 0o%o", mode)`
# tripped py/clear-text-logging-sensitive-data on a diagnostic that logs a
# permission bitmask and no secret at all.
OWNER_ONLY_FILE_MODE = 0o600
OWNER_ONLY_SCRIPT_MODE = 0o700
OWNER_ONLY_DIR_MODE = 0o700


#: Whether this platform actually enforces POSIX permission bits. On Windows
#: access is governed by ACLs and ``chmod`` only toggles the read-only flag, so
#: it SUCCEEDS without establishing the requested mode — which is why the check
#: below reads the mode back rather than trusting the call not to raise.
POSIX_MODES_ENFORCED = os.name == "posix"


def chmod_owner_only(path: Path, mode: int) -> bool:
    """Narrow ``path`` to an owner-only ``mode``. Returns whether that took.

    This used to swallow every ``OSError`` and return nothing, so a caller had
    no way to tell a restricted file from an unrestricted one and continued as
    if the documented mode had been established. That is the wrong default for
    the two places it matters, because both NARROW A PRE-EXISTING INODE rather
    than create one: a profile directory made before these modes existed is
    0755, and a runner script rewritten through ``O_TRUNC`` keeps whatever mode
    it already had. In both cases this chmod is the only thing standing between
    a provider API key and every local user, and a silent failure left the
    caller asserting a guarantee it did not have.

    The result is verified with ``stat`` instead of inferred from ``chmod`` not
    raising, because on Windows it does not raise and does not work either.

    Returns ``True`` only when the mode is now exactly ``mode``. A caller
    holding secret-bearing content must act on ``False``; see
    :func:`headroom.install.supervisors._write_private_text`, which refuses to
    leave the file behind.
    """
    try:
        path.chmod(mode)
        actual = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        logger.warning(
            "Could not restrict %s to mode 0o%o (%s); it may be readable by other local users.",
            path,
            mode,
            exc,
        )
        return False
    if actual != mode:
        # Expected on Windows, where the bits are advisory -- noise there, a
        # real finding on POSIX.
        logger.log(
            logging.WARNING if POSIX_MODES_ENFORCED else logging.DEBUG,
            "%s is mode 0o%o after asking for 0o%o; this platform does not "
            "enforce POSIX permission bits, so the file's protection comes "
            "from its directory and the system ACLs instead.",
            path,
            actual,
            mode,
        )
        return False
    return True


def validate_profile_name(profile: str) -> str:
    """Validate and normalize a deployment profile name.

    A trailing dot is accepted here so a deployment created before
    :func:`validate_new_profile_name` existed can still be loaded, restarted and
    removed (its runner scripts and supervisor entries pass that exact name).
    """

    if not _PROFILE_RE.fullmatch(profile) or not profile.strip("."):
        raise click.ClickException(f"Invalid profile name '{profile}'")
    return profile


def validate_new_profile_name(profile: str) -> str:
    """Validate a name for a profile about to be CREATED.

    Windows drops a trailing dot from a path component, so "demo." would address
    the directory of "demo" and overwrite its manifest.
    """

    validate_profile_name(profile)
    if profile.endswith("."):
        raise click.ClickException(f"Invalid profile name '{profile}': must not end with a dot")
    return profile


def deploy_root() -> Path:
    """Return the root directory for deployment state."""

    return _paths.deploy_root()


def profile_root(profile: str) -> Path:
    """Return the directory for a named deployment profile."""

    return deploy_root() / validate_profile_name(profile)


def manifest_path(profile: str) -> Path:
    """Return the manifest path for a named profile."""

    return profile_root(profile) / "manifest.json"


def recovery_manifest_path(profile: str) -> Path:
    """Return the inactive recovery snapshot path for a named profile."""

    validated = validate_profile_name(profile)
    return deploy_root() / f"{validated}.recovery.json"


def log_path(profile: str) -> Path:
    """Return the log path used by persistent runner scripts."""

    return profile_root(profile) / "runner.log"


def pid_path(profile: str) -> Path:
    """Return the pid file for the raw runtime process."""

    return profile_root(profile) / "runner.pid"


def unix_run_script_path(profile: str) -> Path:
    """Return the foreground runner shell script path."""

    return profile_root(profile) / "run-headroom.sh"


def unix_ensure_script_path(profile: str) -> Path:
    """Return the watchdog shell script path."""

    return profile_root(profile) / "ensure-headroom.sh"


def windows_run_script_path(profile: str) -> Path:
    """Return the foreground runner PowerShell script path."""

    return profile_root(profile) / "run-headroom.ps1"


def windows_run_cmd_path(profile: str) -> Path:
    """Return the foreground runner CMD shim path."""

    return profile_root(profile) / "run-headroom.cmd"


def windows_ensure_script_path(profile: str) -> Path:
    """Return the watchdog PowerShell script path."""

    return profile_root(profile) / "ensure-headroom.ps1"


def windows_ensure_cmd_path(profile: str) -> Path:
    """Return the watchdog CMD shim path."""

    return profile_root(profile) / "ensure-headroom.cmd"


def unix_user_env_targets() -> list[Path]:
    """Return user shell files that can carry the persistent env block."""

    home = Path.home()
    return [home / ".bashrc", home / ".zshrc", home / ".profile"]


def unix_system_env_targets() -> list[Path]:
    """Return system shell files that can carry the persistent env block."""

    if sys.platform == "darwin":
        return [Path("/etc/profile"), Path("/etc/zprofile"), Path("/etc/bashrc")]
    return [Path("/etc/profile.d/headroom.sh")]


def claude_settings_path() -> Path:
    """Return the Claude user settings path, honoring ``CLAUDE_CONFIG_DIR``.

    Claude Code reads ``settings.json`` from ``CLAUDE_CONFIG_DIR`` when it is
    set (falling back to ``~/.claude``); Headroom must write and inspect the
    same file or the routing silently never applies.
    """

    configured = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    base = Path(configured).expanduser() if configured else Path.home() / ".claude"
    # Absolute: the provider installer records this path for a later cleanup that may
    # run from another directory.
    # Path.absolute() keeps ".."; abspath() would fold it before a symlink is followed.
    return base.absolute() / "settings.json"


def codex_home_dir() -> Path:
    """Return Codex's user config directory, honoring ``CODEX_HOME``.

    Codex itself resolves its home from ``CODEX_HOME`` (falling back to
    ``~/.codex``); every Headroom reader and writer of Codex state must agree
    with it, or ``doctor`` inspects one file while ``wrap``/``init`` write
    another.
    """

    configured = os.environ.get("CODEX_HOME", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".codex"


def codex_config_path() -> Path:
    """Return the user-level Codex config path (``$CODEX_HOME/config.toml``)."""

    return codex_home_dir() / "config.toml"


def codex_hooks_path() -> Path:
    """Return the user-level Codex hooks file (``$CODEX_HOME/hooks.json``)."""

    return codex_home_dir() / "hooks.json"


def codex_project_config_path(cwd: Path | None = None) -> Path:
    """Return the project-scoped Codex config (``<cwd>/.codex/config.toml``).

    Codex layers a trusted project's ``.codex/config.toml`` over the user
    config, and ``headroom init codex`` (without ``-g``) writes there.
    """

    return (cwd or Path.cwd()) / ".codex" / "config.toml"


def openclaw_config_path() -> Path:
    """Return the OpenClaw config path."""

    return Path.home() / ".openclaw" / "openclaw.json"


def opencode_config_path() -> Path:
    """Return the OpenCode config path.

    Resolves ``~/.config/opencode/opencode.json`` when ``OPENCODE_CONFIG``
    is unset; otherwise the value of that environment variable. Honors
    ``OPENCODE_HOME`` for the base directory, and checks for
    ``opencode.jsonc`` as well.
    """

    env_path = os.environ.get("OPENCODE_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser()
    home_path = os.environ.get("OPENCODE_HOME", "").strip()
    base_dir = Path(home_path).expanduser() if home_path else Path.home() / ".config" / "opencode"
    jsonc_path = base_dir / "opencode.jsonc"

    if jsonc_path.exists():
        return jsonc_path

    return base_dir / "opencode.json"


def zcode_config_dir() -> Path:
    """Return the ZCode user configuration directory."""

    return Path.home() / ".zcode"
