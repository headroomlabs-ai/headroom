"""`headroom update` — self-update across the supported install methods.

Detects how Headroom was installed and runs the matching upgrade command, or
refuses with clear guidance when in-tool self-update isn't appropriate (git
checkout, editable install, Docker image, Nix store, system package manager).

The upgrade always runs through ``sys.executable -P -m pip`` for the pip path
so it can never touch a different interpreter than the one actually running
Headroom, and the working directory is never on ``sys.path``.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import click

from headroom._subprocess import python_child_env
from headroom._subprocess import run as _subprocess_run
from headroom.binaries import which_outside_cwd
from headroom.install.runtime import (
    capture_persistent_docker_env,
    pull_persistent_docker_image,
    runtime_ownership,
    runtime_status,
)
from headroom.install.state import list_manifests
from headroom.update_check import (
    PACKAGE_NAME,
    fetch_latest_version,
    installed_version,
    write_cache,
)

from .main import main


@dataclass(frozen=True)
class InstallMethod:
    """How Headroom is installed and how (or whether) to upgrade it."""

    kind: str
    can_self_update: bool
    argv: list[str] | None = None
    guidance: str | None = None


def _is_source_checkout() -> bool:
    try:
        from headroom._version import _source_root

        return _source_root() is not None
    except Exception:
        return False


def _is_editable_install() -> bool:
    """Detect a PEP 660 editable install via its ``direct_url.json``."""
    try:
        from importlib.metadata import distribution

        raw = distribution(PACKAGE_NAME).read_text("direct_url.json")
        if not raw:
            return False
        data = json.loads(raw)
        dir_info = data.get("dir_info")
        return bool(isinstance(dir_info, dict) and dir_info.get("editable"))
    except Exception:
        return False


def _in_docker() -> bool:
    try:
        from pathlib import Path

        return Path("/.dockerenv").exists() or bool(
            os.environ.get("HEADROOM_IN_DOCKER", "").strip()
        )
    except Exception:
        return False


def _in_virtualenv() -> bool:
    """True inside a venv/virtualenv or a conda environment."""
    if getattr(sys, "prefix", "") != getattr(sys, "base_prefix", ""):
        return True
    # Conda envs often share prefix==base_prefix for `base`; pip -U is still safe
    # inside any conda env, so treat an active CONDA_PREFIX as an environment.
    return bool(os.environ.get("CONDA_PREFIX", "").strip())


def _norm(path: str | os.PathLike[str] | None) -> str:
    """Resolve + lowercase a path for cross-platform substring matching."""
    if not path:
        return ""
    try:
        from pathlib import Path

        return str(Path(path).resolve()).replace("\\", "/").lower()
    except Exception:
        return str(path).replace("\\", "/").lower()


def _package_location() -> str | None:
    """Normalized base directory the headroom-ai distribution is installed in."""
    try:
        from importlib.metadata import distribution

        return _norm(str(distribution(PACKAGE_NAME).locate_file("")))
    except Exception:
        return None


def _is_nix_store_install(location: str | None) -> bool:
    """True when the distribution itself lives in the Nix store.

    Only the package location counts: a pipx, uv or plain venv created with a
    Nix-provided interpreter also has ``sys.executable`` in the store, but its
    site-packages are writable and pip works there.
    """
    return bool(location) and str(location).startswith("/nix/store/")


def _user_site() -> str | None:
    try:
        import site

        return _norm(site.getusersitepackages())
    except Exception:
        return None


def _is_user_site_install(location: str | None) -> bool:
    user = _user_site()
    if not user or not location:
        return False
    # Path-segment containment so "/.../site" never matches "/.../site-packages".
    return location == user or location.startswith(user.rstrip("/") + "/")


def _format_cmd(argv: list[str]) -> str:
    """Render argv as a copy-pasteable shell string (handles spaces in paths)."""
    if sys.platform.startswith("win"):
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def _windows_pip_update_needs_handoff(method: InstallMethod) -> bool:
    return sys.platform.startswith("win") and method.kind in {"pip", "pip-user"}


# After pip replaces the CLI, refresh every managed Docker deployment (pulling
# stopped ones too) in the new version's code, and only if pip succeeded.
_WINDOWS_DOCKER_REFRESH_CODE = (
    "from headroom.cli.update import _update_docker_deployments; "
    "_update_docker_deployments(check_only=False, assume_yes=True, confirmed=True)"
)


def _build_windows_handoff_argv(argv: list[str]) -> list[str]:
    # Refresh Docker deployments in the handoff child only: doing it in the
    # parent would keep headroom.exe alive while pip tries to replace it.
    helper = (
        "import os,subprocess,sys,time; time.sleep(1); "
        "rc=subprocess.run([sys.executable,*sys.argv[1:]], check=False).returncode; "
        "refresh=os.environ.get('HEADROOM_HANDOFF_DOCKER_REFRESH')=='1'; "
        "rc==0 and refresh and subprocess.run([sys.executable,'-P','-c',"
        f"{_WINDOWS_DOCKER_REFRESH_CODE!r}], check=False); "
        "raise SystemExit(rc)"
    )
    return [sys.executable, "-P", "-c", helper, *argv[1:]]


def _resolve_command_argv(argv: list[str]) -> list[str]:
    """Make a bare ``argv[0]`` absolute outside the cwd; refuse a relative hit."""
    if not argv:
        return argv
    first = argv[0]
    if os.path.isabs(first) or PureWindowsPath(first).is_absolute():
        return argv
    if first == sys.executable and ("/" in first or "\\" in first):
        return [os.path.abspath(first), *argv[1:]]
    if "/" in first or "\\" in first:
        if os.path.exists(first):
            return [os.path.abspath(first), *argv[1:]]
        raise FileNotFoundError(first)
    found = which_outside_cwd(first)
    if found is None:
        raise FileNotFoundError(first)
    return [str(found), *argv[1:]]


def _is_externally_managed() -> bool:
    """Detect a PEP 668 ``EXTERNALLY-MANAGED`` marker (Homebrew, Debian, etc.)."""
    try:
        import sysconfig
        from pathlib import Path

        for key in ("stdlib", "platstdlib", "purelib"):
            base = sysconfig.get_path(key)
            if base and Path(base, "EXTERNALLY-MANAGED").exists():
                return True
    except Exception:
        return False
    return False


def _spec(extras: str | None) -> str:
    extras = (extras or "").strip().strip("[]")
    return f"{PACKAGE_NAME}[{extras}]" if extras else PACKAGE_NAME


def _managed_env_guidance() -> str:
    if sys.platform == "darwin":
        hint = "`brew upgrade headroom-ai` (if installed via Homebrew), or reinstall with pipx"
    elif sys.platform.startswith("win"):
        hint = "reinstall with pipx (`pipx install headroom-ai`) or use a virtualenv"
    else:
        hint = "use your distro package manager, or reinstall with pipx / a virtualenv"
    return (
        "Headroom is installed in an externally-managed system Python (PEP 668). "
        f"Don't pip into it — {hint}."
    )


def _find_core_pyd() -> Path | None:
    """Locate the _core.pyd file inside the headroom site-packages directory."""
    try:
        import headroom

        headroom_path = Path(headroom.__file__).parent
        core_pyd = headroom_path / "_core.pyd"
        return core_pyd if core_pyd.exists() else None
    except Exception:
        return None


def _is_pyd_locked(pyd_path: Path) -> bool:
    """Verify whether the .pyd file is locked on Windows by attempting to open it in r+b mode."""
    try:
        with open(pyd_path, "r+b") as f:
            f.close()
        return False
    except (PermissionError, OSError):
        return True


def _make_backup(pyd_path: Path) -> Path:
    """Create a backup of the .pyd file as .pyd.bak."""
    backup_path = pyd_path.with_suffix(pyd_path.suffix + ".bak")
    shutil.copy2(pyd_path, backup_path)
    return backup_path


def _restore_backup(pyd_path: Path, backup_path: Path) -> None:
    """Restore the .pyd file atomically by replacing the original with the backup."""
    os.replace(backup_path, pyd_path)


def _test_core_integrity() -> bool:
    """Test if headroom._core can be imported successfully.

    ``-P`` and the filtered env keep the working directory and ``PYTHONPATH``
    off ``sys.path``, so a repo-planted ``headroom/_core.py`` cannot stand in
    for the installed extension module.
    """
    try:
        result = _subprocess_run(
            [sys.executable, "-P", "-c", "from headroom._core import hello"],
            capture_output=True,
            text=True,
            timeout=10,
            env=python_child_env(strict_pythonpath=True),
        )
        return result.returncode == 0
    except Exception:
        return False


def _installed_version_after_upgrade() -> str | None:
    """Read the installed headroom-ai version from a fresh interpreter.

    A package manager can exit 0 without upgrading (a pip pin or constraint
    keeps the old release), so the exit code alone does not prove the upgrade
    landed (#4253). A new process sees the distribution metadata as it is on
    disk now, not as this process cached it at import. ``-P`` keeps the
    working directory off ``sys.path``, and dropping ``PYTHONPATH`` from the
    child's environment keeps entries such as ``PYTHONPATH=.`` off it too, so
    distribution metadata lying there cannot stand in for the installed one.
    Only ``PYTHONPATH`` is removed (not ``-E``/``-I``), so user-site installs
    and ``PYTHONUSERBASE`` still resolve as they do for the upgrade itself.

    Returns None when the version cannot be read.
    """
    probe = f"from importlib.metadata import version; print(version({PACKAGE_NAME!r}))"
    try:
        result = _subprocess_run(
            [sys.executable, "-P", "-c", probe],
            capture_output=True,
            text=True,
            timeout=30,
            env=python_child_env(strict_pythonpath=True),
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    version = (result.stdout or "").strip()
    return version or None


def safe_update(argv: list[str]) -> int:
    """Execute update with protection against .pyd corruption on Windows.

    Detects if _core.pyd is locked (indicating that headroom proxy is running),
    makes a backup, executes the update, tests integrity, and restores the
    backup in case of failure.

    Returns 0 if successful, error code otherwise.
    """
    core_pyd = _find_core_pyd()
    backup_path = None

    try:
        # Windows: proactive backup when the .pyd is accessible (not locked).
        # If locked, pip will fail before touching the file — just warn.
        # If not locked, pip will attempt to replace it — back it up as a safety net.
        if sys.platform.startswith("win") and core_pyd:
            if _is_pyd_locked(core_pyd):
                click.secho(
                    "Warning: headroom._core is locked (headroom proxy is running).",
                    fg="yellow",
                )
                click.echo("If the upgrade fails, stop the proxy and try again.")
            else:
                click.echo("Creating a backup of headroom._core before upgrading...")
                try:
                    backup_path = _make_backup(core_pyd)
                    click.echo(f"Backup created: {backup_path}")
                except Exception as e:
                    raise click.ClickException(f"Could not back up {core_pyd}: {e}") from None

        # Executing the update
        result = subprocess.run(argv, env=python_child_env(strict_pythonpath=True))  # noqa: S603

        if result.returncode != 0:
            # Upgrade failed: restore backup if available
            if core_pyd and backup_path and backup_path.exists():
                click.secho("Restoring backup after upgrade failure...", fg="yellow")
                try:
                    _restore_backup(core_pyd, backup_path)
                    click.echo("Backup restored successfully.")
                except Exception as e:
                    click.secho(
                        f"ERROR: Could not restore backup: {e}",
                        fg="red",
                    )
            return result.returncode

        # Upgrade successful: test integrity
        if core_pyd:
            click.echo("Testing integrity of headroom._core module...")
            if not _test_core_integrity():
                click.secho(
                    "ERROR: headroom._core could not be imported after upgrade.",
                    fg="red",
                )
                if backup_path and backup_path.exists():
                    click.secho("Restoring backup...", fg="yellow")
                    try:
                        _restore_backup(core_pyd, backup_path)
                        click.echo("Backup restored successfully.")
                    except Exception as e:
                        click.secho(
                            f"CRITICAL ERROR: Could not restore: {e}",
                            fg="red",
                        )
                return 1
            click.echo("✓ Module tested successfully.")

        # Cleanup: remove backup if everything went well
        if backup_path and backup_path.exists():
            try:
                backup_path.unlink()
            except Exception:
                pass  # Failed to delete backup is not critical

        return 0

    except FileNotFoundError:
        if core_pyd and backup_path and backup_path.exists():
            try:
                _restore_backup(core_pyd, backup_path)
            except Exception:
                pass
        raise
    except click.ClickException:
        if core_pyd and backup_path and backup_path.exists():
            try:
                _restore_backup(core_pyd, backup_path)
            except Exception:
                pass
        raise


def detect_install_method(extras: str | None = None) -> InstallMethod:
    """Classify the install and build the appropriate upgrade plan.

    Resolution order (first match wins), covering every supported install path
    on macOS / Linux / Windows:

      1. git checkout            → refuse (`git pull`)
      2. editable install        → refuse (reinstall from source)
      3. explicit HEADROOM_IN_DOCKER → refuse (official image opt-out)
      4. Nix store               → refuse (upgrade with Nix)
      5. pipx                    → `pipx upgrade`
      6. uv tool                 → `uv tool upgrade`
      7. venv / virtualenv / conda → `sys.executable -P -m pip install -U`
      8. user-site (`pip --user`)  → `sys.executable -P -m pip install -U --user`
      9. bare /.dockerenv (system interpreter) → refuse (pull a new image)
     10. externally-managed system Python (PEP 668) → refuse with guidance
     11. writable global Python  → `sys.executable -P -m pip install -U` (last resort)
    """
    if _is_source_checkout():
        return InstallMethod(
            kind="checkout",
            can_self_update=False,
            guidance="Running from a source checkout — update with `git pull`.",
        )
    if _is_editable_install():
        return InstallMethod(
            kind="editable",
            can_self_update=False,
            guidance=(
                "Editable install detected — update your source tree, or "
                "reinstall with `pip install -U --force-reinstall .`."
            ),
        )
    # An EXPLICIT HEADROOM_IN_DOCKER (set by the official image) is a deliberate
    # "pull a newer image" opt-out and wins up front, even over a venv. The bare
    # /.dockerenv heuristic is handled far lower, after ownership detection, so a
    # pip / pipx / uv install inside a devcontainer, Codespace, or docker dev
    # image is not shadowed by the mere fact that the environment is a container
    # (#2816).
    if os.environ.get("HEADROOM_IN_DOCKER", "").strip():
        return InstallMethod(
            kind="docker",
            can_self_update=False,
            guidance=(
                "Running inside a container — pull a newer Headroom image instead of self-updating."
            ),
        )

    # A Nix build runs from a virtualenv in the read-only store, so it has to be
    # ruled out before the venv branch below plans a pip upgrade into it.
    if _is_nix_store_install(_package_location()):
        return InstallMethod(
            kind="nix",
            can_self_update=False,
            guidance=(
                "Installed from the Nix store, which is read-only. Update it with Nix: "
                "`nix profile upgrade <name>` (see `nix profile list`), or `nix flake update` "
                "in the flake that provides Headroom."
            ),
        )

    # pipx / uv tool own their venvs; match against executable, prefix, and the
    # distribution location so detection works regardless of platform layout.
    haystack = "::".join(
        filter(
            None,
            (
                _norm(getattr(sys, "executable", "")),
                _norm(getattr(sys, "prefix", "")),
                _package_location(),
            ),
        )
    )

    pipx_home = _norm(os.environ.get("PIPX_HOME"))
    if "/pipx/venvs/" in haystack or "/pipx/" in haystack or (pipx_home and pipx_home in haystack):
        return InstallMethod(
            kind="pipx",
            can_self_update=True,
            argv=["pipx", "upgrade", PACKAGE_NAME],
        )

    uv_tool_dir = _norm(os.environ.get("UV_TOOL_DIR"))
    if "/uv/tools/" in haystack or (uv_tool_dir and uv_tool_dir in haystack):
        return InstallMethod(
            kind="uv-tool",
            can_self_update=True,
            argv=["uv", "tool", "upgrade", PACKAGE_NAME],
        )

    if _in_virtualenv():
        return InstallMethod(
            kind="pip",
            can_self_update=True,
            argv=[sys.executable, "-P", "-m", "pip", "install", "-U", _spec(extras)],
        )

    location = _package_location()
    if _is_user_site_install(location):
        return InstallMethod(
            kind="pip-user",
            can_self_update=True,
            argv=[sys.executable, "-P", "-m", "pip", "install", "-U", "--user", _spec(extras)],
        )

    # Bare /.dockerenv with no venv / pipx / uv / user-site owner: the install
    # belongs to the container's own interpreter, where "pull a newer image" is
    # the only real route. An explicit HEADROOM_IN_DOCKER already returned above.
    if _in_docker():
        return InstallMethod(
            kind="docker",
            can_self_update=False,
            guidance=(
                "Running inside a container — pull a newer Headroom image instead of self-updating."
            ),
        )

    if _is_externally_managed():
        return InstallMethod(
            kind="system",
            can_self_update=False,
            guidance=_managed_env_guidance(),
        )

    # Writable global interpreter (e.g. Windows python.org, some Linux setups):
    # pip -U works without admin in the common case; if not, the manual command
    # is surfaced on failure.
    return InstallMethod(
        kind="pip",
        can_self_update=True,
        argv=[sys.executable, "-P", "-m", "pip", "install", "-U", _spec(extras)],
    )


def _docker_deployments() -> list:
    """Managed persistent-docker deployments whose container image needs updating."""

    return [m for m in list_manifests() if runtime_ownership(m) == "docker-supervisor"]


def _docker_update_blocked_reason() -> str | None:
    """Why this process cannot manage Docker deployments, if it cannot.

    The Docker-native wrapper runs `headroom update` inside a temporary
    container that has the host workspace (and so the deployment manifest)
    mounted but no Docker CLI or socket; attempting a host lifecycle there only
    fails. On the host, a missing `docker` binary is equally unusable.
    """

    if _in_docker():
        return (
            "Running inside a container: update Docker deployments from the host "
            "with `headroom install restart --pull`."
        )
    if which_outside_cwd("docker") is None:
        return (
            "Docker CLI not found on PATH: update Docker deployments where Docker is "
            "available with `headroom install restart --pull`."
        )
    return None


def _docker_refresh_planned() -> bool:
    """Whether a managed Docker deployment exists and this process can reach Docker."""

    return bool(_docker_deployments()) and _docker_update_blocked_reason() is None


def _update_docker_deployments(
    *, check_only: bool, assume_yes: bool, confirmed: bool = False
) -> None:
    """Pull and recreate managed persistent-docker deployments, if any.

    Upgrading the CLI alone leaves the container on its old local image, and the
    old `headroom proxy` restart hint would start a second proxy on the host
    that collides with the container port (#5349).
    """

    deployments = _docker_deployments()
    if not deployments:
        return
    blocked = _docker_update_blocked_reason()
    if blocked is not None:
        click.echo(blocked)
        return
    if check_only:
        for manifest in deployments:
            click.echo(
                f"Would pull {manifest.image} and recreate container "
                f"'{manifest.container_name}' (deployment '{manifest.profile}')."
            )
        return
    if not confirmed and not assume_yes:
        names = ", ".join(f"'{m.profile}'" for m in deployments)
        if not click.confirm(
            f"Pull the image and recreate Docker deployment(s) {names}?", default=True
        ):
            return

    from .install import _start_deployment, _stop_deployment

    failures: list[str] = []
    for manifest in deployments:
        try:
            click.echo(f"Pulling {manifest.image} ...")
            pull_persistent_docker_image(manifest)
            if runtime_status(manifest) != "running":
                click.echo(
                    f"Deployment '{manifest.profile}' is not running; "
                    "the next start will use the pulled image."
                )
                continue
            click.echo(f"Recreating deployment '{manifest.profile}'...")
            # Container refresh only: deactivating/activating mutations here
            # would rewrite shared shell settings, switching client routing to
            # whichever profile updated last (e.g. after an earlier profile's
            # pull failed) while the originally configured proxy keeps running.
            # Snapshot the old container's env before stop removes it, so
            # restart keeps existing auth/config, not just this shell's env.
            existing_env = capture_persistent_docker_env(manifest)
            _stop_deployment(manifest)
            _start_deployment(manifest, existing_env=existing_env)
        except click.Abort:
            raise  # Ctrl-C cancels the whole update, not just this profile.
        except Exception as e:
            # One profile's failure (e.g. a local-only image that cannot be
            # pulled) must not leave later profiles on stale images.
            failures.append(f"'{manifest.profile}': {e}")
            click.echo(f"Docker deployment '{manifest.profile}' was not updated: {e}", err=True)
            continue
    if failures:
        raise click.ClickException("Docker deployment(s) not updated: " + "; ".join(failures))


@main.command("update")
@click.option("--check", "check_only", is_flag=True, help="Report only; do not upgrade.")
@click.option("-y", "--yes", "assume_yes", is_flag=True, help="Skip the confirmation prompt.")
@click.option("--pre", "allow_pre", is_flag=True, help="Include pre-releases.")
@click.option(
    "--extras",
    default=None,
    help="Re-request extras for the pip path, e.g. 'all' or 'proxy'.",
)
def update(check_only: bool, assume_yes: bool, allow_pre: bool, extras: str | None) -> None:
    """Update Headroom to the latest release.

    Detects pipx / uv tool / pip installs and runs the right upgrade. Refuses
    (with guidance) for git checkouts, editable installs, Docker, Nix, and
    system Python.
    """
    method = detect_install_method(extras)
    if method.kind == "nix":
        click.echo(method.guidance or "Automatic update is not available for this install.")
        _update_docker_deployments(check_only=check_only, assume_yes=assume_yes)
        return

    current = installed_version()

    click.echo("Checking PyPI for the latest Headroom release...")
    latest = fetch_latest_version(allow_pre=allow_pre)
    if latest is None:
        raise click.ClickException("Could not reach PyPI to check for updates. Try again later.")

    # Refresh the banner cache as a side effect of an explicit check.
    write_cache(latest)

    if current:
        from packaging.version import InvalidVersion, Version

        try:
            if Version(latest) <= Version(current):
                click.echo(f"Headroom is up to date ({current}).")
                _update_docker_deployments(check_only=check_only, assume_yes=assume_yes)
                return
        except InvalidVersion:
            pass
        click.echo(f"Update available: {current} → {latest}")
    else:
        click.echo(f"Latest Headroom release: {latest}")

    if not method.can_self_update:
        click.echo(method.guidance or "Automatic update is not available for this install.")
        _update_docker_deployments(check_only=check_only, assume_yes=assume_yes)
        return

    assert method.argv is not None
    cmd_str = _format_cmd(method.argv)
    click.echo(f"Upgrade command: {cmd_str}")

    if check_only:
        _update_docker_deployments(check_only=True, assume_yes=assume_yes)
        return

    if not assume_yes and not click.confirm("Proceed with the upgrade?", default=True):
        click.echo("Aborted.")
        return

    click.echo(f"Running: {cmd_str}")
    try:
        run_argv = _resolve_command_argv(method.argv)
    except FileNotFoundError:
        raise click.ClickException(
            f"`{method.argv[0]}` was not found on PATH. Install it or upgrade manually: {cmd_str}"
        ) from None
    if _windows_pip_update_needs_handoff(method):
        handoff_argv = _build_windows_handoff_argv(run_argv)
        # Refresh Docker deployments in the handoff child only: doing it here
        # would keep headroom.exe alive while pip tries to replace it.
        deployments = _docker_deployments()
        refresh = bool(deployments) and _docker_update_blocked_reason() is None
        handoff_env = python_child_env(strict_pythonpath=True)
        if refresh:
            handoff_env["HEADROOM_HANDOFF_DOCKER_REFRESH"] = "1"
        try:
            subprocess.Popen(handoff_argv, env=handoff_env)  # noqa: S603 - fixed allowlist plus helper argv
        except FileNotFoundError:
            raise click.ClickException(
                f"`{handoff_argv[0]}` was not found on PATH. Upgrade manually: {cmd_str}"
            ) from None
        click.echo("Upgrade started in a child process so pip can replace headroom.exe.")
        click.echo("Wait for the pip output to finish, then rerun `headroom --version`.")
        if refresh:
            click.echo(
                "Docker deployment(s) "
                + ", ".join(f"'{m.profile}'" for m in deployments)
                + " will be pulled and recreated after the upgrade succeeds."
            )
        return

    try:
        returncode = safe_update(run_argv)
    except FileNotFoundError:
        raise click.ClickException(
            f"`{method.argv[0]}` was not found on PATH. Install it or upgrade manually: {cmd_str}"
        ) from None

    if returncode != 0:
        raise click.ClickException(f"Upgrade failed (exit {returncode}). Run manually: {cmd_str}")

    installed = _installed_version_after_upgrade()
    if installed is None:
        click.echo("The upgrade command finished, but the installed version could not be read.")
        click.echo("Run `headroom --version` to confirm it.")
        click.echo("Restart any running `headroom proxy` to pick up the new version.")
        _update_docker_deployments(check_only=False, assume_yes=assume_yes, confirmed=True)
        return

    from packaging.version import InvalidVersion, Version

    try:
        reached = Version(installed) >= Version(latest)
    except InvalidVersion:
        reached = installed == latest
    if not reached:
        raise click.ClickException(
            f"The upgrade command exited 0, but {PACKAGE_NAME} {installed} is still "
            f"installed (expected {latest}). A version pin or pip constraint may be "
            f"holding it back. Run manually: {cmd_str}"
        )

    # ASCII-only output — emoji can raise UnicodeEncodeError on some Windows consoles.
    click.echo(f"Headroom upgraded to {installed}.")
    click.echo("Restart any running `headroom proxy` to pick up the new version.")
    _update_docker_deployments(check_only=False, assume_yes=assume_yes, confirmed=True)


__all__ = [
    "InstallMethod",
    "_build_windows_handoff_argv",
    "_windows_pip_update_needs_handoff",
    "detect_install_method",
    "update",
]
