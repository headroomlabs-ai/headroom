"""Persistent install / deployment CLI commands."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import click
from click.core import ParameterSource

from headroom._subprocess import run
from headroom.install.health import probe_json, probe_ready
from headroom.install.models import (
    ArtifactRecord,
    ConfigScope,
    DeploymentManifest,
    InstallPreset,
    ProviderSelectionMode,
    RuntimeKind,
    SupervisorKind,
)
from headroom.install.paths import recovery_manifest_path
from headroom.install.planner import build_manifest, build_tool_envs
from headroom.install.providers import apply_mutations, revert_mutations
from headroom.install.runtime import (
    acquire_runtime_start_lock,
    run_foreground,
    runtime_ownership,
    runtime_status,
    start_detached_agent,
    start_persistent_docker,
    stop_runtime,
    wait_ready,
    wait_stopped,
)
from headroom.install.state import (
    ManifestError,
    delete_manifest,
    delete_recovery_manifest,
    list_manifests,
    load_manifest,
    restore_recovery_manifest,
    save_manifest,
    save_manifest_strict,
    save_recovery_manifest,
)
from headroom.install.supervisors import (
    install_supervisor,
    remove_supervisor,
    start_supervisor,
    stop_supervisor,
)
from headroom.providers.opencode.config import extra_models_from_env
from headroom.providers.opencode.install import (
    _binding_matches,
    _capture_options,
    _managed_config_path,
    _recorded_config_path,
    _upstream_identity,
    _upstream_url,
    configured_opencode_path,
    configured_opencode_spelling,
    restore_opencode_backup,
)

from .main import main


@dataclass(frozen=True)
class TurnkeyPlan:
    """Resolved runtime strategy for one-line deployments."""

    preset: str
    runtime: str
    supervisor_kind: str | None
    reason: str
    base_env: dict[str, str] | None = None


@main.group()
def install() -> None:
    """Install and manage persistent Headroom deployments."""


def _profile_selection_was_explicit() -> bool:
    """True when the current command received an explicit ``--profile``.

    An explicit selection must be honored verbatim or rejected, never redirected
    to ``HEADROOM_DEPLOYMENT_PROFILE`` or a lone installed deployment: silently
    operating ``stop``/``restart``/``remove`` on a different profile than the one
    the user typed is dangerous. Only a defaulted (omitted) ``--profile`` is
    eligible for the recovery fallback. Outside a Click command context (direct
    calls / unit tests) there is no explicit selection to protect.
    """
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return False
    return bool(ctx.get_parameter_source("profile") == ParameterSource.COMMANDLINE)


def _missing_profile_error(
    name: str,
    installed: list[DeploymentManifest],
    *,
    source: str | None = None,
) -> click.ClickException:
    if installed:
        names = ", ".join(sorted(m.profile for m in installed))
        hint = f" Installed: {names}. Select one with --profile <name>."
    else:
        hint = " No deployments are installed; run `headroom init` or `headroom install apply`."
    origin = f" (from {source})" if source else ""
    return click.ClickException(f"No deployment profile named '{name}'{origin} is installed.{hint}")


def _require_manifest(profile: str) -> DeploymentManifest:
    try:
        manifest = load_manifest(profile)
    except ManifestError as e:
        raise click.ClickException(str(e)) from None
    if manifest is not None:
        return manifest

    # The requested profile isn't installed. `headroom init` installs under a
    # non-"default" profile name (e.g. init-user), while every lifecycle command
    # defaults --profile to "default" -- so on an init'd machine the documented
    # bare commands (`headroom install status`, etc.) would all dead-end (#2811).
    installed = list_manifests()

    # An EXPLICIT --profile is honored or rejected verbatim, never redirected: a
    # typo must not silently act on the env/lone profile (#2832 review).
    if _profile_selection_was_explicit():
        raise _missing_profile_error(profile, installed)

    # --profile was defaulted. A non-empty HEADROOM_DEPLOYMENT_PROFILE (which the
    # runtime exports) is itself an explicit selection: honor it when installed,
    # otherwise fail naming it. It must never fall through to the lone-manifest
    # fallback and silently operate on a different deployment (#2832 review).
    env_profile = os.environ.get("HEADROOM_DEPLOYMENT_PROFILE", "").strip()
    if env_profile:
        if env_profile != profile:
            try:
                resolved = load_manifest(env_profile)
            except ManifestError:
                resolved = None
            if resolved is not None:
                return resolved
        raise _missing_profile_error(env_profile, installed, source="HEADROOM_DEPLOYMENT_PROFILE")

    # Neither CLI nor environment named a profile. A single installed deployment
    # is unambiguous, so use it; otherwise report what is available.
    if len(installed) == 1:
        return installed[0]
    raise _missing_profile_error(profile, installed)


def _is_windows() -> bool:
    """Return whether this command is running on Windows."""

    return sys.platform.startswith("win")


def _start_deployment(manifest: DeploymentManifest, *, assume_start_lock: bool = False) -> None:
    if not assume_start_lock:
        with acquire_runtime_start_lock(manifest.profile) as acquired:
            if not acquired:
                click.echo(f"Deployment '{manifest.profile}' start is already in progress.")
                return
            _start_deployment(manifest, assume_start_lock=True)
            return

    docker_owned = runtime_ownership(manifest) == "docker-supervisor"
    if docker_owned and shutil.which("docker") is None:
        raise click.ClickException(
            "Docker is required for this deployment but 'docker' was not found on PATH."
        )
    status = runtime_status(manifest)
    if status == "running" and probe_ready(manifest.health_url):
        return
    if status == "unknown":
        raise click.ClickException(
            f"Cannot start deployment '{manifest.profile}': runtime identity is unavailable."
        )
    if status == "running":
        if wait_ready(
            manifest, timeout_seconds=_STARTUP_READY_TIMEOUT_SECONDS, require_identity=True
        ):
            return
        stop_runtime(manifest)

    try:
        if runtime_ownership(manifest) == "docker-supervisor":
            start_persistent_docker(manifest)
        elif manifest.supervisor_kind == SupervisorKind.SERVICE.value:
            start_supervisor(manifest)
        else:
            start_detached_agent(manifest.profile)
    except FileNotFoundError as e:
        # A required external binary (docker, launchctl, systemctl) is missing.
        raise click.ClickException(f"Cannot start deployment '{manifest.profile}': {e}") from None
    except subprocess.CalledProcessError as e:
        raise click.ClickException(
            f"Cannot start deployment '{manifest.profile}': command failed "
            f"({' '.join(map(str, e.cmd)) if isinstance(e.cmd, list | tuple) else e.cmd})"
        ) from None

    if not wait_ready(manifest, timeout_seconds=45, require_identity=True):
        raise click.ClickException(
            f"Deployment '{manifest.profile}' did not become ready after start."
        )


def _stop_deployment(manifest: DeploymentManifest) -> None:
    errors: list[tuple[str, Exception]] = []
    if manifest.supervisor_kind in {
        SupervisorKind.SERVICE.value,
        SupervisorKind.TASK.value,
    }:
        try:
            stop_supervisor(manifest)
        except Exception as exc:
            errors.append(("supervisor stop", exc))
    try:
        stop_runtime(manifest)
    except Exception as exc:
        errors.append(("runtime stop", exc))
    try:
        if not wait_stopped(manifest):
            timeout_error = click.ClickException(
                f"Deployment '{manifest.profile}' is still answering on "
                f"{manifest.health_url} after stop."
            )
            if errors:
                errors.append(("runtime shutdown", timeout_error))
            else:
                raise timeout_error
    except click.ClickException:
        raise
    except Exception as exc:
        errors.append(("runtime shutdown", exc))
    if errors:
        raise RuntimeError("; ".join(f"{phase}: {error}" for phase, error in errors))


def _deactivate_deployment_mutations(
    manifest: DeploymentManifest,
    *,
    persist_manifest: bool = True,
    restore_backup: bool = False,
) -> None:
    _migrate_legacy_opencode_records(manifest)
    # Legacy relative records cannot be followed from this directory: with an
    # absolute override they move first, so teardown reaches the file the
    # deployment owns instead of refusing -- or worse, stopping the proxy with
    # the records still unreadable.
    if not manifest.mutations:
        return
    revert_mutations(manifest, restore_backup=restore_backup)

    manifest.mutations = []
    if persist_manifest:
        save_manifest(manifest)


def _reconcile_tool_envs(manifest: DeploymentManifest) -> dict[str, list[str]]:
    """Add managed env vars introduced since this manifest was written.

    ``tool_envs`` is built once, by ``build_manifest`` during ``headroom
    install``, and then stored. Every later lifecycle command re-applies the
    STORED map, so a variable added to a provider's install env afterwards never
    reaches a deployment that already exists -- not on ``start``, not on
    ``restart``, and not on a Headroom upgrade. The only cure was reinstalling,
    which nobody does for a proxy that is working.

    That is not hypothetical. ``ENABLE_TOOL_SEARCH`` was added to Claude's
    install env on 2026-06-19 to stop Claude Code inlining every MCP schema when
    it sees a custom ``ANTHROPIC_BASE_URL`` (GH #746). A deployment installed
    before that date keeps getting the base URL written without it, so the
    client is pointed at the proxy AND has its own tool-schema deferral switched
    off -- the expensive half of the change with none of the mitigation.

    Missing keys are ADDED; existing values are never overwritten. The stored
    value may legitimately differ from a fresh build (a hand-edited port, a
    deployment pinned to something specific), and healing an omission is a much
    smaller claim than re-deciding a setting the manifest already records.
    Returns the names added per target, for reporting.
    """

    added: dict[str, list[str]] = {}
    for target, values in pending_tool_envs(manifest).items():
        stored = manifest.tool_envs.get(target)
        if not isinstance(stored, dict):
            # Absent, or hand-edited into something that is not a mapping. Either
            # way the managed values are what this deployment should have, and
            # ``stored.update`` on a string would crash a lifecycle command.
            manifest.tool_envs[target] = dict(values)
        else:
            stored.update(values)
        added[target] = sorted(values)
    return added


def pending_tool_envs(manifest: DeploymentManifest) -> dict[str, dict[str, str]]:
    """Managed env vars this manifest is missing, WITHOUT mutating it.

    Split out so a lifecycle command can ask "is there anything to apply?"
    before deciding to re-apply mutations. ``install start`` skips activation
    entirely for a deployment that is already healthy and already has mutations
    recorded -- which is every normally-installed working deployment, i.e.
    exactly the population that needs reconciling. Asking first is what lets it
    re-apply only when something is genuinely missing.

    Targets whose managed env is empty are omitted, so a no-op reconcile does
    not rewrite the manifest and bump ``updated_at`` for no visible reason.
    """

    current = build_tool_envs(manifest.port, manifest.backend, list(manifest.targets))
    pending: dict[str, dict[str, str]] = {}
    for target, values in current.items():
        if not values:
            continue
        stored = manifest.tool_envs.get(target)
        missing = (
            dict(values)
            if not isinstance(stored, dict)
            else {name: value for name, value in values.items() if name not in stored}
        )
        if missing:
            pending[target] = missing
    return pending


def _same_opencode_file(left: str, right: str) -> bool:
    """True when two spellings name the same config file on disk.

    A deployment applied through a symlinked ``OPENCODE_CONFIG`` records one
    spelling for the file the provider was written into and may carry another
    in an older backup artifact. Comparing the strings alone reads the link as
    retired while it and the target are the same file, and cleanup then
    restores the pre-install config over the provider it just wrote.
    """
    if left == right:
        return True
    try:
        return os.path.realpath(left) == os.path.realpath(right)
    except OSError:
        return False


def _locate_legacy_opencode_backup(recorded: object, spelled: Path, target: Path) -> Path | None:
    """The deployment-owned snapshot a legacy relative record names, if any.

    A legacy record stores a relative backup filename but not the directory it
    was written from. Reading that name against this run's working directory
    makes some other workspace's snapshot the restore source: adoption moves
    it, and final removal copies it over the selected config -- replacing the
    settings of the workspace that was never named.

    Only the config the operator named anchors ownership: the snapshot beside
    the override as spelled (beside the link when it is one), then beside the
    resolved target. The recorded filename may only pick within those
    directories. A file that is the live config is not a snapshot of it.
    """
    anchors = [
        spelled.with_name(spelled.name + ".headroom-backup"),
        target.with_name(target.name + ".headroom-backup"),
    ]
    candidates = list(anchors)
    if isinstance(recorded, str) and recorded:
        named = Path(recorded).expanduser().name
        candidates.extend(anchor.with_name(named) for anchor in anchors if anchor.name != named)
    for candidate in candidates:
        if not candidate.is_absolute() or not candidate.exists():
            continue
        if _same_opencode_file(str(candidate), str(spelled)) or _same_opencode_file(
            str(candidate), str(target)
        ):
            continue
        return candidate
    return None


def _adopt_located_opencode_backup(source: Path, backup_path: Path) -> Path:
    """Move a located snapshot to the deployment's one backup path.

    Returns the path the record should name: the canonical one after a move,
    the absolute location it was verified at when the move fails. A snapshot
    that cannot be relocated is still restored from where it is, instead of
    being reported as a success that restored nothing -- and instead of being
    recorded by a spelling removal would refuse.
    """
    source = source if source.is_absolute() else source.resolve()
    if _same_opencode_file(str(source), str(backup_path)) or backup_path.exists():
        return backup_path
    try:
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(backup_path))
    except OSError:
        return source
    return backup_path


def _migrate_legacy_opencode_records(manifest: DeploymentManifest) -> None:
    """Move stored relative OpenCode records onto the file now named absolutely.

    A record written from a relative override only named a file through the
    directory that install ran in, and nothing on disk records what that was.
    A later stop, remove or recovery refuses it rather than write into whatever
    directory it happens to be in -- but an absolute ``OPENCODE_CONFIG`` or
    ``OPENCODE_HOME`` is the operator saying which file it is, so both records
    move with it: the mutation, so teardown stops refusing, and the owned
    backup artifact beside it, so cleanup restores the same file the provider
    was written into. A relative override is a statement about the current
    directory only, so it never migrates anything.
    """
    spelled = configured_opencode_spelling()
    if spelled is None:
        return
    target = configured_opencode_path(require_absolute_env=True)
    if target is None:
        return
    backup_path = target.with_name(target.name + ".headroom-backup")
    migrated = False
    for mutation in getattr(manifest, "mutations", []) or ():
        if (
            mutation.target == "opencode"
            and mutation.path
            and not Path(mutation.path).expanduser().is_absolute()
        ):
            mutation.path = str(target)
            migrated = True
    for artifact in getattr(manifest, "artifacts", []) or ():
        if artifact.kind != "opencode-config-backup" or not artifact.path:
            continue
        if Path(artifact.path).expanduser().is_absolute():
            continue
        recorded = artifact.metadata.get("backup_path")
        source = _locate_legacy_opencode_backup(recorded, spelled, target)
        artifact.path = str(target)
        if source is not None:
            # The snapshot moves to the deployment's one backup path. If it
            # cannot, the record names where it actually is: either way removal
            # restores the file the provider was written into.
            artifact.metadata["backup_path"] = str(
                _adopt_located_opencode_backup(source, backup_path)
            )
        elif isinstance(recorded, str):
            artifact.metadata["backup_path"] = str(backup_path)
        migrated = True
    if not migrated:
        return
    click.echo(
        f"Migrated the OpenCode config record for deployment '{manifest.profile}' to {target}."
    )
    _save_apply_manifest(manifest)


def _track_opencode_backup(manifest: DeploymentManifest, *, activating: bool = False) -> None:
    if getattr(manifest, "scope", None) != ConfigScope.PROVIDER.value or "opencode" not in getattr(
        manifest, "targets", []
    ):
        return
    artifacts = getattr(manifest, "artifacts", None)
    if artifacts is None:
        return
    paths = {
        mutation.path
        for mutation in getattr(manifest, "mutations", [])
        if mutation.target == "opencode" and mutation.path
    }
    if activating:
        # The file this activation writes, spelled exactly as the provider
        # records it: ownership and the mutation have to name one file, or
        # cleanup reads one of the two as retired.
        paths.add(str(_managed_config_path(manifest)))
    changed = False
    for path in sorted(paths):
        if any(
            item.kind == "opencode-config-backup" and _same_opencode_file(item.path, path)
            for item in artifacts
        ):
            continue
        config_path = Path(path)
        backup_path = config_path.with_name(config_path.name + ".headroom-backup")
        artifacts.append(
            ArtifactRecord(
                kind="opencode-config-backup",
                path=path,
                metadata={"backup_path": str(backup_path)},
            )
        )
        changed = True
    if changed:
        # Persist ownership before provider mutation or snapshot creation.
        _save_apply_manifest(manifest)


def _activate_deployment_mutations(manifest: DeploymentManifest) -> None:
    for target, names in sorted(_reconcile_tool_envs(manifest).items()):
        click.echo(f"Applying newer managed settings for {target}: {', '.join(names)}")
    try:
        _track_opencode_backup(manifest, activating=True)
        manifest.mutations = apply_mutations(manifest)
        _save_apply_manifest(manifest)
    except Exception as exc:
        if manifest.mutations:
            try:
                revert_mutations(manifest, restore_backup=False)

            except Exception as rollback_exc:
                raise RuntimeError(
                    f"mutation activation failed: {exc}; rollback failed: {rollback_exc}"
                ) from exc
            else:
                manifest.mutations = []
        raise


def _save_apply_manifest(manifest: DeploymentManifest) -> None:
    """Use strict persistence for real manifests while keeping helper doubles light."""

    if isinstance(manifest, DeploymentManifest):
        save_manifest_strict(manifest)
    else:
        save_manifest(manifest)


def _capture_live_opencode_options(manifest: DeploymentManifest) -> None:
    """Refresh the live OpenCode credential into ``manifest`` before it is snapshotted.

    The manifest records the credential as it was at the last apply; the tool
    config is what the user actually edits, so the config is authoritative here.
    """
    for mutation in getattr(manifest, "mutations", []):
        if mutation.target == "opencode" and mutation.path:
            # Resolved, and refused when legacy relative: reading a credential
            # from whatever file the current directory happens to name would
            # store the wrong key over the one the deployment owns.
            _capture_options(_recorded_config_path(mutation.path), manifest)


def _save_recovery_snapshot(manifest: DeploymentManifest, profile: str | None = None) -> None:
    if isinstance(manifest, DeploymentManifest):
        snapshot = deepcopy(manifest)
        if profile is not None:
            snapshot.profile = profile
        save_recovery_manifest(snapshot)


def _delete_recovery_snapshot(profile: str) -> None:
    try:
        delete_recovery_manifest(profile)
    except Exception as exc:
        raise click.ClickException(
            f"Recovery snapshot {recovery_manifest_path(profile)} could not be deleted: {exc}. "
            "It was retained; resolve the filesystem failure and retry."
        ) from None


def _restore_owned_opencode_backup(
    manifest: DeploymentManifest, *, preserve_paths: set[str] | None = None
) -> None:
    artifacts = getattr(manifest, "artifacts", None)
    if artifacts is None:
        return
    for artifact in artifacts:
        if artifact.kind != "opencode-config-backup" or (
            preserve_paths is not None
            and any(_same_opencode_file(artifact.path, path) for path in preserve_paths)
        ):
            continue
        backup_path = artifact.metadata.get("backup_path")
        if isinstance(backup_path, str):
            restore_opencode_backup(artifact.path, backup_path)
    manifest.artifacts = [
        artifact
        for artifact in artifacts
        if artifact.kind != "opencode-config-backup"
        or (
            preserve_paths is not None
            and any(_same_opencode_file(artifact.path, path) for path in preserve_paths)
        )
    ]


def _remove_deployment(
    manifest: DeploymentManifest,
    *,
    restore_backup: bool = False,
    preserve_opencode_paths: set[str] | None = None,
) -> None:
    errors: list[tuple[str, Exception]] = []
    try:
        # Not only through deactivation: a profile stopped before upgrading has
        # no mutations left, only its relative backup record, and restoration
        # refuses that unless the absolute override has migrated it first.
        _migrate_legacy_opencode_records(manifest)
        if restore_backup:
            _track_opencode_backup(manifest)
        if manifest.mutations:
            _deactivate_deployment_mutations(manifest, persist_manifest=False, restore_backup=False)
        if restore_backup:
            _restore_owned_opencode_backup(manifest, preserve_paths=preserve_opencode_paths)
    except Exception as exc:
        errors.append(("mutation cleanup", exc))
    try:
        _stop_deployment(manifest)
    except Exception as exc:
        errors.append(("owner stop", exc))
    try:
        remove_supervisor(manifest)
    except Exception as exc:
        errors.append(("supervisor removal", exc))
    if errors:
        raise RuntimeError("; ".join(f"{phase}: {error}" for phase, error in errors))
    try:
        delete_manifest(manifest.profile)
    except Exception as exc:
        raise RuntimeError(f"manifest removal: {exc}") from exc


def _restore_deployment(manifest: DeploymentManifest) -> None:
    restored = deepcopy(manifest)
    restored.artifacts = [
        artifact for artifact in restored.artifacts if artifact.kind == "opencode-config-backup"
    ] + install_supervisor(restored, start=False)
    _save_apply_manifest(restored)
    _start_deployment(restored)
    _activate_deployment_mutations(restored)


def _reject_task_lifecycle(manifest: DeploymentManifest, action: str) -> None:
    if manifest.supervisor_kind == SupervisorKind.TASK.value:
        raise click.ClickException(
            f"Deployment '{manifest.profile}' uses persistent-task scheduling; "
            f"`headroom install {action}` is not supported for task deployments."
        )


def _command_available(command: str) -> bool:
    return shutil.which(command) is not None


def _probe_command(command: list[str]) -> subprocess.CompletedProcess[str] | None:
    try:
        return run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError, subprocess.TimeoutExpired):
        return None


def _detect_nvidia_gpu_names() -> list[str]:
    if not _command_available("nvidia-smi"):
        return []
    result = _probe_command(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if result is None or result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _docker_supports_nvidia_gpus() -> bool:
    if not _command_available("docker"):
        return False
    result = _probe_command(["docker", "info", "--format", "{{json .Runtimes}}"])
    if result is None or result.returncode != 0:
        return False
    return "nvidia" in result.stdout.lower()


def _select_turnkey_plan(*, prefer_docker: bool = True) -> TurnkeyPlan:
    """Choose the most portable available deployment strategy for this host."""

    gpu_names = _detect_nvidia_gpu_names()
    if prefer_docker and gpu_names and _docker_supports_nvidia_gpus():
        gpu_summary = ", ".join(gpu_names[:2])
        if len(gpu_names) > 2:
            gpu_summary += f", +{len(gpu_names) - 2} more"
        return TurnkeyPlan(
            preset=InstallPreset.PERSISTENT_DOCKER.value,
            runtime=RuntimeKind.DOCKER.value,
            supervisor_kind=SupervisorKind.NONE.value,
            reason=f"NVIDIA GPU available ({gpu_summary}); using Docker GPU passthrough.",
            base_env={"HEADROOM_DOCKER_GPUS": "all"},
        )

    if prefer_docker and _command_available("docker"):
        return TurnkeyPlan(
            preset=InstallPreset.PERSISTENT_DOCKER.value,
            runtime=RuntimeKind.DOCKER.value,
            supervisor_kind=SupervisorKind.NONE.value,
            reason="Docker is available, so Headroom can run in a restartable container.",
        )

    if sys.platform == "darwin" and _command_available("launchctl"):
        return TurnkeyPlan(
            preset=InstallPreset.PERSISTENT_TASK.value,
            runtime=RuntimeKind.PYTHON.value,
            supervisor_kind=SupervisorKind.TASK.value,
            reason="launchd is available for scheduled health recovery.",
        )

    if sys.platform.startswith("win") and _command_available("schtasks"):
        return TurnkeyPlan(
            preset=InstallPreset.PERSISTENT_TASK.value,
            runtime=RuntimeKind.PYTHON.value,
            supervisor_kind=SupervisorKind.TASK.value,
            reason="Windows Task Scheduler is available for scheduled health recovery.",
        )

    if sys.platform.startswith("linux") and _command_available("crontab"):
        return TurnkeyPlan(
            preset=InstallPreset.PERSISTENT_TASK.value,
            runtime=RuntimeKind.PYTHON.value,
            supervisor_kind=SupervisorKind.TASK.value,
            reason="cron is available for scheduled health recovery.",
        )

    return TurnkeyPlan(
        preset=InstallPreset.PERSISTENT_TASK.value,
        runtime=RuntimeKind.PYTHON.value,
        supervisor_kind=SupervisorKind.NONE.value,
        reason="No supported supervisor was detected; Headroom will start a managed detached runtime.",
    )


def _build_deployment_manifest(
    *,
    preset: str,
    runtime: str,
    scope: str,
    provider_mode: str,
    targets: tuple[str, ...],
    profile: str,
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    proxy_mode: str,
    memory: bool,
    telemetry: bool,
    no_telemetry: bool,
    image: str,
    no_http2: bool,
    code_aware: bool | None = None,
    intercept_tool_results: bool = False,
    protect_tool_results: str | None = None,
    bedrock_profile: str | None = None,
    extra_env: dict[str, str] | None = None,
    supervisor_kind: str | None = None,
    extra_base_env: dict[str, str] | None = None,
    no_rate_limit: bool = False,
) -> DeploymentManifest:
    manifest = build_manifest(
        profile=profile,
        preset=preset,
        runtime_kind=runtime,
        scope=scope,
        provider_mode=provider_mode,
        targets=list(targets),
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        proxy_mode=proxy_mode,
        memory_enabled=memory,
        # --no-telemetry wins when both are given; neither leaves it unset.
        telemetry_enabled=False if no_telemetry else (True if telemetry else None),
        no_rate_limit=no_rate_limit,
        image=image,
        no_http2=no_http2,
        code_aware=code_aware,
        intercept_tool_results=intercept_tool_results,
        protect_tool_results=protect_tool_results,
        bedrock_profile=bedrock_profile,
        extra_env=extra_env or {},
    )
    if supervisor_kind is not None:
        manifest.supervisor_kind = supervisor_kind
    if extra_base_env:
        manifest.base_env.update(extra_base_env)
    return manifest


# Upstream-routing overrides the interactive `headroom proxy` reads from the
# environment (via resolve_api_overrides), but a supervised runner starts from a
# bare environment, so these never reach the persistent proxy unless captured
# into the manifest. Without this, `install apply` with e.g.
# ANTHROPIC_TARGET_API_URL exported silently routes to the default provider
# endpoint instead of the user's gateway (#2240). Only URL overrides are
# captured; the *_TARGET_API_HEADERS vars can carry bearer tokens and are left
# to explicit `--env` so a secret is never persisted to the manifest implicitly.
_PASSTHROUGH_URL_ENV_VARS = (
    "ANTHROPIC_TARGET_API_URL",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "OPENAI_TARGET_API_URL",
    "GEMINI_TARGET_API_URL",
    "CLOUDCODE_TARGET_API_URL",
    "VERTEX_TARGET_API_URL",
    "BEDROCK_TARGET_API_URL",
)


def _capture_passthrough_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Return the upstream-routing overrides present in ``environ``.

    An empty or unset value is skipped so it cannot shadow an auto-derived
    default. Explicit ``--env`` values are meant to win over these, so callers
    should merge the returned dict *under* the parsed ``--env`` map.
    """
    captured: dict[str, str] = {}
    for name in _PASSTHROUGH_URL_ENV_VARS:
        value = environ.get(name)
        if value:
            captured[name] = value
    return captured


def _apply_manifest(manifest: DeploymentManifest) -> None:
    profile = manifest.profile
    recovery_saved = False
    active_persistence_failed = False
    existing = None
    existing_opencode_paths: set[str] = set()
    try:
        try:
            existing = load_manifest(profile)
        except ManifestError as e:
            click.echo(f"Warning: {e}; overwriting.")
        if existing is not None:
            click.echo(f"Updating existing deployment profile '{profile}'...")
            # Before the capture and the snapshot: both read the stored record,
            # and a legacy relative one has to name the file the operator just
            # named absolutely before either runs.
            _migrate_legacy_opencode_records(existing)
            _track_opencode_backup(existing)
            existing_opencode_paths = {
                artifact.path
                for artifact in getattr(existing, "artifacts", [])
                if artifact.kind == "opencode-config-backup"
            }
            manifest.artifacts.extend(
                artifact
                for artifact in getattr(existing, "artifacts", [])
                if artifact.kind == "opencode-config-backup" and artifact not in manifest.artifacts
            )
            # Before the snapshot and before deactivation rewrites the tool
            # config: a credential rotated by hand in the config since the last
            # apply exists only there, so a snapshot taken after the rewrite
            # would restore the stale value from the previous save.
            _capture_live_opencode_options(existing)
            _save_recovery_snapshot(existing, profile)
            recovery_saved = True
            _remove_deployment(existing)
            # A provider credential is deployment state, not command-line state:
            # the deactivate above rewrote the tool config without it, and the
            # new manifest is built from the flags. Carry it over -- but only
            # when the upstream identity matches, so credentials stay bound to
            # their destination. Legacy untagged state is treated as bound to
            # the existing manifest's upstream.
            existing_upstream = _upstream_identity(existing)
            new_upstream = _upstream_identity(manifest)
            for target, options in (existing.provider_options or {}).items():
                if target == "opencode":
                    # Older state is first bound to the existing deployment's own
                    # destination: a v1 binding was lowercased, so it is trusted
                    # only when the existing URL lost nothing to that. Only a
                    # binding re-established as v2 is compared with the new one.
                    if options.get("_upstream_v") != 2:
                        if not _binding_matches(
                            options, existing_upstream, _upstream_url(existing)
                        ):
                            continue
                        options = {**options, "_upstream": existing_upstream, "_upstream_v": 2}
                    if _binding_matches(options, new_upstream):
                        manifest.provider_options.setdefault(target, options)
                else:
                    manifest.provider_options.setdefault(target, options)

    except Exception as exc:
        recovery_detail = (
            f" Recovery snapshot: {recovery_manifest_path(profile)} is retained; "
            "no new owner was started."
            if recovery_saved
            else " No new owner was started."
        )
        raise click.ClickException(
            f"Failed to prepare deployment '{profile}': {exc}.{recovery_detail}"
        ) from exc

    try:
        try:
            _save_apply_manifest(manifest)
        except Exception:
            active_persistence_failed = True
            raise
        manifest.artifacts = [
            artifact for artifact in manifest.artifacts if artifact.kind == "opencode-config-backup"
        ] + install_supervisor(manifest, start=False)
        try:
            _save_apply_manifest(manifest)
        except Exception:
            active_persistence_failed = True
            raise
        _start_deployment(manifest)
        try:
            _activate_deployment_mutations(manifest)
        except Exception:
            active_persistence_failed = True
            raise
    except Exception as exc:
        cleanup_errors: list[Exception] = []
        try:
            _remove_deployment(
                manifest,
                restore_backup=True,
                preserve_opencode_paths=existing_opencode_paths,
            )
        except Exception as cleanup_exc:
            cleanup_errors.append(cleanup_exc)
        if not cleanup_errors and not active_persistence_failed and existing is not None:
            click.echo(f"Restoring previous deployment '{profile}'...")
            try:
                _restore_deployment(existing)
            except Exception as restore_error:
                raise click.ClickException(
                    f"Failed to install deployment '{profile}': {exc}; "
                    f"previous deployment restoration also failed: {restore_error}; "
                    f"recovery snapshot: {recovery_manifest_path(profile)}; "
                    f"run `headroom install recover --profile {profile}` after resolving "
                    "the failure"
                ) from exc
            _delete_recovery_snapshot(profile)

        def _recovery_detail() -> str:
            if recovery_saved:
                return (
                    f"; recovery snapshot: {recovery_manifest_path(profile)}; "
                    f"run `headroom install recover --profile {profile}` after removing "
                    "the new owner"
                )
            return ""

        cleanup_detail = ""
        if cleanup_errors:
            cleanup_detail = "; cleanup also failed: " + " | ".join(map(str, cleanup_errors))
        persistence_detail = (
            "; active manifest persistence failed; keep the recovery snapshot"
            if active_persistence_failed and recovery_saved
            else ""
        )
        if isinstance(exc, click.ClickException | click.Abort):
            if cleanup_errors or persistence_detail:
                raise click.ClickException(
                    f"Failed to install deployment '{profile}': {exc}"
                    f"{cleanup_detail}{persistence_detail}{_recovery_detail()}"
                ) from exc
            raise
        if cleanup_errors or persistence_detail:
            raise click.ClickException(
                f"Failed to install deployment '{profile}': {exc}"
                f"{cleanup_detail}{persistence_detail}{_recovery_detail()}"
            ) from exc
        raise click.ClickException(f"Failed to install deployment '{profile}': {exc}") from exc
    active_opencode_paths = {
        mutation.path
        for mutation in manifest.mutations
        if mutation.target == "opencode" and mutation.path
    }
    if any(
        artifact.kind == "opencode-config-backup"
        and not any(_same_opencode_file(artifact.path, path) for path in active_opencode_paths)
        for artifact in manifest.artifacts
    ):
        try:
            _restore_owned_opencode_backup(manifest, preserve_paths=active_opencode_paths)
            _save_apply_manifest(manifest)
        except Exception as exc:
            raise click.ClickException(
                f"Deployment '{profile}' is active, but OpenCode snapshot restoration failed: "
                f"{exc}. Backup ownership is retained in the deployment manifest; "
                "resolve the filesystem failure and retry install apply."
            ) from exc
    if recovery_saved:
        _delete_recovery_snapshot(profile)


def _echo_installed(manifest: DeploymentManifest, *, prefix: str = "Installed persistent") -> None:
    click.echo(
        f"{prefix} deployment '{manifest.profile}' "
        f"({manifest.preset}, runtime={manifest.runtime_kind}, scope={manifest.scope})."
    )
    click.echo(f"Health: {manifest.health_url}")
    if manifest.targets:
        click.echo(f"Targets: {', '.join(manifest.targets)}")


@install.command("apply")
@click.option(
    "--preset",
    type=click.Choice([preset.value for preset in InstallPreset]),
    default=InstallPreset.PERSISTENT_SERVICE.value,
    show_default=True,
    help="Persistent runtime preset to install.",
)
@click.option(
    "--runtime",
    type=click.Choice([runtime.value for runtime in RuntimeKind]),
    default=RuntimeKind.PYTHON.value,
    show_default=True,
    help="Runtime used to execute Headroom for service/task modes.",
)
@click.option(
    "--scope",
    type=click.Choice([scope.value for scope in ConfigScope]),
    default=ConfigScope.USER.value,
    show_default=True,
    help="Where to apply persistent configuration.",
)
@click.option(
    "--providers",
    "provider_mode",
    type=click.Choice([mode.value for mode in ProviderSelectionMode]),
    default=ProviderSelectionMode.AUTO.value,
    show_default=True,
    help="Target selection mode for direct tool configuration.",
)
@click.option(
    "--target",
    "targets",
    multiple=True,
    type=click.Choice(
        ["claude", "copilot", "codex", "aider", "cursor", "grok_build", "openclaw", "opencode"]
    ),
    help="Tool target to configure when --providers manual is used.",
)
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
@click.option(
    "--port",
    "-p",
    default=8787,
    envvar="HEADROOM_PORT",
    type=click.IntRange(1, 65535),
    show_default=True,
    help="Persistent proxy port (env: HEADROOM_PORT).",
)
@click.option(
    "--backend",
    default="anthropic",
    show_default=True,
    help="Proxy backend for the persistent runtime.",
)
@click.option(
    "--anyllm-provider",
    default=None,
    help="Provider for any-llm backends when --backend anyllm is used.",
)
@click.option("--region", default=None, help="Cloud region for Bedrock / Vertex style backends.")
@click.option(
    "--mode",
    "proxy_mode",
    default="cache",
    show_default=True,
    help="Proxy optimization mode. cache = delta-only compression at ~0 prefix-cache busts.",
)
@click.option("--memory", is_flag=True, help="Enable persistent memory in the proxy runtime.")
@click.option(
    "--telemetry",
    is_flag=True,
    help="Opt in to anonymous telemetry in the runtime (off by default).",
)
@click.option(
    "--no-telemetry",
    is_flag=True,
    help="Turn off local stats and the anonymous upload beacon in the runtime.",
)
@click.option(
    "--no-rate-limit",
    "no_rate_limit",
    is_flag=True,
    default=False,
    help=(
        "Disable the proxy's built-in rate limiter (default: 60 req/min). "
        "Recommended for always-on agentic targets (Claude Code, Codex) that "
        "burst above the default threshold. The flag is persisted in the "
        "deployment manifest so reinstalls don't silently reintroduce throttling."
    ),
)
@click.option(
    "--image",
    default="ghcr.io/headroomlabs-ai/headroom:latest",
    show_default=True,
    help="Docker image to use when runtime=docker or preset=persistent-docker.",
)
@click.option(
    "--no-http2",
    is_flag=True,
    help="Disable HTTP/2 in the persistent runtime (enabled by default).",
)
@click.option(
    "--code-aware/--no-code-aware",
    "code_aware",
    default=None,
    help=(
        "Enable/disable AST-based code compression in the persistent runtime. "
        "Requires the optional tree-sitter dependency: pip install headroom-ai[code]. "
        "Default: enabled, matching `headroom proxy`."
    ),
)
@click.option(
    "--intercept-tool-results",
    is_flag=True,
    help=(
        "Opt in to tool_result interceptors (ast-grep Read outliner, etc.) in the "
        "persistent runtime. This also selects the required canary rollout channel "
        "unless --env HEADROOM_ROLLOUT_CHANNEL=... is supplied."
    ),
)
@click.option(
    "--protect-tool-results",
    default=None,
    help=(
        "Comma-separated tool names whose results are never lossy-compressed in "
        "the persistent runtime, merged with the built-in defaults (e.g. Bash,WebFetch)."
    ),
)
@click.option(
    "--bedrock-profile",
    default=None,
    help="AWS profile name for Bedrock in the persistent runtime (default: use default credentials).",
)
@click.option(
    "--env",
    "extra_env",
    multiple=True,
    metavar="KEY=VALUE",
    help=(
        "Extra environment variable for the supervised process, e.g. "
        "--env HEADROOM_WORKSPACE_DIR=/path. Supervisors (launchd, systemd, cron) "
        "start with a bare environment and do not inherit the interactive shell's "
        "exports, so anything the runtime needs beyond the flags above must be set "
        "here. Repeatable. Values are stored in cleartext in the profile's "
        "manifest and runner scripts under ~/.headroom/deploy/<profile>/ "
        "(owner-only, not encrypted); see SECURITY.md before passing a provider "
        "API key this way."
    ),
)
def install_apply(
    preset: str,
    runtime: str,
    scope: str,
    provider_mode: str,
    targets: tuple[str, ...],
    profile: str,
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    proxy_mode: str,
    memory: bool,
    telemetry: bool,
    no_telemetry: bool,
    no_rate_limit: bool,
    image: str,
    no_http2: bool,
    code_aware: bool | None,
    intercept_tool_results: bool,
    protect_tool_results: str | None,
    bedrock_profile: str | None,
    extra_env: tuple[str, ...],
) -> None:
    """Install a persistent Headroom deployment."""

    if anyllm_provider and backend != "anyllm":
        click.echo(
            f"Warning: --anyllm-provider is ignored unless --backend anyllm "
            f"(got --backend {backend})."
        )

    if preset == InstallPreset.PERSISTENT_DOCKER.value:
        runtime = RuntimeKind.DOCKER.value

    parsed_env: dict[str, str] = {}
    for item in extra_env:
        if "=" not in item:
            raise click.ClickException(f"--env expects KEY=VALUE, got: {item!r}")
        key, _, value = item.partition("=")
        parsed_env[key] = value

    # Auto-carry upstream-routing overrides from the current environment so a
    # supervised runner forwards to the same gateway the interactive proxy would
    # (#2240). Explicit --env wins, so merge the captured vars underneath.
    combined_env = {**_capture_passthrough_env(os.environ), **parsed_env}
    # Extra OpenCode model specs are parsed when provider config is applied,
    # which runs after the new runtime starts, so reject a bad one up front.
    try:
        extra_models_from_env(combined_env)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--env") from exc

    manifest = _build_deployment_manifest(
        profile=profile,
        preset=preset,
        runtime=runtime,
        scope=scope,
        provider_mode=provider_mode,
        targets=targets,
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        proxy_mode=proxy_mode,
        memory=memory,
        telemetry=telemetry,
        no_telemetry=no_telemetry,
        no_rate_limit=no_rate_limit,
        image=image,
        no_http2=no_http2,
        code_aware=code_aware,
        intercept_tool_results=intercept_tool_results,
        protect_tool_results=protect_tool_results,
        bedrock_profile=bedrock_profile,
        extra_env=combined_env,
    )
    if (
        preset == InstallPreset.PERSISTENT_SERVICE.value
        and manifest.preset == InstallPreset.PERSISTENT_TASK.value
        and _is_windows()
    ):
        click.echo(
            "Warning: persistent-service is not supported on Windows because the "
            "Python runner cannot act as a Windows service. Falling back to "
            "persistent-task with Task Scheduler."
        )

    _apply_manifest(manifest)
    _echo_installed(manifest)


@main.command("deploy")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
@click.option(
    "--port",
    "-p",
    default=8787,
    envvar="HEADROOM_PORT",
    type=int,
    show_default=True,
    help="Persistent proxy port (env: HEADROOM_PORT).",
)
@click.option(
    "--backend",
    default="anthropic",
    show_default=True,
    help="Proxy backend for the persistent runtime.",
)
@click.option(
    "--anyllm-provider",
    default=None,
    help="Provider for any-llm backends when --backend anyllm is used.",
)
@click.option("--region", default=None, help="Cloud region for Bedrock / Vertex style backends.")
@click.option(
    "--mode",
    "proxy_mode",
    default="cache",
    show_default=True,
    help="Proxy optimization mode. cache = delta-only compression at ~0 prefix-cache busts.",
)
@click.option(
    "--scope",
    type=click.Choice([scope.value for scope in ConfigScope]),
    default=ConfigScope.USER.value,
    show_default=True,
    help="Where to apply persistent configuration.",
)
@click.option(
    "--providers",
    "provider_mode",
    type=click.Choice([mode.value for mode in ProviderSelectionMode]),
    default=ProviderSelectionMode.AUTO.value,
    show_default=True,
    help="Target selection mode for direct tool configuration.",
)
@click.option(
    "--target",
    "targets",
    multiple=True,
    type=click.Choice(["claude", "copilot", "codex", "aider", "cursor", "openclaw", "opencode"]),
    help="Tool target to configure when --providers manual is used.",
)
@click.option("--memory", is_flag=True, help="Enable persistent memory in the proxy runtime.")
@click.option(
    "--telemetry",
    is_flag=True,
    help="Opt in to anonymous telemetry in the runtime (off by default).",
)
@click.option(
    "--no-telemetry",
    is_flag=True,
    help="Turn off local stats and the anonymous upload beacon in the runtime.",
)
@click.option(
    "--image",
    default="ghcr.io/headroomlabs-ai/headroom:latest",
    show_default=True,
    help="Docker image to use when Docker is selected.",
)
@click.option(
    "--no-docker",
    is_flag=True,
    help="Use the native Python runtime even when Docker is installed.",
)
@click.option(
    "--no-http2",
    is_flag=True,
    help="Disable HTTP/2 in the persistent runtime (enabled by default).",
)
def deploy(
    profile: str,
    port: int,
    backend: str,
    anyllm_provider: str | None,
    region: str | None,
    proxy_mode: str,
    scope: str,
    provider_mode: str,
    targets: tuple[str, ...],
    memory: bool,
    telemetry: bool,
    no_telemetry: bool,
    image: str,
    no_docker: bool,
    no_http2: bool,
) -> None:
    """Deploy a turnkey local Headroom proxy and configure detected tools."""

    plan = _select_turnkey_plan(prefer_docker=not no_docker)
    click.echo(f"Selected {plan.preset} ({plan.runtime}): {plan.reason}")
    manifest = _build_deployment_manifest(
        profile=profile,
        preset=plan.preset,
        runtime=plan.runtime,
        scope=scope,
        provider_mode=provider_mode,
        targets=targets,
        port=port,
        backend=backend,
        anyllm_provider=anyllm_provider,
        region=region,
        proxy_mode=proxy_mode,
        memory=memory,
        telemetry=telemetry,
        no_telemetry=no_telemetry,
        image=image,
        no_http2=no_http2,
        supervisor_kind=plan.supervisor_kind,
        extra_base_env=plan.base_env,
    )
    _apply_manifest(manifest)
    _echo_installed(manifest, prefix="Deployed turnkey")


@install.command("status")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_status(profile: str) -> None:
    """Show persistent deployment status."""

    manifest = _require_manifest(profile)
    payload = probe_json(manifest.health_url.replace("/readyz", "/health"))
    healthy = probe_ready(manifest.health_url)
    # The health endpoint is the authoritative process signal. Detached runtimes
    # can outlive a missing/stale PID file (for example after cleanup or a
    # supervisor restart), while Docker's local CLI view can also be temporarily
    # unavailable. Never report a reachable, ready proxy as "stopped" (#3072).
    status = "running" if healthy else runtime_status(manifest)
    click.echo(f"Profile:    {manifest.profile}")
    click.echo(f"Preset:     {manifest.preset}")
    click.echo(f"Runtime:    {manifest.runtime_kind}")
    click.echo(f"Supervisor: {manifest.supervisor_kind}")
    click.echo(f"Scope:      {manifest.scope}")
    click.echo(f"Port:       {manifest.port}")
    click.echo(f"Status:     {status}")
    click.echo(f"Healthy:    {'yes' if healthy else 'no'}")
    if payload and isinstance(payload, dict):
        click.echo(f"Health URL: {manifest.health_url.replace('/readyz', '/health')}")
        # `config` may be a non-dict (null / string / list) if a different or
        # older service is answering on the port. `payload.get('config', {})`
        # only defaults on a MISSING key, so a present-but-non-dict value would
        # reach `.get('backend', ...)` and crash with AttributeError. Guard on
        # isinstance, mirroring wrap.py's _proxy_health_config.
        config = payload.get("config")
        anthropic_target = openai_target = "unknown"
        if isinstance(config, dict):
            anthropic_url = config.get("anthropic_api_url")
            if "anthropic_api_url" in config and (
                anthropic_url is None or isinstance(anthropic_url, str)
            ):
                anthropic_target = "configured" if anthropic_url else "default"
            openai_url = config.get("openai_api_url")
            if "openai_api_url" in config and (openai_url is None or isinstance(openai_url, str)):
                openai_target = "configured" if openai_url else "default"
        else:
            # Network health probes may intentionally omit credential-bearing
            # config. Missing information does not mean a target is unset.
            config = {}
        click.echo(f"Default backend:  {config.get('backend', manifest.backend)}")
        click.echo(f"Anthropic target: {anthropic_target}")
        click.echo(f"OpenAI target:    {openai_target}")


@install.command("start")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_start(profile: str) -> None:
    """Start a persistent deployment."""

    manifest = _require_manifest(profile)
    _reject_task_lifecycle(manifest, "start")
    if not probe_ready(manifest.health_url):
        _deactivate_deployment_mutations(manifest)
    _start_deployment(manifest)
    # ``not manifest.mutations`` alone skipped activation for every healthy,
    # normally-installed deployment -- which is precisely the population whose
    # stored env is stale. Re-apply when reconciliation has something to add.
    if probe_ready(manifest.health_url) and (not manifest.mutations or pending_tool_envs(manifest)):
        _activate_deployment_mutations(manifest)
    click.echo(f"Started deployment '{profile}'.")


@install.command("stop")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_stop(profile: str) -> None:
    """Stop a persistent deployment."""

    manifest = _require_manifest(profile)
    _reject_task_lifecycle(manifest, "stop")
    _deactivate_deployment_mutations(manifest)
    _stop_deployment(manifest)
    click.echo(f"Stopped deployment '{profile}'.")


@install.command("restart")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_restart(profile: str) -> None:
    """Restart a persistent deployment."""

    manifest = _require_manifest(profile)
    _reject_task_lifecycle(manifest, "restart")
    _deactivate_deployment_mutations(manifest)
    _stop_deployment(manifest)
    _start_deployment(manifest)
    _activate_deployment_mutations(manifest)
    click.echo(f"Restarted deployment '{profile}'.")


@install.command("recover")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_recover(profile: str) -> None:
    """Restore the retained recovery snapshot after a failed apply.

    Restores the manifest and the provider option store it was saved with, so
    OpenCode credentials come back with it: the snapshot's credential lives in
    a sidecar beside it, and copying the manifest alone restored a deployment
    with no key. Stop any owner the failed apply left behind first.
    """

    try:
        restored = restore_recovery_manifest(profile)
    except (ManifestError, OSError) as exc:
        raise click.ClickException(
            f"Failed to restore deployment '{profile}' from its recovery snapshot: {exc}. "
            "The active manifest was left untouched."
        ) from None
    if not restored:
        raise click.ClickException(
            f"No recovery snapshot for deployment '{profile}' at {recovery_manifest_path(profile)}."
        )

    # A failed apply removed the supervisor and stripped the provider config
    # from the tool files before it bailed, so the restored manifest alone is
    # not startable: `install start` would look for a service that is gone.
    # Put the supervisor and every provider back before the snapshot is spent,
    # and keep it when any of that fails -- it is then the only complete copy.
    try:
        manifest = load_manifest(profile)
        if manifest is None:
            raise ManifestError(f"deployment profile '{profile}' is missing after restore")
        _reject_task_lifecycle(manifest, "recover")
        manifest.artifacts = [
            artifact for artifact in manifest.artifacts if artifact.kind == "opencode-config-backup"
        ] + install_supervisor(manifest, start=False)
        _save_apply_manifest(manifest)
        _activate_deployment_mutations(manifest)
    except Exception as exc:
        raise click.ClickException(
            f"Restored deployment '{profile}' from {recovery_manifest_path(profile)} but could "
            f"not make it startable: {exc}. The recovery snapshot was retained; resolve the "
            "failure and retry."
        ) from None

    # The snapshot is spent only once the profile is startable again: leaving it
    # behind would let a later recovery restore a manifest the operator has
    # since moved away from.
    _delete_recovery_snapshot(profile)
    click.echo(
        f"Restored deployment '{profile}' from {recovery_manifest_path(profile)}, "
        "including its provider credential; start it with "
        f"`headroom install start --profile {profile}`."
    )


@install.command("remove")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_remove(profile: str) -> None:
    """Remove a persistent deployment and undo managed config."""

    manifest = _require_manifest(profile)
    try:
        _remove_deployment(manifest, restore_backup=True)
    except Exception as exc:
        raise click.ClickException(
            f"Failed to remove deployment '{profile}': cleanup failed: {exc}. "
            "The deployment manifest was retained; resolve the cleanup failure and retry."
        ) from exc
    click.echo(f"Removed deployment '{profile}'.")


@install.group("agent", hidden=True)
def install_agent() -> None:
    """Hidden runtime helpers used by persistent supervisors."""


@install_agent.command("run")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_agent_run(profile: str) -> None:
    """Run the persistent runtime in the foreground."""

    manifest = _require_manifest(profile)
    raise SystemExit(run_foreground(manifest))


_STARTUP_READY_TIMEOUT_SECONDS = 15


@install_agent.command("ensure")
@click.option("--profile", default="default", show_default=True, help="Deployment profile name.")
def install_agent_ensure(profile: str) -> None:
    """Ensure a persistent deployment is healthy, starting it when needed."""

    manifest = _require_manifest(profile)
    if runtime_status(manifest) == "running" and probe_ready(manifest.health_url):
        click.echo(f"Deployment '{profile}' is already healthy.")
        return
    with acquire_runtime_start_lock(manifest.profile) as acquired:
        if not acquired:
            click.echo(f"Deployment '{profile}' start is already in progress.")
            return
        # Double-check after acquiring the lock — another ensure may have
        # started the runtime while we waited for the lock.
        if runtime_status(manifest) == "running" and probe_ready(manifest.health_url):
            click.echo(f"Deployment '{profile}' is already healthy.")
            return
        if runtime_status(manifest) == "running":
            # Runtime exists but isn't ready yet — give it a grace period
            # before deciding it's wedged and restarting.
            if wait_ready(
                manifest, timeout_seconds=_STARTUP_READY_TIMEOUT_SECONDS, require_identity=True
            ):
                click.echo(f"Deployment '{profile}' is healthy.")
                return
            _deactivate_deployment_mutations(manifest)
            stop_runtime(manifest)
        else:
            _deactivate_deployment_mutations(manifest)
        _start_deployment(manifest, assume_start_lock=True)
        _activate_deployment_mutations(manifest)
    click.echo(f"Deployment '{profile}' is healthy.")
