"""Persistence helpers for deployment manifests."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from .models import ArtifactRecord, DeploymentManifest, ManagedMutation, iso_utc_now
from .paths import (
    OWNER_ONLY_DIR_MODE,
    OWNER_ONLY_FILE_MODE,
    POSIX_MODES_ENFORCED,
    chmod_owner_only,
    deploy_root,
    manifest_path,
    profile_root,
    recovery_manifest_path,
)

logger = logging.getLogger(__name__)


class ManifestError(Exception):
    """A deployment manifest exists on disk but could not be parsed."""


def _atomic_write_text(path: Path, data: str) -> None:
    """Write ``data`` to ``path`` atomically.

    The payload is written to a temporary file in the same directory, flushed and
    fsynced, then moved into place with :func:`os.replace` (an atomic rename on
    both POSIX and Windows). A crash between truncate and full write therefore
    leaves either the previous file or the complete new one on disk, never a
    truncated manifest.

    The file is owner-only. ``manifest.base_env`` holds whatever
    ``headroom install --env KEY=VALUE`` was given, and that is the supported
    way to hand a provider API key to a supervised proxy (supervisors start
    from a bare environment), so the manifest must be assumed to contain
    secrets. :func:`tempfile.mkstemp` already creates the temporary file 0600
    and :func:`os.replace` carries that mode across, but the chmod is explicit
    so the guarantee survives a future rewrite of this function and is pinned
    by a test rather than inherited by accident.
    """
    directory = path.parent
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        chmod_owner_only(tmp_path, OWNER_ONLY_FILE_MODE)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _provider_options_path(path: Path) -> Path:
    """Sidecar holding the provider option store for a manifest at ``path``."""
    return path.with_name(path.name + ".provider-options.json")


# The store's bytes before a publication replaced them. A publish renames the
# store into place first, so a manifest rename that fails -- or a process that
# dies between the two -- leaves the previous store only here. Restoring it is a
# rename, not another write, so a rollback cannot fail for the reason the
# publish did; when even that fails the file stays put and the pair is still
# recoverable by hand.
_PREVIOUS_OPTIONS_SUFFIX = ".previous"


def _previous_options_path(options_target: Path) -> Path:
    """Where the store's pre-publication bytes are retained during a commit."""
    return options_target.with_name(options_target.name + _PREVIOUS_OPTIONS_SUFFIX)


def _manifest_json(manifest: DeploymentManifest) -> str:
    """Serialize the manifest in the on-disk format older CLIs can still read.

    ``provider_options`` is deliberately left out. A CLI built before it does
    ``DeploymentManifest(**payload)`` with no tolerance for extra keys, so
    writing the field raises ``TypeError: unexpected keyword argument
    'provider_options'`` on every saved profile after a rollback -- even one
    that never used OpenCode. The tolerant reader is no help in that direction.
    The store therefore lives in a sidecar file beside the manifest, which an
    older CLI simply never looks at.
    """
    payload = asdict(manifest)
    payload.pop("provider_options", None)
    return json.dumps(payload, indent=2) + "\n"


def _write_provider_options(path: Path, manifest: DeploymentManifest) -> None:
    """Persist the provider option store beside the manifest, or clear it."""
    target = _provider_options_path(path)
    options = manifest.provider_options
    if not options:
        target.unlink(missing_ok=True)
        return
    _atomic_write_text(target, json.dumps(options, indent=2) + "\n")


def _read_provider_options(path: Path, manifest: DeploymentManifest) -> None:
    """Attach the provider option store written beside the manifest, if any."""
    target = _provider_options_path(path)
    if not target.exists():
        return
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        logger.warning(
            "Ignoring unreadable provider option store %s: %s. Provider settings "
            "must be set again.",
            target,
            e,
        )
        return
    if not isinstance(data, dict):
        logger.warning("Ignoring malformed provider option store %s", target)
        return
    manifest.provider_options = data


def _narrow_profile_root(root: Path) -> None:
    """Make a deployment profile directory owner-only.

    ``exist_ok=True`` leaves a pre-existing directory's mode alone, and a
    profile created before owner-only modes is 0755, so narrow it on every save
    rather than only at creation.

    Not fatal, unlike the runner script: the manifest itself is created through
    ``mkstemp``, which is 0600 from birth, so a directory that could not be
    narrowed weakens the outer layer without exposing the file. Warn rather
    than abandon a deployment over it.
    """
    if not chmod_owner_only(root, OWNER_ONLY_DIR_MODE) and POSIX_MODES_ENFORCED:
        logger.warning(
            "Deployment profile directory %s is not owner-only; the "
            "manifest inside it is still 0o%o, but other local users can "
            "list the directory.",
            root,
            OWNER_ONLY_FILE_MODE,
        )


def _stage_text(path: Path, data: str) -> Path:
    """Write ``data`` to an owner-only temp file beside ``path`` and return it.

    Staging is separate from publishing so a pair of files can be written once
    each, fully and fsynced, before either is renamed into place: a failure
    while staging -- a full disk, say -- then leaves both targets untouched.
    """
    directory = path.parent
    fd, tmp_name = tempfile.mkstemp(dir=directory, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        chmod_owner_only(tmp_path, OWNER_ONLY_FILE_MODE)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def _commit_pair(path: Path, manifest_text: str, options_text: str | None) -> None:
    """Publish a manifest and its option store as one unit, or leave both alone.

    The two files are read independently, so a mixed pair -- a new manifest with
    the previous options, or the reverse -- is a deployment whose credential is
    silently wrong. Both payloads are staged first, then renamed store-first. A
    failed manifest rename puts the store back to the bytes that were there, so
    every interruption leaves the previous complete pair on disk.

    The rollback is a rename of bytes copied aside before the store was
    replaced, not a second write: the usual reason a publish fails -- a full or
    read-only filesystem -- is also the reason a rollback write would fail, and
    a rollback that fails leaves the previous store nowhere. If even the rename
    fails, the copy stays at ``<store>.previous`` beside the manifest that was
    never replaced, which is the previous pair recoverable by hand.
    """
    options_target = _provider_options_path(path)
    retained_target = _previous_options_path(options_target)
    staged_manifest: Path | None = None
    staged_options: Path | None = None
    retained: Path | None = None
    published = False
    try:
        # Both payloads are staged before either is published, and a failure
        # while staging the second must not strand the first: the temp files are
        # cleaned in the same ``finally`` that cleans a failed publish.
        staged_manifest = _stage_text(path, manifest_text)
        if options_text is not None:
            staged_options = _stage_text(options_target, options_text)
        previous_options = (
            options_target.read_text(encoding="utf-8") if options_target.exists() else None
        )
        if previous_options is not None:
            # Retained BEFORE the store is replaced: from here on the previous
            # store survives an interrupted publish, a failed rollback, or a
            # process that dies between the two renames.
            retained = _stage_text(retained_target, previous_options)
            os.replace(retained, retained_target)
            retained = retained_target
        if staged_options is None:
            options_target.unlink(missing_ok=True)
        else:
            os.replace(staged_options, options_target)
            staged_options = None
        try:
            os.replace(staged_manifest, path)
            staged_manifest = None
            published = True
        except BaseException as publish_error:
            if previous_options is None:
                options_target.unlink(missing_ok=True)
            elif retained is not None:
                try:
                    os.replace(retained, options_target)
                    retained = None
                except OSError as rollback_error:
                    # OSError, not a new type: non-strict callers already treat
                    # a failed publish as "keep going on the pair that is on
                    # disk", and that pair is still recoverable from here.
                    raise OSError(
                        f"the OpenCode option store at {options_target} could not be restored "
                        f"after a failed manifest publish; its previous bytes are retained at "
                        f"{retained_target}"
                    ) from rollback_error
            else:  # pragma: no cover - retention above is unconditional
                _atomic_write_text(options_target, previous_options)
            raise publish_error
    finally:
        for staged in (staged_manifest, staged_options):
            if staged is not None:
                staged.unlink(missing_ok=True)
        if published and retained is not None:
            retained.unlink(missing_ok=True)
        elif not published and retained is None:
            retained_target.unlink(missing_ok=True)


def _manifest_options_text(manifest: DeploymentManifest) -> str | None:
    """The option store's on-disk text, or None when there is nothing to store."""
    options = manifest.provider_options
    if not isinstance(options, dict) or not options:
        return None
    return json.dumps(options, indent=2) + "\n"


def _save_manifest_at(
    path: Path,
    manifest: DeploymentManifest,
    *,
    strict: bool,
    owner_only_dir: bool = False,
) -> None:
    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    if owner_only_dir:
        _narrow_profile_root(root)
    manifest.updated_at = iso_utc_now()
    try:
        # The manifest and its option store are one record. A stop captures the
        # credential and then strips it from the live tool config, so publishing
        # the manifest without the store -- or the store without the manifest --
        # silently pairs a credential with the wrong deployment.
        _commit_pair(path, _manifest_json(manifest), _manifest_options_text(manifest))
    except OSError:
        if strict:
            raise
        logger.warning("Cannot save deployment manifest: %s — continuing without persistence", path)


def save_manifest(manifest: DeploymentManifest) -> None:
    """Persist a deployment manifest to disk.

    The write is atomic so an interrupted save (SIGKILL, system restart, OOM)
    cannot leave a truncated ``manifest.json`` behind. Gracefully handles
    read-only filesystems by logging a warning instead of crashing.

    The profile directory and the manifest are owner-only: ``base_env`` carries
    whatever ``headroom install --env`` was given, which is the supported way to
    hand a provider API key to a supervised proxy. See
    :data:`headroom.install.paths.OWNER_ONLY_DIR_MODE`.
    """
    try:
        _save_manifest_at(
            manifest_path(manifest.profile), manifest, strict=False, owner_only_dir=True
        )
    except OSError as e:
        logger.warning("Cannot save deployment manifest: %s — continuing without persistence", e)


def save_manifest_strict(manifest: DeploymentManifest) -> None:
    """Persist a manifest and propagate errors when recovery depends on it."""

    _save_manifest_at(manifest_path(manifest.profile), manifest, strict=True, owner_only_dir=True)


def save_provider_options(manifest: DeploymentManifest) -> bool:
    """Persist the provider option store alone, without publishing the manifest.

    A deactivation captures the credential from the live config and then strips
    it from that config, so the capture has to be durable before the strip.
    Publishing the whole manifest there would also publish the mutation records
    the rollback is about to remove: a retry then reads them back, believes the
    providers are already configured, and skips their setup. This writes the
    store against the manifest already on disk instead.

    Returns False when the store could not be written; the caller must not
    strip anything it alone holds the only copy of.
    """
    path = manifest_path(manifest.profile)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_provider_options(path, manifest)
    except OSError as e:
        logger.warning("Cannot save provider options: %s — continuing without persistence", e)
        return False
    return True


def save_recovery_manifest(manifest: DeploymentManifest) -> None:
    """Persist an inactive, complete snapshot for failed deployment recovery."""

    _save_manifest_at(recovery_manifest_path(manifest.profile), manifest, strict=True)


def restore_recovery_manifest(profile: str = "default") -> bool:
    """Restore the retained recovery snapshot over the active manifest.

    The snapshot is not self-contained: its credential store sits in a sidecar
    beside it, because ``manifest.json`` itself has to stay in the on-disk
    format older CLIs can parse. Copying the snapshot file by hand therefore
    restored the deployment with no ``provider_options`` and left OpenCode
    unauthenticated. This publishes both, as one unit, so a recovery is either
    complete or leaves the active profile exactly as it was.

    Returns False when there is no snapshot. The snapshot is parsed first: a
    corrupt one must not overwrite the active manifest.
    """
    source = recovery_manifest_path(profile)
    if not source.exists():
        return False
    try:
        manifest_text = source.read_text(encoding="utf-8")
        _manifest_from_payload(json.loads(manifest_text))
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as e:
        raise ManifestError(
            f"recovery snapshot for deployment '{profile}' is corrupt ({source}): {e}"
        ) from e
    source_options = _provider_options_path(source)
    options_text = source_options.read_text(encoding="utf-8") if source_options.exists() else None

    target = manifest_path(profile)
    target.parent.mkdir(parents=True, exist_ok=True)
    # A failed pair leaves the ACTIVE manifest and store as they were -- not the
    # restored manifest with the failed apply's credential, which no rollback
    # path can tell apart from a good one.
    _commit_pair(target, manifest_text, options_text)
    return True


def delete_recovery_manifest(profile: str = "default") -> None:
    """Delete an inactive recovery snapshot when its transaction is complete."""

    path = recovery_manifest_path(profile)
    path.unlink(missing_ok=True)
    options_path = _provider_options_path(path)
    options_path.unlink(missing_ok=True)
    # A commit that failed after replacing the store leaves the previous bytes
    # beside it; that copy holds the same credential and must not outlive the
    # record it belonged to.
    _previous_options_path(options_path).unlink(missing_ok=True)


# The Docker image org moved from a personal repo to the project org. The old
# ``ghcr.io/chopratejas/headroom`` repo is frozen at 0.27.0, so a manifest that
# still pins it silently runs ~5 minor versions behind the CLI with no drift
# signal (#2426). Rewrite it to the org repo on load, preserving the tag.
_DEPRECATED_IMAGE_REPO = "ghcr.io/chopratejas/headroom"
_CURRENT_IMAGE_REPO = "ghcr.io/headroomlabs-ai/headroom"


def _migrate_deprecated_image(image: Any) -> Any:
    """Rewrite the retired ``chopratejas`` Docker repo to the org repo (#2426)."""
    if isinstance(image, str) and image.startswith(_DEPRECATED_IMAGE_REPO):
        migrated = _CURRENT_IMAGE_REPO + image[len(_DEPRECATED_IMAGE_REPO) :]
        logger.info("Migrating deployment image from retired repo %s to %s", image, migrated)
        return migrated
    return image


_MANIFEST_FIELDS = frozenset(item.name for item in fields(DeploymentManifest))


def _manifest_from_payload(payload: dict[str, Any]) -> DeploymentManifest:
    """Build a manifest from its decoded JSON, migrating the retired image repo.

    Fields this build does not know are dropped with a warning instead of
    raising: a manifest written by a newer CLI (``provider_options``, and every
    field after it) has to stay readable, or rolling the CLI back turns every
    saved profile -- including profiles that never used the newer setting --
    into an unreadable one. Nothing is lost that this build could have
    enforced; it simply rewrites the file without the fields it cannot honour.
    """
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object, got {type(payload).__name__}")
    for key in [key for key in payload if key not in _MANIFEST_FIELDS]:
        logger.warning(
            "Ignoring unknown field %r in deployment manifest %r: this CLI is older "
            "than the file (written by a newer version?). The field is kept out of "
            "the profile until the newer CLI writes it again.",
            key,
            payload.get("profile"),
        )
        payload.pop(key)
    payload["mutations"] = [ManagedMutation(**item) for item in payload.get("mutations", [])]
    payload["artifacts"] = [ArtifactRecord(**item) for item in payload.get("artifacts", [])]
    if "image" in payload:
        payload["image"] = _migrate_deprecated_image(payload["image"])
    return DeploymentManifest(**payload)


def load_manifest(profile: str = "default") -> DeploymentManifest | None:
    """Load a deployment manifest when present."""

    path = manifest_path(profile)
    if not path.exists():
        return None
    # A present-but-corrupt manifest (partial write, hand-edit, schema drift)
    # must not crash callers with a raw traceback — every install lifecycle
    # command and the auto-run `init hook ensure` route through here. Raise a
    # typed error so callers can report cleanly or degrade gracefully.
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ManifestError(
            f"deployment profile '{profile}' could not be read ({path}): {e}. "
            "Check the file's permissions and that it is UTF-8."
        ) from e
    try:
        loaded = _manifest_from_payload(json.loads(text))
    except (ValueError, TypeError) as e:
        raise ManifestError(f"deployment profile '{profile}' is corrupt ({path}): {e}") from e
    _read_provider_options(path, loaded)
    return loaded


def list_manifests() -> list[DeploymentManifest]:
    """Load all deployment manifests under the deployment root."""

    root = deploy_root()
    if not root.exists():
        return []

    manifests: list[DeploymentManifest] = []
    for candidate in sorted(root.glob("*/manifest.json")):
        try:
            text = candidate.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            logger.warning(
                "Skipping unreadable deployment manifest %s: %s. Check the file's "
                "permissions and that it is UTF-8.",
                candidate,
                e,
            )
            continue
        try:
            loaded = _manifest_from_payload(json.loads(text))
        except (ValueError, TypeError) as e:
            logger.warning(
                "Skipping corrupt deployment manifest %s: %s. Fix or delete the file to "
                "restore that profile.",
                candidate,
                e,
            )
            continue
        _read_provider_options(candidate, loaded)
        manifests.append(loaded)
    return manifests


def delete_manifest(profile: str = "default") -> None:
    """Delete the full deployment profile state if present."""

    root = profile_root(profile)
    if root.exists():
        shutil.rmtree(root)
