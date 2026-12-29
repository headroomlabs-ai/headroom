"""Persistence helpers for deployment manifests."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click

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


def _manifest_json(manifest: DeploymentManifest) -> str:
    return json.dumps(asdict(manifest), indent=2) + "\n"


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
        _atomic_write_text(path, _manifest_json(manifest))
    except OSError:
        if strict:
            raise
        logger.warning("Cannot save deployment manifest: %s — continuing without persistence", path)


def _stored_profile(path: Path) -> str | None:
    """Return the ``profile`` recorded in the manifest at ``path``, if readable."""

    try:
        stored = json.loads(path.read_text(encoding="utf-8")).get("profile")
    except (OSError, ValueError, AttributeError):
        return None
    return stored if isinstance(stored, str) else None


def _refuse_alias_of_other_profile(manifest: DeploymentManifest) -> None:
    """Refuse a save that a trailing dot would aim at another profile's directory.

    Windows drops a trailing dot, so "demo." and "demo" share a directory. A
    legacy "demo." manifest may keep rewriting itself; any other manifest that
    lands on it must not.
    """

    if not manifest.profile.endswith("."):
        return
    stored = _stored_profile(manifest_path(manifest.profile))
    if stored is not None and stored != manifest.profile:
        raise click.ClickException(
            f"Invalid profile name '{manifest.profile}': it would overwrite profile '{stored}'"
        )


def _refuse_alias_delete(profile: str) -> None:
    """Refuse to delete, under a dotted spelling, a directory that is not that profile's."""

    if profile.endswith(".") and _stored_profile(manifest_path(profile)) != profile:
        raise click.ClickException(f"Invalid profile name '{profile}': no such dotted profile")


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
    _refuse_alias_of_other_profile(manifest)
    try:
        _save_manifest_at(
            manifest_path(manifest.profile), manifest, strict=False, owner_only_dir=True
        )
    except OSError as e:
        logger.warning("Cannot save deployment manifest: %s — continuing without persistence", e)


def save_manifest_strict(manifest: DeploymentManifest) -> None:
    """Persist a manifest and propagate errors when recovery depends on it."""

    _refuse_alias_of_other_profile(manifest)
    _save_manifest_at(manifest_path(manifest.profile), manifest, strict=True, owner_only_dir=True)


def save_recovery_manifest(manifest: DeploymentManifest) -> None:
    """Persist an inactive, complete snapshot for failed deployment recovery."""

    _save_manifest_at(recovery_manifest_path(manifest.profile), manifest, strict=True)


def delete_recovery_manifest(profile: str = "default") -> None:
    """Delete an inactive recovery snapshot when its transaction is complete."""

    recovery_manifest_path(profile).unlink(missing_ok=True)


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


def _manifest_from_payload(payload: dict[str, Any]) -> DeploymentManifest:
    """Build a manifest from decoded JSON, applying legacy image and mode migrations."""
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object, got {type(payload).__name__}")
    payload["mutations"] = [ManagedMutation(**item) for item in payload.get("mutations", [])]
    payload["artifacts"] = [ArtifactRecord(**item) for item in payload.get("artifacts", [])]
    if "image" in payload:
        payload["image"] = _migrate_deprecated_image(payload["image"])
    # Mode is represented by the proxy argument generated from ``proxy_mode``.
    # Older manifests also exported it through the supervisor environment,
    # creating two competing runtime inputs. Remove only the matching derived
    # copy; a different or mode-less environment value remains an explicit input.
    base_env = payload.get("base_env")
    proxy_mode = payload.get("proxy_mode")
    if (
        isinstance(base_env, dict)
        and proxy_mode is not None
        and base_env.get("HEADROOM_MODE") == proxy_mode
    ):
        base_env.pop("HEADROOM_MODE", None)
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
        manifest = _manifest_from_payload(json.loads(text))
    except (ValueError, TypeError) as e:
        raise ManifestError(f"deployment profile '{profile}' is corrupt ({path}): {e}") from e
    # A dotted name reaches this directory only through Windows dropping the dot.
    # Honour it for the legacy profile that was stored under exactly that name,
    # never for another profile whose directory it happens to alias.
    if profile.endswith(".") and manifest.profile != profile:
        return None
    return manifest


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
            manifests.append(_manifest_from_payload(json.loads(text)))
        except (ValueError, TypeError) as e:
            logger.warning(
                "Skipping corrupt deployment manifest %s: %s. Fix or delete the file to "
                "restore that profile.",
                candidate,
                e,
            )
    return manifests


def delete_manifest(profile: str = "default") -> None:
    """Delete the full deployment profile state if present."""

    root = profile_root(profile)
    if root.exists():
        _refuse_alias_delete(profile)
        shutil.rmtree(root)
