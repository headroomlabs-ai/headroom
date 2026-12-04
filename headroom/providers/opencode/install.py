"""OpenCode install-time helpers."""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from headroom import fsutil
from headroom.install.models import ConfigScope, DeploymentManifest, ManagedMutation, ToolTarget
from headroom.install.paths import opencode_config_path
from headroom.install.state import save_provider_options

from .config import (
    _inject_key_into_json,
    _parse_json_loose,
    extra_models_from_env,
    headroom_provider_entry,
    load_user_opencode_config,
    migrate_legacy_opencode_jsonc_backup,
    snapshot_opencode_config_if_unwrapped,
    strip_opencode_headroom_blocks,
)

# Options Headroom owns: the proxy URL always points at the local proxy, so a
# kept user option must never repoint it.
_PROXY_OWNED_OPTIONS = frozenset({"baseURL"})


logger = logging.getLogger(__name__)


def _canonicalize_url(raw: str) -> str:
    """Canonicalize a URL for upstream identity: lowercase scheme/hostname, preserve path case."""
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    default_port = {"http": 80, "https": 443}.get(scheme)
    hostname = parts.hostname
    if hostname is None:
        # Unparseable authority (e.g. an unbracketed IPv6 literal): keep it
        # verbatim so it never collides with a well-formed destination.
        netloc = (parts.netloc or "").lower()
    else:
        hostname = hostname.lower()
        # urlsplit strips the brackets off an IPv6 literal; put them back or
        # ``[::1]:8080`` and ``[::1:8080]`` collapse to the same authority.
        if ":" in hostname:
            hostname = f"[{hostname}]"
        try:
            port = parts.port
        except ValueError:
            port = None
        netloc = hostname
        if port is not None and port != default_port:
            netloc = f"{hostname}:{port}"
    if parts.username is not None:
        userinfo = parts.username
        if parts.password is not None:
            userinfo = f"{userinfo}:{parts.password}"
        netloc = f"{userinfo}@{netloc}"
    path = parts.path.rstrip("/")
    query = parts.query
    return urlunsplit((scheme, netloc, path, query, ""))


def _upstream_url(manifest: DeploymentManifest) -> str | None:
    """Resolve the saved URL using the proxy CLI's flag-over-env precedence."""
    args = manifest.proxy_args or []
    flag_url = None
    for i, arg in enumerate(args):
        if arg == "--openai-api-url" and i + 1 < len(args):
            flag_url = args[i + 1]
        elif arg.startswith("--openai-api-url="):
            flag_url = arg.split("=", 1)[1]
    url = flag_url or (manifest.base_env or {}).get("OPENAI_TARGET_API_URL")
    return url or None


def _upstream_identity(manifest: DeploymentManifest) -> str | None:
    """Return the normalized upstream URL, or None when no upstream is named."""
    url = _upstream_url(manifest)
    if url is None:
        return None
    return _canonicalize_url(url)


def _binding_matches(stored: dict[str, Any], identity: str | None, raw: str | None = None) -> bool:
    """Return True when stored options match the current upstream identity.

    v2: exact equality with canonical identity.
    v1 (_upstream present, no _upstream_v): case-insensitive match only when
        the current identity's path+query has no uppercase (nothing was lost).
    Legacy (no _upstream): bound to the deployment's own upstream.
    """
    raw_upstream = stored.get("_upstream")
    if raw_upstream is not None and not isinstance(raw_upstream, str):
        return False
    stored_upstream = raw_upstream if isinstance(raw_upstream, str) else None
    version = stored.get("_upstream_v")

    if stored_upstream is None:
        return identity is not None

    if version == 2:
        return stored_upstream == identity

    # v1: stored URL was fully lowercased
    if identity is None:
        return False
    if identity.lower() != stored_upstream:
        return False
    if raw is not None:
        parts = urlsplit(raw)
        if any(c.isupper() for c in parts.path) or any(c.isupper() for c in parts.query):
            return False
    return True


def _user_options(entry: Any) -> dict[str, Any]:
    """Return the user-owned options of a ``headroom`` provider entry."""
    if not isinstance(entry, dict):
        return {}
    options = entry.get("options")
    if not isinstance(options, dict):
        return {}
    return {k: v for k, v in options.items() if k not in _PROXY_OWNED_OPTIONS}


def _headroom_entry(data: dict[str, Any]) -> Any:
    """Return the ``headroom`` provider entry of a parsed config."""
    providers = data.get("provider")
    return providers.get("headroom") if isinstance(providers, dict) else None


def _stored_options(manifest: DeploymentManifest) -> dict[str, Any]:
    """Return the provider options kept in the deployment state.

    Only returns options when the stored upstream matches the current
    manifest's upstream. Legacy state without _upstream is treated as
    bound to this manifest's own upstream.
    """
    store = manifest.provider_options
    if not isinstance(store, dict):
        return {}
    stored = store.get(ToolTarget.OPENCODE.value)
    if not isinstance(stored, dict):
        return {}

    current_upstream = _upstream_identity(manifest)
    current_raw = _upstream_url(manifest)

    if not _binding_matches(stored, current_upstream, current_raw):
        if stored.get("_upstream") is not None:
            logger.warning(
                "Stored OpenCode credential was saved for a different upstream; "
                "set a new credential for this upstream (URLs redacted)"
            )
        return {}

    return {k: v for k, v in stored.items() if k not in ("_upstream", "_upstream_v")}


def _stored_entry(manifest: DeploymentManifest) -> dict[str, Any] | None:
    """Return the raw deployment-state entry for OpenCode, if any."""
    store = manifest.provider_options
    if not isinstance(store, dict):
        return None
    stored = store.get(ToolTarget.OPENCODE.value)
    return stored if isinstance(stored, dict) else None


def _stored_binding_rejected(manifest: DeploymentManifest) -> bool:
    """True when a recorded binding exists and names a different upstream.

    The credential in the ACTIVE config carries no upstream of its own: it was
    written by the install for whatever upstream was in effect then. When the
    state records a binding for another upstream, that config credential is
    that other upstream's -- recapturing it would hand it to the new
    destination and re-bless it as if the user had set it there.
    """
    stored = _stored_entry(manifest)
    if stored is None or stored.get("_upstream") is None:
        return False
    return not _binding_matches(stored, _upstream_identity(manifest), _upstream_url(manifest))


def _store_options(manifest: DeploymentManifest, options: dict[str, Any]) -> None:
    """Keep the provider options in the deployment state with upstream identity."""
    store = manifest.provider_options
    if not isinstance(store, dict):
        store = {}
        manifest.provider_options = store

    upstream = _upstream_identity(manifest)
    to_store = dict(options)
    if upstream is not None:
        to_store["_upstream"] = upstream
        to_store["_upstream_v"] = 2
    store[ToolTarget.OPENCODE.value] = to_store


def _capture_options(path: Path, manifest: DeploymentManifest) -> bool:
    """Mirror the credential from the config into the deployment state.

    Called before the provider entry is removed: the config is rewritten
    without it, so a key the user configured would be gone for the next
    activation. The active config is authoritative, not the previous state:
    a key the user deleted -- or never set -- must stay deleted, or the next
    activation resurrects it from the store. Only a config with no provider
    entry at all (already deactivated) leaves the store untouched.

    Returns True when the store changed and needs persisting.
    """
    if _upstream_url(manifest) is None:
        return False
    # The active credential was written for the upstream this deployment had
    # when it was applied. If the state still records a binding for a
    # different upstream, this deployment's saved URL changed: that credential
    # belongs to the old destination, so never recapture it as the new one.
    if _stored_binding_rejected(manifest):
        return False
    data = _parse_json_loose(fsutil.read_text(path, default=""))
    entry = _headroom_entry(data)
    if not isinstance(entry, dict):
        return False
    options = _user_options(entry)
    if options:
        _store_options(manifest, options)
        return True
    store = manifest.provider_options
    if isinstance(store, dict) and ToolTarget.OPENCODE.value in store:
        store.pop(ToolTarget.OPENCODE.value, None)
        return True
    return False


def build_install_env(*, port: int, backend: str) -> dict[str, str]:
    """Build the persistent install environment for OpenCode."""
    del backend
    del port
    return {}


def _absolute_config_path(path_text: str) -> Path:
    """The file a configured spelling names, symlinks and ``..`` included.

    The deployment records the file, not the spelling: a symlink can be
    retargeted between apply and remove, and ``..`` after a symlinked directory
    only names the right file once the link is followed. Recording the link
    would make teardown write into whatever it points at by then -- stripping a
    provider out of a config this deployment never touched, and restoring the
    backup over the file the apply actually wrote. Two spellings of one file are
    still one file for cleanup, which compares identity rather than text.
    """
    return Path(path_text).expanduser().resolve()


def configured_opencode_spelling() -> Path | None:
    """The absolute file an explicit override names, with its spelling intact.

    Neither links nor ``..`` are collapsed here: ``link/../opencode.json`` only
    names the file the operator meant once the directory link is followed, and
    collapsing lexically first lands somewhere else -- a migration that picks a
    different file than normal activation does. Only an absolute override
    counts: a relative one names a file through the current directory, which
    says nothing about which file an older record meant.
    """
    raw = (
        os.environ.get("OPENCODE_CONFIG", "").strip() or os.environ.get("OPENCODE_HOME", "").strip()
    )
    if not raw or not Path(raw).expanduser().is_absolute():
        return None
    return opencode_config_path()


def configured_opencode_path(*, require_absolute_env: bool = False) -> Path | None:
    """The config file an explicit override names, or None when none is set.

    ``require_absolute_env`` additionally demands that the value itself be
    absolute. A relative override names a file through the CURRENT directory:
    that decides what this run writes, but it is not evidence about what a
    stored relative record meant, so it must never migrate one.
    """
    if require_absolute_env:
        spelling = configured_opencode_spelling()
        return None if spelling is None else _absolute_config_path(str(spelling))
    raw = (
        os.environ.get("OPENCODE_CONFIG", "").strip() or os.environ.get("OPENCODE_HOME", "").strip()
    )
    if not raw:
        return None
    return _absolute_config_path(str(opencode_config_path()))


def _recorded_config_path(path_text: str) -> Path:
    """The absolute file a deployment recorded, or a refusal worth reading.

    A record written from a relative ``OPENCODE_CONFIG`` only named a file
    through the directory the install ran in. Reusing it elsewhere writes some
    other file -- and, during recovery, spends the snapshot doing it -- so the
    operator has to name the real path instead of us guessing.
    """
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path
    raise RuntimeError(
        f"the OpenCode config path recorded for this deployment is relative ({path_text!r}); "
        "set OPENCODE_CONFIG (or OPENCODE_HOME) to the absolute path of that file and retry"
    )


def _managed_config_path(manifest: DeploymentManifest) -> Path:
    """The config file this deployment manages.

    An explicit ``OPENCODE_CONFIG`` or ``OPENCODE_HOME`` decides, because the
    operator naming a location outranks anything recorded. A restart does not
    necessarily inherit the shell that first applied the deployment -- a
    watchdog recovery or a supervised start resolves the default path instead
    -- so without one, the deployment's own records decide; re-resolving the
    default there manages a different file and the saved models reappear in the
    wrong config.

    Paths are recorded absolute: a relative one cannot be followed from another
    directory, and ``_recorded_config_path`` refuses rather than write the wrong
    file.
    """
    explicit = configured_opencode_path()
    if explicit is not None:
        return explicit
    for mutation in getattr(manifest, "mutations", []) or ():
        if mutation.target == ToolTarget.OPENCODE.value and mutation.path:
            return _recorded_config_path(mutation.path)
    owned = [
        _recorded_config_path(item.path)
        for item in getattr(manifest, "artifacts", []) or ()
        if item.kind == "opencode-config-backup" and item.path
    ]
    # Activation replaced the records before this runs, so a recovery started
    # without the installing shell's OPENCODE_CONFIG had nothing left to point
    # it at the custom file -- and wrote the provider into the default config
    # instead. The owned backups name the files this deployment configured; the
    # one that still holds a pre-install backup is the file OpenCode reads from
    # that profile. A deployment that never had one keeps the resolved path.
    with_backup = [
        path for path in owned if path.with_name(path.name + ".headroom-backup").exists()
    ]
    if len(with_backup) == 1:
        return with_backup[0]
    if len(owned) == 1:
        return owned[0]
    return _absolute_config_path(str(opencode_config_path()))


def apply_provider_scope(manifest: DeploymentManifest) -> ManagedMutation | None:
    """Apply OpenCode provider-scope configuration when requested."""
    if manifest.scope != ConfigScope.PROVIDER.value:
        return None

    config_file = _managed_config_path(manifest)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    backup_file = config_file.with_name(config_file.name + ".headroom-backup")
    migrate_legacy_opencode_jsonc_backup(config_file, backup_file)
    snapshot_opencode_config_if_unwrapped(config_file, backup_file)

    if config_file.exists():
        content = fsutil.read_text(config_file)
        data = load_user_opencode_config(content, config_file)
    else:
        data = {}

    # Extra models come from the manifest, not the file: every re-apply first
    # reverts (restoring the pre-install backup) and then replaces the whole
    # `headroom` entry, so ids hand-added there do not survive. A manifest
    # without base_env (None) must not fall back to the process env: a
    # scheduled restart does not run in the shell that ran `install apply`,
    # and the shell's specs are not part of the deployment.
    extra_models = extra_models_from_env(manifest.base_env or {})
    entry = headroom_provider_entry(manifest.port, extra_models)

    # OpenCode sends the provider's apiKey to the proxy, which forwards it to
    # the upstream. The credential belongs to the user, so keep it -- but only
    # when the deployment names the upstream, and only the credential: Headroom
    # owns npm, name, baseURL and models. It is read from the config and from
    # the deployment state, which holds it across the deactivate/activate
    # cycle that rewrites the config without it.
    if _upstream_url(manifest) is not None:
        # A binding recorded for a DIFFERENT upstream wins over the active
        # config: that config credential belongs to the old destination, so it
        # must not be recaptured for (and re-blessed as) the new one. Checking
        # the old binding BEFORE reading the config is what keeps the drop
        # across a restart.
        active_options = (
            {} if _stored_binding_rejected(manifest) else _user_options(_headroom_entry(data))
        )
        preserved = {**_stored_options(manifest), **active_options}
        if preserved:
            entry["options"] = {**preserved, **entry["options"]}
            _store_options(manifest, preserved)
        elif _stored_binding_rejected(manifest):
            # The rejected old credential was the only source; do not leave a
            # stale binding in the state after dropping it.
            store = manifest.provider_options
            if isinstance(store, dict):
                store.pop(ToolTarget.OPENCODE.value, None)

    provider = {"headroom": entry}
    data = _inject_key_into_json(data, "provider", provider)

    config_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return ManagedMutation(
        target=ToolTarget.OPENCODE.value,
        kind="json-block",
        path=str(config_file),
    )


def restore_opencode_backup(config_path: str, backup_path: str) -> None:
    """Restore the owned OpenCode snapshot, if it still exists."""
    path = _recorded_config_path(config_path)
    backup_file = _recorded_config_path(backup_path)
    migrate_legacy_opencode_jsonc_backup(path, backup_file)
    if backup_file.exists():
        shutil.copy2(backup_file, path)
        backup_file.unlink()


def revert_provider_scope(
    mutation: ManagedMutation,
    manifest: DeploymentManifest,
    *,
    restore_backup: bool = True,
) -> None:
    """Undo OpenCode provider-scope configuration.

    Final removal restores the pre-install snapshot when available. Temporary
    deactivation removes only the managed provider and retains that snapshot.
    """
    if not mutation.path:
        return
    path = _recorded_config_path(mutation.path)
    backup_file = path.with_name(path.name + ".headroom-backup")
    migrate_legacy_opencode_jsonc_backup(path, backup_file)
    # Keep the credential before the provider entry goes away, and persist the
    # capture before the strip: the live config is the only place the key
    # exists, so a crash between the strip and the caller's next save would
    # lose it for good. Only the store is published, never the manifest: doing
    # that here would also persist the mutation records this rollback is about
    # to remove, and a retry would read them back and skip provider setup. If
    # the store cannot be written, abort before stripping -- the config keeps
    # the only copy.
    if _capture_options(path, manifest) and not save_provider_options(manifest):
        raise RuntimeError(
            f"the OpenCode credential in {path} could not be persisted before "
            "deactivation; the live config was left untouched"
        )
    if restore_backup and backup_file.exists():
        try:
            restore_opencode_backup(str(path), str(backup_file))
            return
        except OSError:
            pass
    if not path.exists():
        return
    content = fsutil.read_text(path)
    data = _parse_json_loose(content)
    providers = data.get("provider")
    if isinstance(providers, dict) and "headroom" in providers:
        providers.pop("headroom")
        if not providers:
            data.pop("provider", None)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
        return
    cleaned = strip_opencode_headroom_blocks(content)
    if cleaned != content.strip():
        path.write_text(cleaned + "\n", encoding="utf-8", newline="\n")
    elif not data and not content.strip():
        path.unlink(missing_ok=True)
