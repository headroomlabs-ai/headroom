"""Filesystem storage backend for TOIN.

Stores TOIN patterns as a JSON file with atomic writes.
This is the default backend, matching the original toin.py behavior.

When ``store_version`` is given, the store is written to a
version-suffixed sibling (``toin.json`` -> ``toin.v3.json``) and the
unversioned path is only read, as the pre-upgrade layout. A released
reader that does not know the new version therefore never opens the new
file: rolling back loads the last pre-upgrade store instead of
reinterpreting keys under its old tenant resolver. A path that already
carries the version is written in place, so ``toin.json`` and
``toin.v3.json`` stay independent stores.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Case-sensitivity of the volume holding a TOIN store's parent directory,
# keyed by resolved parent. Measured once per directory per process; only
# measured results are cached, so an unclassifiable directory is retried.
_case_insensitive_volumes: dict[str, bool] = {}


# Bytes of a store read to settle ownership when the file exceeds the load
# limit. ``version`` and ``owner`` are written first, so this bounded prefix
# answers without parsing (or holding) the store.
_HEADER_PROBE_BYTES = 4096

# How long a publication waits for another writer's publication to finish.
# Publication only validates and renames, so a short wait is enough; running
# out means another process is stuck mid-publication, which is not evidence
# that the store is free.
_PUBLICATION_LOCK_TIMEOUT = 5.0
_PUBLICATION_LOCK_POLL = 0.02

# fcntl is Unix-only; Windows uses msvcrt.locking instead.
_fcntl: Any = None
if sys.platform != "win32":
    import fcntl as _fcntl


def _try_lock(fd: int) -> bool:
    """Take an exclusive advisory lock on ``fd`` without waiting."""
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _release_lock(fd: int) -> None:
    """Drop the advisory lock on ``fd``; the kernel does it if the process dies."""
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            _fcntl.flock(fd, _fcntl.LOCK_UN)
    except OSError:
        pass


def _header_field(prefix: str, key: str) -> str | None:
    """Value of a JSON string field in a store's leading bytes, else None.

    String ops rather than ``json`` (a truncated prefix is not valid JSON)
    and rather than ``re`` (project memory: ``no regexes``).
    """
    marker = f'"{key}"'
    index = prefix.find(marker)
    while index >= 0:
        rest = prefix[index + len(marker) :].lstrip()
        if rest.startswith(":"):
            rest = rest[1:].lstrip()
            if rest.startswith('"'):
                end = rest.find('"', 1)
                if end > 0:
                    return rest[1:end]
        index = prefix.find(marker, index + len(marker))
    return None


def _case_variant(name: str) -> str | None:
    """``name`` with one ASCII letter's case flipped, or None if it has none.

    Only an ASCII swap is safe: filesystems fold case one-to-one, while
    Python's ``str.upper()`` expands characters (``ß`` -> ``SS``), so a
    missing expanded spelling would look like a case-sensitive volume and
    a case-insensitive store would be disowned on restart.
    """
    for index, char in enumerate(name):
        if "a" <= char <= "z":
            return name[:index] + char.upper() + name[index + 1 :]
        if "A" <= char <= "Z":
            return name[:index] + char.lower() + name[index + 1 :]
    return None


def _volume_is_case_insensitive(parent: Path) -> bool | None:
    """Whether ``parent``'s volume treats case-variant spellings as one file.

    Returns True/False when measured and None when the directory could not
    be classified (the caller then keeps the exact spelling and the next
    call retries). No standard-library call reports this directly
    (``os.path.normcase`` is the identity on macOS, whose default volume is
    case-insensitive), so it is measured in two steps:

    1. Read-only: the names listed in the directory answer by themselves —
       two listed spellings are two entries (no folding), one listed
       spelling whose variant also resolves is one entry folded (insensitive)
       — no write, so a readable-but-unwritable store directory is still
       classified.
    2. Otherwise a probe file is created with ``tempfile.mkstemp``
       (exclusively, unpredictable name) and a case-variant of its name is
       checked. The unpredictable name matters: a predictable one could be
       pre-planted as a symlink by a local writer of the directory and the
       probe's write would follow it.

    Step 1 compares the *names listed in this directory*, never file
    identity. An insensitive volume lists one spelling per entry, so two
    listed spellings are two entries and the volume does not fold case.
    Identity cannot answer this: a local writer of the directory can create
    a hardlink under the variant spelling, a second entry that shares the
    inode, and ``os.path.samefile`` would call a case-sensitive volume
    insensitive — folding two proxies' owner identities into one store.
    """
    key = str(parent)
    if key in _case_insensitive_volumes:
        return _case_insensitive_volumes[key]
    try:
        names: set[str] | None = {child.name for child in parent.iterdir()}
    except OSError:
        # Unreadable directory: no read-only evidence, so the probe decides.
        names = None
    if names:
        for name in names:
            variant_name = _case_variant(name)
            if variant_name is None:
                continue  # spelling has no ASCII case to compare
            if variant_name in names:
                # Both spellings are listed, so they are two directory
                # entries: the volume does not fold case. Answer read-only --
                # falling through to the write probe would both waste the
                # evidence and fail on a readable-but-unwritable directory.
                _case_insensitive_volumes[key] = False
                return False
            else:
                # One spelling listed. It is the same entry on an insensitive
                # volume exactly when the other spelling resolves.
                if os.path.lexists(parent / variant_name):
                    # It resolved -- which means one entry on an insensitive
                    # volume only if the directory did not gain that spelling
                    # meanwhile. An entry created between the listing and this
                    # lookup is a second entry, and caching "insensitive" here
                    # would fold this proxy's own owner stamp and disown its
                    # store. Re-list to corroborate, else let the write probe
                    # decide.
                    try:
                        if {child.name for child in parent.iterdir()} != names:
                            break
                    except OSError:
                        return None
                    _case_insensitive_volumes[key] = True
                    return True
                # It did not resolve. One stale observation must not be cached:
                # an entry created (or renamed) between the listing and this
                # check leaves a case-insensitive directory looking sensitive,
                # and the cached verdict outlives the change -- the proxy then
                # rejects its own mixed-case store on load and cannot save new
                # learning until the process restarts. Re-list to corroborate,
                # and fall through to the write probe when the directory moved.
                try:
                    if {child.name for child in parent.iterdir()} != names:
                        break
                except OSError:
                    return None
                _case_insensitive_volumes[key] = False
                return False
    try:
        parent.mkdir(parents=True, exist_ok=True)
        fd, probe_name = tempfile.mkstemp(dir=parent, prefix=".headroom_case_probe_")
        os.close(fd)
        try:
            probe = parent / probe_name
            variant_name = _case_variant(probe.name)
            if variant_name is None:
                return None  # mkstemp name carries no case to compare
            result = os.path.lexists(probe.with_name(variant_name))
        finally:
            (parent / probe_name).unlink(missing_ok=True)
    except OSError:
        return None
    _case_insensitive_volumes[key] = result
    return result


def _store_present(path: Path) -> bool:
    """``Path.exists`` that raises when ``path`` cannot be checked.

    From Python 3.12, ``Path.exists`` returns False on any OSError, so an
    untraversable directory looks like a missing store. Only a missing entry
    means absent here; permission errors propagate so load() records the
    store as unread instead of letting a later save replace it.
    """
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _version_paths(path: Path, store_version: str) -> tuple[Path, Path | None]:
    """Return ``(versioned_write_path, base_rollback_path)``.

    ``toin.json`` + ``3.0`` -> write ``toin.v3.json``, rollback ``toin.json``.
    A path that already carries the version (``toin.v3.json``, or the
    extensionless ``toin.v3``) is written in place with no pre-upgrade
    source, so a caller who names the v3 file explicitly never doubles the
    version marker or reads another store's data.
    """
    major = store_version.split(".", 1)[0]
    versioned_marker = f".v{major}"
    versioned_suffix = f"{versioned_marker}{path.suffix}"
    # The version check is case-insensitive on every platform: Windows and
    # the default macOS volume spell one directory entry many ways, and
    # ``os.path.normcase`` is the identity on macOS, so it cannot be relied
    # on there. A POSIX file that merely happens to contain ``.v3`` in
    # another case is unaffected in practice — its owner identity folds the
    # same way, so owner and write target stay consistent per spelling.
    name = path.name.lower()
    if name.endswith(versioned_marker) or name.endswith(versioned_suffix.lower()):
        # The caller already named the versioned file (e.g. ``toin.v3.json``).
        # Write it in place and do not treat the unversioned sibling as a
        # pre-upgrade source: ``toin.json`` and ``toin.v3.json`` must stay
        # independent stores, otherwise opening ``toin.v3.json`` would import
        # the legacy ``toin.json`` store across namespaces.
        return path, None
    return path.with_name(f"{path.stem}{versioned_suffix}"), path


class FileSystemTOINBackend:
    """Filesystem-backed TOIN storage using atomic JSON writes.

    Characteristics:
    - Persists to a single JSON file
    - Atomic writes via temp file + rename (POSIX)
    - Creates parent directories on first save
    - Returns empty dict if file doesn't exist or is corrupted

    Args:
        path: Path to the JSON storage file.
        max_load_bytes: Maximum file size in bytes for loading and saving.
            None disables the limit.
        store_version: On-disk layout version. When set on an unversioned
            path, writes go to a version-suffixed sibling and ``path`` is read
            only as the pre-upgrade store. When the path already carries that
            version (``toin.v3.json``), it is written in place with no
            pre-upgrade source, keeping the two files independent. None keeps
            the unversioned single-file layout.
    """

    def __init__(
        self,
        path: str,
        *,
        max_load_bytes: int | None = None,
        store_version: str | None = None,
    ) -> None:
        self._path = Path(path)
        self._max_load_bytes = max_load_bytes
        self._pre_upgrade_path: Path | None = None
        self._loaded_pre_upgrade = False
        # Owner identity: the path the caller configured, before versioning.
        # Two backends configured at different paths (``toin.json`` and
        # ``toin.v3.json``) can derive to the same versioned write target;
        # stamping the owner lets save() refuse to clobber another proxy's
        # store instead of silently overwriting it. The parent directory is
        # canonicalized but the final filename is kept verbatim: an atomic
        # save replaces the file *at the configured name* (a symlink is
        # replaced, not followed), so the token must identify that name,
        # not the link target a previous store may have lived at. Whether the
        # identity folds case is decided per volume (see
        # ``_volume_is_case_insensitive``): on a case-insensitive volume a
        # case-only respelling of HEADROOM_TOIN_PATH is the same directory
        # entry and must stay one owner, while on a case-sensitive volume the
        # spellings are different files with different write targets and must
        # keep distinct owners. Computed lazily so construction stays
        # side-effect free.
        self._configured_path = self._path
        self._owner: Path | None = None
        self._store_version: str | None = None
        # Set when load() could not read the store (e.g. a permission error):
        # what is on disk is unknown, so save() must not replace it.
        self._read_blocked = False
        # Set when load() fell back to the pre-upgrade store because this
        # layout's store could not be opened. Restored read access alone does
        # not reconcile that history: memory holds the legacy snapshot only, so
        # save() stays guarded until a load actually reads the store.
        self._destination_unread = False
        # True when this process has read, or written, the owned destination.
        # A store published there later by another instance carries history
        # this process never loaded, so it must not be replaced either.
        self._destination_read = False
        # Set when load() found a versioned file configured in place
        # (``toin.v3.json``) absent: a ``toin.json`` backend derives the same
        # path, so the first publication must not replace a store it claims.
        self._publish_exclusive = False
        # Identity of the malformed destination load() found, if any. A
        # malformed file holds no history, so recovery may overwrite it — but
        # only while it is still the same file: another instance can publish a
        # valid store over it in the meantime.
        self._malformed_stamp: tuple[int, int, int] | None = None
        # Set when the migrated sibling could not be read at startup, not even
        # on retry. Its history is unknown but present, so writes must not be
        # rerouted to the configured name: that forks the store and loses what
        # was learned here.
        self._migrated_store_unreadable = False
        # Set when startup routed writes to the sibling because it could not be
        # read. The decision outlives the first successful read of that sibling:
        # it is only settled once this path's own history has been loaded and
        # verified, so a later save does not resume against the wrong store.
        self._sibling_routed_unreadable = False
        # True once a load actually parsed this path's history. Returning the
        # writes to the configured store without it would replace history this
        # process never saw.
        self._history_loaded = False
        if store_version:
            self.configure_version(store_version)

    def configure_version(self, store_version: str) -> None:
        """Apply TOIN's storage version to this backend without replacing it."""
        if self._store_version == store_version:
            return
        if self._store_version is not None:
            raise ValueError("TOIN backend already configured for a different version")
        self._store_version = store_version
        self._route_versioned_store(store_version)
        # Moving off the configured name only claims a destination that is
        # free or positively ours. An occupied one without this path's version
        # and owner stamp — a neighbor's ownerless legacy store included — is
        # another proxy's history: it is neither loaded nor replaced, and this
        # proxy keeps reading its own pre-upgrade store. A destination that
        # cannot be stat'ed (an untraversable directory raises on Python 3.11)
        # is left to load() and save(), whose errors the caller already guards.
        # The check is repeated in _read_path() and save(): the destination can
        # be claimed, or freed, at any point while this process runs.

    def _route_versioned_store(self, store_version: str) -> None:
        """Choose the write target and pre-upgrade source for ``store_version``."""
        self._path, self._pre_upgrade_path = _version_paths(self._configured_path, store_version)
        if self._pre_upgrade_path is not None:
            return
        # The configured name already carries the version (``toin.v3.json``).
        # It may still hold a pre-upgrade layout — an operator who pointed
        # HEADROOM_TOIN_PATH at a legacy file named like the new one — so the
        # write target is decided from what is on disk. The decision must not
        # depend on the configured file's presence: an operator who archives
        # the rollback copy after the first migration must land on the same
        # migrated store on restart, not open a fresh store at the configured
        # name.
        sibling = self._path.with_name(self._path.name + f".v{store_version.split('.', 1)[0]}")
        if self._migrated_store_exists(sibling):
            self._pre_upgrade_path = self._path
            self._path = sibling
            return
        if self._migrated_store_unreadable:
            # Unreadable is not absent: the sibling still holds this path's
            # migrated history, so the write target stays there and save() is
            # guarded by the destination state until a read succeeds.
            self._pre_upgrade_path = self._path
            self._path = sibling
            self._sibling_routed_unreadable = True
            return
        # An oversized sibling cannot be parsed under the load limit, but its
        # header is readable from a bounded prefix. Redirecting away from a
        # readable configured store requires positive evidence that the sibling
        # is our own migration: the header must name this configured path's
        # owner stamp. The version may fall outside the bounded prefix (a store
        # written with fields before ``version``), so ownership is the decisive
        # evidence. A readable header with missing evidence (an ownerless
        # ``export_patterns`` dump, an owner written outside the prefix, a
        # different proxy's token) is not ours — the configured store is
        # healthy, so it stays the write target instead of being displaced
        # behind a limit that then blocks every load and save. An unreadable
        # header is not a verdict: ownership is unknown, so the sibling stays
        # the write target with writes guarded until its owner can be read.
        # An absent configured path (archived after a migration) still lands on
        # the sibling by name: only a proxy configured at
        # ``toin.v3.json.v3`` itself could otherwise occupy it,
        # and save() refuses to rewrite a file over the limit, so no history is
        # forked or overwritten and the records are readable again once the
        # limit is raised.
        if self._oversized(sibling):
            header = self._store_header(sibling)
            if header is None:
                # The header could not be read, so ownership is unknown rather
                # than absent. Keep the likely migration as the write target
                # and guard the writes until load()/save() can read its owner;
                # treating it as ownerless would let the archive be overwritten
                # and the sibling's history surface only on the next restart.
                self._pre_upgrade_path = self._path
                self._path = sibling
                self._sibling_routed_unreadable = True
                return
            version, owner = header
            if self._header_is_ours(version, owner):
                self._pre_upgrade_path = self._path
                self._path = sibling
                return
            if isinstance(owner, str) and owner and owner != self._owner_token():
                # The header names another configured path: this sibling is
                # confirmed foreign, not an unverifiable migration. The
                # configured name stays the write target and its exclusive
                # creation leaves this store alone.
                return
            if not self._path.exists():
                self._pre_upgrade_path = self._path
                self._path = sibling
                return
        # Never overwrite an existing legacy store merely because of its name,
        # and never parse an oversized one at startup. Both redirect writes to
        # the sibling: the configured file is preserved untouched as the
        # rollback view (or an oversized archive), and fresh learning lands in
        # an ownership-checked sibling the next start rediscovers.
        #
        # An oversized store may in fact already be at this layout version —
        # its version cannot be checked without the parse the size limit
        # forbids. Redirecting then forks the history: the oversized original
        # keeps the older records and the sibling receives the new ones. That
        # is still strictly better than the alternative (every write refused,
        # all new learning lost on restart), and it is recoverable: once the
        # load limit is raised, moving the sibling aside lets the next start
        # read the original store again.
        if self._oversized(self._path) or self._probe_version(self._path) in ("1.0", "2.0"):
            self._pre_upgrade_path = self._path
            self._path = sibling

    def _configured_store_is_ours(self) -> bool:
        """True when the configured path holds this path's own current-layout store.

        Bounded ownership evidence: a version mismatch, an owner stamp that
        names another configured path, or a file too large to parse all
        answer False, so a neighbor's oversized store is never adopted.
        """
        if self._oversized(self._path) or self._probe_version(self._path) != self._store_version:
            return False
        return self._owner_matches(self._path)

    def _configured_path_token(self) -> str:
        """Owner token derived from the configured path, before versioning."""
        return self._owner_token()

    def _owner_matches(self, path: Path) -> bool:
        """True when ``path``'s stamp names this configured path as its owner.

        A store with no ``owner`` key predates the stamp and is not evidence
        of another configured path, so it matches.
        """
        try:
            if self._oversized(path):
                return False
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        except (OSError, ValueError, AttributeError):
            return False
        if not isinstance(existing, dict):
            return False
        owner = existing.get("owner")
        return not (isinstance(owner, str) and owner and owner != self._configured_path_token())

    def _oversized(self, path: Path) -> bool:
        """True when ``path`` exists but exceeds the configured load limit."""
        try:
            return self._max_load_bytes is not None and path.stat().st_size > self._max_load_bytes
        except OSError:
            return False

    def _store_header(self, path: Path) -> tuple[str | None, str | None] | None:
        """Read ``(version, owner)`` from a store's bounded header prefix.

        Bounded ownership evidence: at most :data:`_HEADER_PROBE_BYTES` are
        read, so a store too large to load is still identified without the
        parse the size limit forbids. ``None`` means the prefix could not be
        read at all (I/O or decode failure) — ownership is unknown, which is
        different from a readable header that simply carries no owner. A
        single failed open is retried once: an atomic republish by another
        process can clear it, while a persistent failure stays unknown.
        """
        for attempt in range(2):
            try:
                with open(path, encoding="utf-8") as f:
                    prefix = f.read(_HEADER_PROBE_BYTES)
            except (OSError, UnicodeDecodeError):
                if attempt:
                    return None
                continue
            return _header_field(prefix, "version"), _header_field(prefix, "owner")
        return None

    def _header_is_ours(self, version: str | None, owner: str | None) -> bool:
        """True when a bounded header identifies this configured path's store.

        The owner stamp is the decisive evidence: ``version`` may fall outside
        the bounded prefix when other fields are written before it, while the
        owner is still readable. A version that is visible and names another
        layout is not this path's current-layout store.
        """
        if owner != self._owner_token():
            return False
        return version is None or version == self._store_version

    def _probe_version(self, path: Path) -> str | None:
        """Read a store's layout version, or None when unreadable or oversized."""
        try:
            if self._oversized(path):
                return None
            with open(path, encoding="utf-8") as f:
                version: Any = json.load(f).get("version", "1.0")
                return version if isinstance(version, str) else None
        except (OSError, ValueError, AttributeError):
            return None

    def _migrated_store_exists(self, path: Path) -> bool:
        """True when ``path`` holds a store this configured path migrated.

        Positive evidence only: the expected layout version and this path's
        owner stamp, both written by every save the network performs. An
        ownerless sibling is a legacy store from a differently configured
        proxy and must be left alone, not adopted and rewritten.
        """
        for attempt in range(2):
            try:
                if self._oversized(path):
                    return False
                with open(path, encoding="utf-8") as f:
                    existing = json.load(f)
            except FileNotFoundError:
                return False
            except OSError:
                # A single failed open is not proof of absence: an atomic
                # republish by another process clears on retry. Only a second
                # failure marks the sibling unreadable for the caller.
                if attempt:
                    self._migrated_store_unreadable = True
                continue
            except (ValueError, AttributeError):
                return False
            self._migrated_store_unreadable = False
            break
        else:
            return False
        return (
            isinstance(existing, dict)
            and existing.get("version") == self._store_version
            and existing.get("owner") == self._owner_token()
        )

    def _fallback_owner_state(self, path: Path) -> str:
        """Classify a fallback file: ``ours``, ``foreign`` or ``unreadable``.

        A read error is not an ownership verdict: it says nothing about who
        owns the history, only that it is not available to this process.
        """
        if not _store_present(path):
            return "ours"  # nothing to read, so nothing to misattribute
        try:
            if self._oversized(path):
                return "unreadable"
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
        except (OSError, ValueError, UnicodeDecodeError, AttributeError):
            return "unreadable"
        if not isinstance(existing, dict):
            return "unreadable"
        owner = existing.get("owner")
        if isinstance(owner, str) and owner and owner != self._owner_token():
            return "foreign"
        return "ours"

    def _recheck_sibling_ownership(self) -> None:
        """Re-decide the write target once the migrated sibling can be read.

        Startup routed writes to the sibling only because it was unreadable
        then. When access returns, a sibling that is not this path's own
        migration is a neighbour's store: the healthy configured store keeps
        the writes, and the sibling is left untouched. Still unreadable
        (including an oversized sibling whose header cannot be read), or a
        readable oversized header without a visible owner, keeps the guard
        and the pending writes; a visible own or different owner settles it.
        """
        if not self._sibling_routed_unreadable or self._pre_upgrade_path is None:
            return
        if self._oversized(self._path):
            header = self._store_header(self._path)
            if header is None:
                return  # still unreadable: keep the writes guarded
            version, owner = header
            if self._header_is_ours(version, owner):
                self._sibling_routed_unreadable = False  # ours after all
                return
            if not (isinstance(owner, str) and owner and owner != self._owner_token()):
                # Missing ownership evidence is not a foreign verdict: this
                # path's own owner may lie outside the bounded prefix. Settling
                # here could return writes to an absent configured name and
                # fork the history, so keep the sibling guarded until the
                # header names a visible, different owner.
                return
            # A visible, different owner settles the oversized sibling as
            # foreign, falling through to the configured store below.
        else:
            if self._migrated_store_exists(self._path):
                self._sibling_routed_unreadable = False  # ours after all
                return
            if self._migrated_store_unreadable:
                # The sibling's ownership is unknown, so nothing here is settled:
                # the writes wait rather than landing on a store that may hold
                # this path's migrated history.
                return
        configured = self._pre_upgrade_path
        if not _store_present(configured):
            # A confirmed foreign sibling plus a confirmed-absent configured
            # store: no history waits anywhere, so the write target returns
            # and creates the store exclusively, leaving a concurrent
            # publisher's file (and the neighbour) untouched.
            self._return_to_configured_store(exclusive=True)
            return
        if not self._history_loaded:
            # This path's history was never loaded: the writes must not land
            # on a store whose contents are unknown.
            return
        if not self._configured_store_accepts_writes():
            # A configured store that still needs migrating (a pre-upgrade
            # layout) or that belongs to another configured path keeps the
            # blocked state: the migration is not settled, so both files stay
            # as they are and the pending writes wait for it.
            return
        self._return_to_configured_store()

    def _configured_store_accepts_writes(self) -> bool:
        """True when the configured store is this path's current-layout store."""
        configured = self._pre_upgrade_path
        if configured is None or self._oversized(configured):
            return False
        return self._probe_version(configured) == self._store_version and self._owner_matches(
            configured
        )

    def _return_to_configured_store(self, *, exclusive: bool = False) -> None:
        """Write to the configured store again.

        ``exclusive`` is for a configured path confirmed absent: the first
        publication then creates it without replacing anything a concurrent
        writer may have put there.
        """
        assert self._pre_upgrade_path is not None
        self._path, self._pre_upgrade_path = self._pre_upgrade_path, None
        self._destination_read = not exclusive
        self._destination_unread = False
        self._publish_exclusive = exclusive
        self._malformed_stamp = None
        self._migrated_store_unreadable = False
        self._sibling_routed_unreadable = False

    def _destination_state(self) -> str:
        """Classify the write target, retrying once when a read error is transient.

        A single failed open is not proof that the store is unreadable: an
        atomic republish by another process clears on retry, and treating it as
        permanently unreadable would guard the write target for the rest of the
        process's life. A persistent denial classifies ``unreadable`` on both
        attempts and keeps the guard.
        """
        state = self._classify_destination()
        if state == "unreadable":
            state = self._classify_destination()
        return state

    def _classify_destination(self) -> str:
        """Classify the write target: ours, foreign, absent, unreadable, malformed.

        Re-evaluated on every load and save: the destination can be free when
        the backend is built, claimed before the first load, or freed later.
        Only a store naming this layout version *and* this configured path's
        owner stamp is ours. ``unreadable`` (open/parse of the bytes failed with
        an OS error) is not evidence that the file is free: it may be another
        proxy's history this process simply cannot read, so it is treated like
        a foreign store. ``malformed`` (bytes readable, JSON invalid) holds no
        history either proxy can use, so it stays writable and does not hide
        the pre-upgrade store.
        """
        if self._pre_upgrade_path is None:
            return "absent"
        # A store the process cannot even stat propagates: load() records the
        # store as unread and save() refuses, as it does for any read error.
        if not _store_present(self._path):
            return "absent"
        if self._oversized(self._path):
            header = self._store_header(self._path)
            if header is None:
                # A failed header read is an I/O failure, not proof that the
                # store is ownerless or foreign: keep the write guard until
                # the owner can be read.
                return "unreadable"
            if self._header_is_ours(*header):
                return "ours"
            return "foreign"
        try:
            with open(self._path, encoding="utf-8") as f:
                existing = json.load(f)
        except OSError:
            return "unreadable"
        except (ValueError, UnicodeDecodeError):
            return "malformed"
        if not isinstance(existing, dict):
            return "malformed"
        owner = existing.get("owner")
        if isinstance(owner, str) and owner and owner != self._owner_token():
            return "foreign"
        if existing.get("version") == self._store_version and owner == self._owner_token():
            return "ours"
        return "foreign"

    def _path_stamp(self) -> tuple[int, int, int] | None:
        """Identity of the destination file: ``(size, mtime_ns, inode)``."""
        try:
            stat = self._path.stat()
        except OSError:
            return None
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    def _destination_claimed(self) -> bool:
        """True when the write target may hold history this backend must not replace."""
        return self._destination_state() in ("foreign", "unreadable")

    def _read_path(self, state: str) -> Path:
        """Path to load for a write target in ``state``."""
        if self._pre_upgrade_path is None or state == "ours":
            return self._path
        return self._pre_upgrade_path

    @property
    def path(self) -> Path:
        """Active write path."""
        return self._path

    @property
    def pre_upgrade_path(self) -> Path | None:
        """Read-only pre-upgrade store path, or None when the layout is unversioned."""
        return self._pre_upgrade_path

    @property
    def loaded_pre_upgrade(self) -> bool:
        """True when the last load read the pre-upgrade file, not this layout's."""
        return self._loaded_pre_upgrade

    def _owner_token(self) -> str:
        """Stable token identifying the configured path this backend owns.

        Derived from the caller-supplied path (before versioning), so every
        process pointed at the same configured path agrees, and two processes
        pointed at different configured paths disagree — except where the
        volume itself treats two spellings as one directory entry.
        """
        if self._owner is None:
            parent = self._configured_path.parent.resolve()
            identity = str(parent / self._configured_path.name)
            folded = _volume_is_case_insensitive(parent)
            if folded:
                identity = identity.lower()
                self._owner = Path(identity)
            elif folded is False:
                self._owner = Path(identity)
            else:
                # Directory could not be classified (e.g. blocked parent):
                # hash the exact spelling for this call only and leave the
                # identity unmemoized so a later call re-measures — a stamp
                # written under "unknown" must not outlive the measurement.
                return hashlib.sha256(identity.encode("utf-8", "surrogatepass")).hexdigest()
        return hashlib.sha256(str(self._owner).encode("utf-8", "surrogatepass")).hexdigest()

    def _redirect_to_sibling(self) -> None:
        """Write the versioned sibling, keeping the configured file as rollback."""
        major = (self._store_version or "").split(".", 1)[0]
        self._pre_upgrade_path = self._path
        self._path = self._path.with_name(f"{self._path.name}.v{major}")
        self._destination_read = False
        self._publish_exclusive = False
        self._malformed_stamp = None
        # What was just read is now the rollback view, so the redaction pass
        # that keeps raw legacy query text off disk applies to this file too.
        self._loaded_pre_upgrade = True

    def _publication_conflict(self) -> ValueError:
        """Error for a write target another instance claimed after this process loaded."""
        return ValueError(
            f"TOIN store {self._path} was published after this process started; "
            "refusing to overwrite history this process never loaded"
        )

    @contextlib.contextmanager
    def _publication_lock(self) -> Iterator[None]:
        """Serialize publication against other TOIN writers of the same store.

        Validating the destination and replacing it are two steps, and another
        writer's recovery can land in between, so the loser would erase a
        complete snapshot it never validated. Holding an exclusive advisory
        lock across both makes the pair atomic among cooperating writers: the
        one that wins publishes, the other revalidates the finished store and
        refuses. A lock that cannot be opened at all also refuses: without it
        the validation and the replacement are racy again, which is exactly
        what the lock exists to prevent.
        """
        lock_path = self._path.with_name(self._path.name + ".lock")
        try:
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as e:
            raise ValueError(
                f"TOIN store {self._path} cannot take its publication lock "
                f"({lock_path}): refusing to write without validating against "
                "other writers"
            ) from e
        try:
            deadline = time.monotonic() + _PUBLICATION_LOCK_TIMEOUT
            while not _try_lock(fd):
                if time.monotonic() >= deadline:
                    raise ValueError(
                        f"TOIN store {self._path} is being published by another "
                        "process; refusing to write without having validated it"
                    ) from None
                time.sleep(_PUBLICATION_LOCK_POLL)
            try:
                yield
            finally:
                _release_lock(fd)
        finally:
            os.close(fd)

    def _publish(self, tmp_path: str) -> None:
        """Publish under the store lock, so validation and replacement cannot race."""
        with self._publication_lock():
            self._publish_validated(tmp_path)

    def _publish_validated(self, tmp_path: str) -> None:
        """Publish the serialized store at the write target without clobbering a claim.

        The ownership checks ran before serialization, so a store another
        instance publishes in the meantime would be erased by ``os.replace``,
        which always overwrites. A destination this process never read is
        published by hard link instead: the kernel fails with
        ``FileExistsError`` rather than replacing whatever appeared, making the
        first publication atomic against another backend claiming the path, and
        the linked file is the complete snapshot (the temp file's own 0600
        mode included) — never an empty placeholder another backend would read
        as malformed and replace. ``os.replace`` cannot do this, and a
        create-then-fill fallback would expose a half-written store, so a
        filesystem without hard links refuses the publication instead.
        The same holds for a versioned file configured in place
        (``toin.v3.json``) that was absent at load, since a ``toin.json``
        backend derives that path. A destination this process read or wrote is
        replaced as before, as is a malformed one (it holds no readable
        history) and the unversioned layout (no other configured path can
        claim that file).
        """
        # Recovery from a malformed store may overwrite it, but not a store that
        # replaced it since load(): that one is a complete snapshot from another
        # writer, and erasing it would lose their history.
        if self._malformed_stamp is not None and self._malformed_stamp != self._path_stamp():
            raise self._publication_conflict() from None
        if not self._publish_exclusive and (
            self._pre_upgrade_path is None or self._destination_read
        ):
            Path(tmp_path).replace(self._path)
            self._malformed_stamp = None
            return
        if self._pre_upgrade_path is not None:
            state = self._destination_state()
            if state in ("ours", "foreign", "unreadable"):
                raise self._publication_conflict() from None
            if state == "malformed":
                Path(tmp_path).replace(self._path)
                self._malformed_stamp = None
                return
        try:
            os.link(tmp_path, self._path)
        except FileExistsError:
            raise self._publication_conflict() from None
        except OSError:
            raise ValueError(
                f"TOIN store {self._path} cannot be published atomically on this "
                "filesystem; refusing to write a store another process could "
                "observe half-written"
            ) from None
        try:
            Path(tmp_path).unlink()
        except OSError:
            pass
        self._malformed_stamp = None

    def _refuse_foreign_store(self) -> None:
        """Refuse to overwrite a store a different configured path owns.

        ``toin.json`` and an explicitly named ``toin.v3.json`` both derive to
        the same versioned write target. Whoever gets there first owns it; the
        second must not silently replace that history with its own. A file with
        no ``owner`` key predates this check and stays writable, so upgrades
        and the pre-upgrade rewrite path are unaffected.
        """
        if self._pre_upgrade_path is not None:
            # Versioned layout: the write target is ours only when it positively
            # carries this layout version and this configured path's owner stamp.
            # A store this process cannot read is not assumed free.
            if self._destination_claimed():
                raise ValueError(
                    f"TOIN store {self._path} is owned by a differently configured "
                    "path; refusing to overwrite another instance's history"
                )
            return
        if not self._path.exists():
            return
        try:
            with open(self._path) as f:
                existing = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            return
        if not isinstance(existing, dict):
            return
        owner = existing.get("owner")
        if isinstance(owner, str) and owner and owner != self._owner_token():
            raise ValueError(
                f"TOIN store {self._path} is owned by a differently configured "
                "path; refusing to overwrite another instance's history"
            )

    def load(self) -> dict[str, Any]:
        """Load TOIN data from the JSON file.

        Returns:
            Parsed JSON data, or empty dict if the file doesn't exist, is
            corrupt, or cannot be read. An unreadable store blocks later saves
            until a load succeeds, so history this process never saw is not
            replaced by what it learned since.
        """
        try:
            data = self._read_store()
        except OSError as e:
            self._read_blocked = True
            logger.warning("Failed to load TOIN data from %s: %s", self._path, e)
            return {}
        self._read_blocked = False
        return data

    def _read_store(self) -> dict[str, Any]:
        """Read the active store; OSError propagates to load()."""
        self._recheck_sibling_ownership()
        self._history_loaded = False
        destination_state = self._destination_state()
        # The guard mirrors the store this load actually read: reading the owned
        # destination reconciles its history, so no write guard is needed.
        self._destination_unread = destination_state == "unreadable"
        # Only the versioned layout has a destination another configured path
        # can claim; elsewhere this process always owns the file.
        self._destination_read = self._pre_upgrade_path is None or destination_state == "ours"
        self._publish_exclusive = (
            self._pre_upgrade_path is None
            and self._store_version is not None
            and not _store_present(self._path)
        )
        if self._pre_upgrade_path is None:
            # No sibling can claim this file, so classification reports "absent"
            # even when it is present. A file that does not parse as a store of
            # this layout holds no history, so recovery may overwrite it.
            self._malformed_stamp = (
                self._path_stamp()
                if _store_present(self._path) and not self._owner_matches(self._path)
                else None
            )
        else:
            self._malformed_stamp = self._path_stamp() if destination_state == "malformed" else None
        read_path = self._read_path(destination_state)
        self._loaded_pre_upgrade = (
            self._pre_upgrade_path is not None and read_path == self._pre_upgrade_path
        )
        if not _store_present(read_path):
            return {}

        try:
            if self._max_load_bytes is not None and read_path.stat().st_size > self._max_load_bytes:
                logger.warning(
                    "TOIN data file %s exceeds the configured load limit (%d bytes); "
                    "leaving it unchanged",
                    read_path,
                    self._max_load_bytes,
                )
                return {}
            with open(read_path) as f:
                data: dict[str, Any] = json.load(f)
                if not isinstance(data, dict):
                    logger.warning("Failed to load TOIN data from %s: not a JSON object", read_path)
                    return {}
                owner = data.get("owner")
                if isinstance(owner, str) and owner and owner != self._owner_token():
                    if read_path == self._path:
                        raise ValueError(
                            f"TOIN store {read_path} belongs to another configured path"
                        )
                    # A pre-upgrade fallback that names another configured path
                    # is that path's store: importing it would attribute its
                    # history here. The verdict comes from the parsed data, so
                    # a probe that raced with the denial cannot pass it through.
                    return {}
                self._history_loaded = True
                if read_path == self._path:
                    version = data.get("version", "1.0")
                    if (
                        self._pre_upgrade_path is None
                        and self._store_version is not None
                        and isinstance(version, str)
                        and version != self._store_version
                    ):
                        # The constructor's version probe could not read this
                        # file, so the legacy layout is only visible now. Keep
                        # it as the rollback view and write the versioned
                        # sibling instead of rewriting it in the new layout.
                        self._redirect_to_sibling()
                        return data
                    # The store appeared and was read: this process now holds
                    # its history, so the next save may replace it.
                    self._destination_read = True
                    self._publish_exclusive = False
                return data
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning("Failed to load TOIN data from %s: %s", read_path, e)
            return {}

    def save(self, data: dict[str, Any]) -> None:
        """Save TOIN data to the JSON file with atomic write.

        Uses a temporary file and rename to ensure atomicity.
        If the write fails, the original file is preserved.

        Args:
            data: Serialized TOIN data to persist.

        Raises:
            ValueError: The existing file or serialized data exceeds the size limit.
            OSError: If persistence fails, so the caller can retain pending changes.
        """
        # Access to the sibling can return between load() and this save.
        self._recheck_sibling_ownership()
        try:
            # A file skipped by load() must not be replaced with partial state.
            if (
                self._max_load_bytes is not None
                and self._path.exists()
                and self._path.stat().st_size > self._max_load_bytes
            ):
                raise ValueError(
                    f"Existing TOIN data file {self._path} exceeds the configured "
                    f"size limit ({self._max_load_bytes} bytes); refusing to overwrite it"
                )
            if self._read_blocked:
                raise ValueError(
                    f"TOIN store {self._path} could not be read at load; "
                    "refusing to overwrite history this process never loaded"
                )
            self._refuse_foreign_store()
            if self._destination_unread:
                # Access returned after startup, but the migrated store was
                # never read: writing now would replace it with a snapshot that
                # lacks its history. A load that reads it clears the guard.
                raise ValueError(
                    f"TOIN store {self._path} could not be read at load; "
                    "refusing to overwrite migrated history this process never loaded"
                )
            if not self._destination_read and self._destination_state() == "ours":
                # Another instance published this store after startup loaded its
                # own history. Its patterns were never read here, so the write
                # would drop them; a restart reconciles the two histories.
                raise ValueError(
                    f"TOIN store {self._path} was published after this process "
                    "started; refusing to overwrite history this process never loaded"
                )
            if self._store_version is not None:
                # Every versioned write carries its owner first, so the next
                # start recognises this store as its own and not a neighbor's
                # even from the bounded header prefix, and a caller-supplied
                # owner placed after large fields still lands inside it.
                owner = data["owner"] if "owner" in data else self._owner_token()
                data = {
                    "owner": owner,
                    **{key: value for key, value in data.items() if key != "owner"},
                }
            self._path.parent.mkdir(parents=True, exist_ok=True)

            fd, tmp_path = tempfile.mkstemp(dir=self._path.parent, prefix=".toin_", suffix=".tmp")
            try:
                # Stream compact JSON directly to the temp file. Building a
                # second multi-gigabyte string was the primary autosave RSS
                # spike reported in #2886.
                with open(fd, "w", newline="\n") as f:
                    json.dump(data, f, separators=(",", ":"))
                # Check actual bytes after flushing, before replacing a valid store.
                if (
                    self._max_load_bytes is not None
                    and Path(tmp_path).stat().st_size > self._max_load_bytes
                ):
                    raise ValueError(
                        f"Serialized TOIN data exceeds the configured size limit "
                        f"({self._max_load_bytes} bytes)"
                    )
                self._publish(tmp_path)
                # The destination now holds this process's own store.
                self._destination_read = True
                self._publish_exclusive = False
            except Exception:
                try:
                    Path(tmp_path).unlink()
                except OSError:
                    pass
                raise

        except OSError as e:
            logger.warning("Failed to save TOIN data to %s: %s", self._path, e)
            raise
