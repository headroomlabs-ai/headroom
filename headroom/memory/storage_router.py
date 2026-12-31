"""Per-project memory storage routing.

Fixes the "memories bleed across projects" bug (GH #462) by giving each
workspace a physically isolated SQLite database file. Cross-project bleed
becomes structurally impossible: the wrong DB is simply not open during
a request.

Three storage modes:

* ``PROJECT`` (default): one DB per resolved project. The project is
  identified from explicit request signals or client working-directory
  context, including Claude Code / Codex ``<env>`` and pi ``<cwd>`` blocks.
* ``USER``: one DB per ``x-headroom-user-id`` (no project axis).
* ``GLOBAL``: a single DB shared across everything. Matches the pre-fix
  behaviour and is preserved so users can still reach memories written
  before the fix landed.

A ``BackendRouter`` owns an LRU cache of open ``LocalBackend`` instances
keyed by their on-disk path so that repeated requests for the same
project hit a warm backend. The cache is bounded to keep file-handle
and embedder-index pressure predictable.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from headroom.memory.backends.local import LocalBackend, LocalBackendConfig
from headroom.memory.storage_paths import graph_db_path, guard_memory_db_path

logger = logging.getLogger(__name__)


# Known prefixes that mark a working-directory line inside a client's
# ``<env>`` / ``<environment>`` system-prompt block. Ordered so that the
# most specific / most recent client format is tried first. Matched with
# literal line-start checks after trimming — no regex.
_CWD_PREFIXES: tuple[str, ...] = (
    "Primary working directory:",  # Claude Code (current)
    "Working directory:",  # Claude Code (older) / Codex
    "cwd:",  # Generic / debug format
)

# Whitelist of characters allowed in on-disk basenames. Anything else is
# collapsed to a single ``-``. Kept as an explicit set instead of a
# regex character-class so the sanitiser stays trivially auditable.
_BASENAME_ALLOWED: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


# How long a resolved git common dir is trusted before it is re-walked, and
# how many resolved directories are remembered. The walk itself is cheap
# (one in-process ``.git`` probe per ancestor — no subprocess, no PATH), but
# it is still worth memoising because one request resolves once and long-lived
# sessions re-resolve the same directory every turn. Entries expire so that a
# directory which *becomes* a repository mid-session (``git init`` inside a
# parent checkout, adding a nested repo, checking out a submodule) starts
# resolving to its own key within the TTL instead of keeping the parent's
# project store for the life of the process (GH #4712 review).
_GIT_COMMON_DIR_TTL_SECONDS = 30.0
_GIT_COMMON_DIR_MAX_ENTRIES = 512
_git_common_dir_cache: OrderedDict[str, tuple[float, str | None]] = OrderedDict()
_git_common_dir_lock = threading.Lock()
_git_common_dir_stats = {"hits": 0, "misses": 0}


def _git_common_dir_cache_clear() -> None:
    """Drop every memoised common dir. Test/app hygiene, not a request path."""
    with _git_common_dir_lock:
        _git_common_dir_cache.clear()
        _git_common_dir_stats["hits"] = 0
        _git_common_dir_stats["misses"] = 0


def _git_common_dir_cache_info() -> dict[str, int | float]:
    """Cache counters, mirroring ``functools.lru_cache``'s ``cache_info``."""
    with _git_common_dir_lock:
        return {
            **_git_common_dir_stats,
            "currsize": len(_git_common_dir_cache),
            "maxsize": _GIT_COMMON_DIR_MAX_ENTRIES,
            "ttl_seconds": _GIT_COMMON_DIR_TTL_SECONDS,
        }


# Git's own metadata files are one line. Reading without a bound lets a caller
# who controls the checkout point ``.git``/``commondir`` at a huge or special
# file; the walk runs synchronously on the request path, so that stalls other
# requests and can exhaust proxy memory.
_GIT_METADATA_READ_LIMIT = 4096


def _read_metadata(path: Path) -> str:
    """Read at most ``_GIT_METADATA_READ_LIMIT`` bytes of a git metadata file."""
    with open(path, "rb") as handle:
        return handle.read(_GIT_METADATA_READ_LIMIT).decode("utf-8", errors="replace")


def _walk_git_common_dir(resolved_dir: str) -> str | None:
    """Walk ``resolved_dir``'s ancestors for the repository's common git dir.

    The uncached walk behind :func:`_git_common_dir`; see that function for
    the semantics. Split out so the cache and the filesystem logic each stay
    readable, and so tests can exercise the walk directly.
    """
    current = Path(resolved_dir)
    for _ in range(128):
        dot_git = current / ".git"
        try:
            if dot_git.is_dir():
                # Linked-worktree gitdirs carry ``commondir`` (relative to the
                # gitdir); absence means this IS the common dir.
                commondir_file = dot_git / "commondir"
                if commondir_file.is_file():
                    text = _read_metadata(commondir_file)
                    target = text.strip()
                    if target:
                        return str((dot_git / target).resolve())
                return str(dot_git.resolve())
            if dot_git.is_file():
                # ``gitdir: <path>`` — absolute, or relative to this work tree.
                text = _read_metadata(dot_git)
                line = next(
                    (ln.strip() for ln in text.splitlines() if ln.strip().startswith("gitdir:")),
                    "",
                )
                target = line.removeprefix("gitdir:").strip()
                if not target:
                    return None
                gitdir = (current / target).resolve() if not os.path.isabs(target) else Path(target)
                if not gitdir.is_dir():
                    return None
                commondir_file = gitdir / "commondir"
                if commondir_file.is_file():
                    text = _read_metadata(commondir_file)
                    inner = text.strip()
                    if inner:
                        return str((gitdir / inner).resolve())
                return str(gitdir)
        except OSError:
            return None
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def _git_common_dir(resolved_dir: str) -> str | None:
    """Common git dir of the repository containing ``resolved_dir``.

    Mirrors ``git rev-parse --path-format=absolute --git-common-dir``
    without spawning git: walk up from ``resolved_dir`` for a ``.git``
    entry. A ``.git`` *directory* (or its ``commondir`` file when the
    directory is a linked-worktree gitdir) identifies the shared common
    dir; a ``.git`` *file* (``gitdir: <path>``) re-points the search at
    the worktree / submodule gitdir, where ``commondir`` splits it away
    from the main checkout.

    Returns ``None`` when ``resolved_dir`` is not inside a git work tree
    on this host (or anything is unreadable / nested past ~128 levels) —
    the caller falls back to the cwd key (GH #4712 fallback rule).

    Results are memoised per resolved directory with a
    ``_GIT_COMMON_DIR_TTL_SECONDS`` freshness window, so the proxy pays
    one filesystem walk per distinct project per window rather than one
    per request, while a directory that becomes (or stops being) a
    repository mid-session is picked up within that window instead of
    being pinned to the old answer for the process lifetime. The walk has
    no cheap exact validation — confirming the answer is still current
    means re-walking the same ancestry — so the TTL is the invalidation
    policy rather than an optimisation.
    """
    now = time.monotonic()
    with _git_common_dir_lock:
        entry = _git_common_dir_cache.get(resolved_dir)
        if entry is not None and now - entry[0] < _GIT_COMMON_DIR_TTL_SECONDS:
            _git_common_dir_cache.move_to_end(resolved_dir)
            _git_common_dir_stats["hits"] += 1
            return entry[1]
    value = _walk_git_common_dir(resolved_dir)
    with _git_common_dir_lock:
        _git_common_dir_stats["misses"] += 1
        _git_common_dir_cache[resolved_dir] = (now, value)
        _git_common_dir_cache.move_to_end(resolved_dir)
        while len(_git_common_dir_cache) > _GIT_COMMON_DIR_MAX_ENTRIES:
            _git_common_dir_cache.popitem(last=False)
    return value


@lru_cache(maxsize=512)
def _main_worktree_basename(git_common_dir: str) -> str:
    """Readable project label for a git-keyed repository.

    The common dir of the main checkout is ``<repo>/.git``, so its
    parent's basename is the repository directory name; a linked
    worktree's gitdir (``<main>/.git/worktrees/<name>``) collapses to the
    same label via ``commondir`` already resolving to ``<main>/.git``.
    A submodule's gitdir lives under ``<main>/.git/modules/`` at a path
    mirroring its work-tree location, so a submodule at ``vendor/lib``
    has common dir ``<main>/.git/modules/vendor/lib``: the label is the
    last segment (``lib``), not an intermediate one — matching what the
    user would call the project.
    """
    path = Path(git_common_dir).resolve()
    if path.name == ".git":
        return path.parent.name or "git-project"
    parts = path.parts
    # ``<main>/.git/modules/<name>`` for a top-level submodule and
    # ``<main>/.git/modules/vendor/lib`` for a nested one. Walk to the
    # deepest ``modules`` segment so a repo that itself lives under a
    # directory called ``.git`` still labels on the right submodule.
    for index in range(len(parts) - 1, 0, -1):
        if parts[index] == "modules" and parts[index - 1] == ".git":
            return path.name or "git-project"
    return path.parent.name or "git-project"


class MemoryStorageMode(str, Enum):
    """Physical layout for the on-disk memory store."""

    PROJECT = "project"
    USER = "user"
    GLOBAL = "global"


@dataclass(frozen=True)
class ProjectKeyStrategy:
    """How a resolved directory becomes a project key (GH #4712).

    ``mode`` selects between the two strategies:

    * ``"cwd"`` (default): hash the resolved working directory itself —
      today's behaviour. Distinct directories (including two linked
      worktrees of one repository, or the repo root and a subdirectory)
      get distinct memory DBs.
    * ``"git"``: hash the repository's *common git dir* instead. The main
      checkout, every linked worktree, and every subdirectory of the work
      tree share one DB per repository, which is what users expect a
      "project" to be. Submodules and nested repositories resolve to
      their own git dir, matching git itself.

    ``"git"`` falls back to the ``"cwd"`` key whenever the resolved
    directory is not inside a readable git work tree on this host — a
    plain directory, a remote/container client path that does not exist
    on the proxy machine, or a work tree whose `.git` files cannot be
    read. Nothing errors; those callers keep exactly today's key.
    """

    mode: str = "cwd"

    def __post_init__(self) -> None:
        if self.mode not in ("cwd", "git"):
            raise ValueError(f"project key strategy must be 'cwd' or 'git', got {self.mode!r}")


@dataclass
class RequestContext:
    """The slice of request state the router needs to resolve a project.

    Built fresh per request at the provider-handler seam. Stays small so
    handlers do not pay for memory routing on requests that never touch
    the memory pipeline.
    """

    headers: Mapping[str, str]
    system_prompt: str
    base_user_id: str
    project_root_override: str | None = None
    # GH #4712: strategy the resolver keys resolved cwds with. ``None``
    # means ``cwd`` (today's behaviour); handlers set it from
    # ``ProxyConfig.memory_project_key_strategy`` so CCR scoping, Codex
    # project resolution, and the memory router all agree on one key.
    key_strategy: ProjectKeyStrategy | None = None


@dataclass(frozen=True)
class ResolvedScope:
    """The outcome of project resolution for one request.

    Carried back to the caller so injected memory blocks can advertise
    their provenance (Fix C in the original design) and so structured
    logs can be tagged with the same key the DB uses.
    """

    mode: MemoryStorageMode
    db_path: Path | None
    display_name: str  # human-readable label, e.g. project basename
    project_key: str | None  # stable hash, None for USER/GLOBAL


@dataclass
class BackendRouterConfig:
    """Configuration for ``BackendRouter``.

    Attributes:
        mode: Storage mode (PROJECT / USER / GLOBAL).
        root_dir: Filesystem root under which mode-specific subdirectories
            are created.
        global_db_path: Path used for ``GLOBAL`` mode. Defaults to the
            legacy ``<root_dir>/memory.db`` so memories written before
            the per-project fix landed remain reachable via
            ``--memory-storage=global``.
        max_open_backends: LRU cap on simultaneously-open backends.
        backend_config_template: Template ``LocalBackendConfig`` to clone
            for each backend; only ``db_path`` / ``graph_db_path`` differ
            per project.
        project_key_strategy: How a resolved directory becomes a project
            key (GH #4712). ``cwd`` (default) hashes the directory —
            today's behaviour. ``git`` hashes the repository's common
            git dir so linked worktrees and subdirectories of one repo
            share one memory DB; non-git or non-local paths fall back to
            the cwd key.
        unresolved_project_fallback: Behavior when ``mode`` is PROJECT but
            ``ProjectResolver.resolve()`` returns ``None`` (no header, no
            CLI override, no ``cwd:`` in system prompt).

            - ``"empty"`` (default, fail-closed): refuse to load any
              memory for this request — return a sentinel scope whose
              ``project_key`` is ``None`` and whose mode stays PROJECT.
              The memory handler treats this as "no memory available"
              and skips injection. Prevents the silent cross-project
              pooling that surfaced on 2026-05-26 (an entry from a
              prior TAM-550 session was misread as a live instruction
              inside an unrelated thread).
            - ``"global"`` (legacy opt-in): fall back to GLOBAL. ALL
              unresolved-project traffic across ALL clients/projects
              pools into one DB. Cross-project leak vector; opt in
              only if you understand the trade-off.
    """

    mode: MemoryStorageMode
    root_dir: Path
    global_db_path: Path
    max_open_backends: int = 16
    backend_config_template: LocalBackendConfig = field(default_factory=LocalBackendConfig)
    project_key_strategy: ProjectKeyStrategy = field(default_factory=ProjectKeyStrategy)
    unresolved_project_fallback: str = "empty"


class ProjectResolver:
    """Resolve a request to a (key, display_name) project identity.

    Looks at request signals in priority order and returns ``None`` when
    no trusted signal yields a project. The router uses that ``None`` to
    apply the configured fallback (fail-closed ``empty`` by default).

    ``key_strategy`` (GH #4712) controls how a resolved directory becomes
    a key once found — see :class:`ProjectKeyStrategy`. Tier precedence
    is unchanged; explicit ``x-headroom-project-id`` is untouched by the
    strategy.
    """

    def __init__(self, key_strategy: ProjectKeyStrategy | None = None) -> None:
        self._key_strategy = key_strategy or ProjectKeyStrategy(mode="cwd")

    def resolve(self, ctx: RequestContext) -> tuple[str, str] | None:
        """Return ``(project_key, display_name)`` or ``None``.

        ``project_key`` is a stable, filesystem-safe identifier suitable
        for use as a directory or hash. ``display_name`` is a
        human-readable label for log lines and the provenance header in
        the injected memory block.
        """
        # Per-request strategy (set from ProxyConfig by handler call sites)
        # wins; the resolver's own constructor strategy is the fallback
        # for direct construction (tests, router default).
        strategy = ctx.key_strategy or self._key_strategy

        # Tier 1: client-provided explicit project id (any client).
        explicit = self._first_nonempty_header(ctx.headers, "x-headroom-project-id")
        if explicit:
            safe = self._sanitize_basename(explicit)
            if safe:
                # Append a digest of the raw id like `_identity_from_cwd` does:
                # `_sanitize_basename` maps every disallowed character to a dash
                # and truncates to 64 chars, so distinct ids such as "acme/api"
                # and "acme api" both collapse to "acme-api" and would otherwise
                # share one project store (cross-project memory leak). The digest
                # keeps distinct ids on distinct keys while the sanitized prefix
                # stays human-readable on disk.
                digest = hashlib.sha256(explicit.encode("utf-8")).hexdigest()[:16]
                return f"{safe}-{digest}", explicit

        # Tier 2: client-provided explicit cwd (any client).
        explicit_cwd = self._first_nonempty_header(ctx.headers, "x-headroom-cwd")
        if explicit_cwd:
            ident = self._identity_from_cwd(
                explicit_cwd, percent_encoded=True, key_strategy=strategy
            )
            if ident is not None:
                return ident

        # Tier 3: CLI-level override of the project root. A native filesystem
        # path: leading and trailing spaces are part of the directory name,
        # so this tier does not strip them (#4173).
        if ctx.project_root_override:
            ident = self._identity_from_cwd(
                ctx.project_root_override,
                preserve_whitespace=True,
                key_strategy=strategy,
            )
            if ident is not None:
                return ident

        # Tier 4: parse client working-directory context from the system prompt.
        sys_cwd = self._extract_cwd_from_system_prompt(ctx.system_prompt)
        if sys_cwd:
            ident = self._identity_from_cwd(sys_cwd, key_strategy=strategy)
            if ident is not None:
                return ident

        return None

    @staticmethod
    def _first_nonempty_header(headers: Mapping[str, str], name: str) -> str | None:
        # FastAPI/Starlette headers are case-insensitive but the mapping
        # passed in may be either kind. Try the canonical lowercase form
        # first, then fall through to a full case-insensitive sweep.
        v = headers.get(name) or headers.get(name.lower())
        if v:
            return v.strip() or None
        lower = name.lower()
        for k, val in headers.items():
            if k.lower() == lower and val and val.strip():
                return val.strip()
        return None

    @classmethod
    def _extract_cwd_from_system_prompt(
        cls, system_prompt: str, *, allow_cwd_block: bool = True
    ) -> str | None:
        if not system_prompt:
            return None
        for prefix in _CWD_PREFIXES:
            for raw_line in system_prompt.split("\n"):
                line = raw_line.strip()
                if line.startswith("-"):
                    line = line[1:].lstrip()
                if not line.startswith(prefix):
                    continue
                chunk = line[len(prefix) :].strip()
                if chunk:
                    return chunk
        if allow_cwd_block:
            block_start = system_prompt.find("<cwd>")
            if block_start >= 0:
                block_start += len("<cwd>")
                block_end = system_prompt.find("</cwd>", block_start)
                if block_end >= 0:
                    return system_prompt[block_start:block_end].strip() or None
        return None

    @classmethod
    def _identity_from_cwd(
        cls,
        raw_cwd: str,
        *,
        percent_encoded: bool = False,
        preserve_whitespace: bool = False,
        key_strategy: ProjectKeyStrategy | None = None,
    ) -> tuple[str, str] | None:
        # ``percent_encoded`` is set only for the ``x-headroom-cwd`` header,
        # which the wrapper percent-encodes so non-ASCII paths stay valid HTTP
        # values; there ``unquote`` restores the canonical path before
        # realpath/hash computation. Every other tier (CLI override, system
        # prompt) carries a literal filesystem path that was never encoded, so
        # decoding it would fold genuinely distinct directories together: a
        # real ``/work/acme%2Fapi`` would collapse onto ``/work/acme/api`` and
        # share its store. Decode at the boundary that encodes, nowhere else.
        # Strip-before-``unquote`` stays for that header so ``%20`` and a
        # literal space stay distinct (#3597).
        #
        # ``preserve_whitespace`` is set only for the operator
        # ``project_root_override``. That value is a native filesystem path:
        # leading and trailing spaces are part of the directory name, not
        # whitespace-delimited client metadata. Header values and system-prompt
        # cwd lines still strip on purpose.
        if percent_encoded:
            cwd = unquote(raw_cwd.strip())
        elif preserve_whitespace:
            cwd = raw_cwd
        else:
            cwd = raw_cwd.strip()
        if not cwd:
            return None
        # Normalise so symlinked / trailing-slash variants collapse to
        # the same key. ``realpath`` falls back to the input when the
        # path doesn't exist on this host, which is the right behaviour
        # for a proxy that may run on a different machine than the
        # client (in that case we still want a stable key per cwd
        # string).
        try:
            normalised = os.path.realpath(cwd)
        except (OSError, ValueError):
            normalised = cwd
        normalised = normalised.rstrip(os.sep) or os.sep
        key_source = normalised
        basename: str | None = None
        if key_strategy is not None and key_strategy.mode == "git":
            # GH #4712: key the project on the repository's common git dir
            # so the main checkout, linked worktrees, and subdirectories of
            # one repo share a memory DB. Only attempt the walk when the
            # path exists on this host; a remote/container client cwd keeps
            # today's cwd-based key.
            if os.path.isdir(normalised):
                common_dir = _git_common_dir(normalised)
                if common_dir:
                    key_source = str(Path(common_dir).resolve())
                    basename = _main_worktree_basename(common_dir)
        if basename is None:
            basename = os.path.basename(normalised) or "root"
        # A path with no UTF-8 form cannot be hashed without a lossy encoding
        # that could merge distinct directories onto one store. It reaches
        # here either from the input (an unpaired surrogate, e.g. a
        # JSON-decoded ``\ud800`` escape) or from ``realpath`` following a
        # symlink to a non-UTF-8 filename, which POSIX returns as
        # ``\udcXX`` surrogate escapes. Check after normalising so both are
        # covered, and treat the cwd as unusable: resolution falls through to
        # the next tier, or fails closed, instead of raising (#4162).
        try:
            encoded = key_source.encode("utf-8")
        except UnicodeEncodeError:
            return None
        safe_basename = cls._sanitize_basename(basename) or "project"
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        key = f"{safe_basename}-{digest}"
        return key, basename

    @staticmethod
    def _sanitize_basename(value: str) -> str:
        out: list[str] = []
        last_was_dash = False
        for ch in value.strip():
            if ch in _BASENAME_ALLOWED:
                out.append(ch)
                last_was_dash = False
            elif not last_was_dash:
                out.append("-")
                last_was_dash = True
        cleaned = "".join(out).strip("-._")
        # Bound the length so a long override doesn't create unwieldy
        # directory names.
        return cleaned[:64]


class BackendRouter:
    """Maps a ``RequestContext`` to a ``LocalBackend`` for save/search.

    Holds an LRU of open backends so repeated traffic for the same
    project hits a warm instance. Eviction simply drops the Python
    reference; SQLite connections are closed by the backend's own
    finalisers. Acquisition takes a lock to keep the cache consistent
    under the proxy's async-but-multi-task workload — the lock is held
    only for the lookup, never across IO.
    """

    def __init__(
        self,
        config: BackendRouterConfig,
        resolver: ProjectResolver | None = None,
    ) -> None:
        self._config = config
        self._resolver = resolver or ProjectResolver(key_strategy=config.project_key_strategy)
        self._backends: OrderedDict[Path, LocalBackend] = OrderedDict()
        self._lock = threading.Lock()

    def backend_for(self, ctx: RequestContext) -> tuple[LocalBackend | None, ResolvedScope]:
        """Return the backend + scope metadata to use for this request."""

        scope = self._resolve_scope(ctx)
        if scope.db_path is None:
            return None, scope
        backend = self._get_or_create_backend(scope.db_path)
        return backend, scope

    def scope_for(self, ctx: RequestContext) -> ResolvedScope:
        """Resolve request scope without acquiring or creating a backend."""

        return self._resolve_scope(ctx)

    def _resolve_scope(self, ctx: RequestContext) -> ResolvedScope:
        mode = self._config.mode

        if mode is MemoryStorageMode.GLOBAL:
            return ResolvedScope(
                mode=MemoryStorageMode.GLOBAL,
                db_path=self._config.global_db_path,
                display_name="global",
                project_key=None,
            )

        if mode is MemoryStorageMode.USER:
            user_safe = ProjectResolver._sanitize_basename(ctx.base_user_id) or "default"
            # Append a digest of the raw user id for the same reason as the
            # project keys above: `_sanitize_basename` collapses distinct ids
            # ("alice/qa", "alice qa", "alice@qa") to the same "alice-qa", which
            # in USER mode would pool two different users into one memory.db —
            # a cross-user data-isolation leak, the one thing USER mode exists to
            # prevent. The digest keeps distinct users on distinct stores.
            digest = hashlib.sha256(ctx.base_user_id.encode("utf-8")).hexdigest()[:16]
            user_key = f"{user_safe}-{digest}"
            db_path = self._config.root_dir / "users" / user_key / "memory.db"
            return ResolvedScope(
                mode=MemoryStorageMode.USER,
                db_path=db_path,
                display_name=ctx.base_user_id,
                project_key=user_key,
            )

        # PROJECT mode.
        ident = self._resolver.resolve(ctx)
        if ident is None:
            fallback = self._config.unresolved_project_fallback
            if fallback == "empty":
                # Fail-closed: refuse to load any memory for this
                # request. The memory handler checks `scope.project_key
                # is None` and skips injection rather than pooling this
                # request into the GLOBAL bucket (which is what surfaced
                # the TAM-550 cross-thread instruction misread on
                # 2026-05-26 — a memory from a prior unrelated session
                # got dropped into the live user turn and read as a
                # command).
                logger.warning(
                    "event=memory_project_unresolved behavior=empty user_id=%s "
                    "hint='set x-headroom-project-id, x-headroom-cwd, or "
                    "provide a cwd in the system prompt, "
                    "or set memory.unresolved_project_fallback=global to opt-in "
                    "to legacy cross-project GLOBAL pooling (cross-project leak risk).'",
                    ctx.base_user_id,
                )
                return ResolvedScope(
                    mode=MemoryStorageMode.PROJECT,
                    db_path=None,
                    display_name="unresolved (no memory)",
                    project_key=None,
                )
            if fallback == "global":
                logger.warning(
                    "event=memory_project_unresolved behavior=global user_id=%s",
                    ctx.base_user_id,
                )
                return ResolvedScope(
                    mode=MemoryStorageMode.GLOBAL,
                    db_path=self._config.global_db_path,
                    display_name="global (unresolved)",
                    project_key=None,
                )
            # Unknown config value — fail-loud per no-silent-fallbacks.
            raise ValueError(
                f"unresolved_project_fallback={fallback!r} is not a recognised value; "
                "expected 'empty' or 'global'."
            )

        project_key, display_name = ident
        db_path = self._config.root_dir / "projects" / project_key / "memory.db"
        logger.info(
            "event=memory_project_resolved key=%s display=%s db_path=%s user_id=%s",
            project_key,
            display_name,
            db_path,
            ctx.base_user_id,
        )
        return ResolvedScope(
            mode=MemoryStorageMode.PROJECT,
            db_path=db_path,
            display_name=display_name,
            project_key=project_key,
        )

    def _get_or_create_backend(self, db_path: Path) -> LocalBackend:
        with self._lock:
            # A project's .headroom store is repository-controlled: create its
            # directories without following symlinks and refuse symlinked DBs.
            db_path = guard_memory_db_path(db_path, create_parent=True)
            existing = self._backends.get(db_path)
            if existing is not None:
                self._backends.move_to_end(db_path)
                return existing

            graph_path = graph_db_path(db_path)

            template = self._config.backend_config_template
            cfg = LocalBackendConfig(
                db_path=str(db_path),
                graph_db_path=str(graph_path),
                embedder_backend=template.embedder_backend,
                embedder_model=template.embedder_model,
                vector_dimension=template.vector_dimension,
                openai_api_key=template.openai_api_key,
                ollama_base_url=template.ollama_base_url,
                graph_persist=template.graph_persist,
                graph_cache_size_kb=template.graph_cache_size_kb,
                cache_enabled=template.cache_enabled,
                cache_max_size=template.cache_max_size,
            )

            backend = LocalBackend(cfg)
            self._backends[db_path] = backend

            while len(self._backends) > self._config.max_open_backends:
                evicted_path, _evicted = self._backends.popitem(last=False)
                logger.debug(
                    "event=memory_backend_evicted db_path=%s reason=lru open=%d",
                    evicted_path,
                    len(self._backends),
                )

            return backend

    def open_backends(self) -> list[Path]:
        """Snapshot of currently-cached backend paths. For tests / stats."""

        with self._lock:
            return list(self._backends.keys())


def _text_from_blocks(content: Any) -> str:
    """Join the ``text`` of every dict block in a content list."""
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "\n".join(parts)


def _system_field_text(system_field: Any) -> str:
    """Text of the Anthropic top-level ``system`` field (string or blocks)."""
    if isinstance(system_field, str):
        return system_field
    return _text_from_blocks(system_field)


def _first_role_system_text(messages: list[Any]) -> str:
    """Text of the first ``role="system"`` message (OpenAI/Gemini shape)."""
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if content:
                return content
            continue
        text = _text_from_blocks(content)
        if text:
            return text
    return ""


def _first_user_text_with_cwd(messages: list[Any]) -> str:
    """Text of the first user message carrying a ``cwd:``-family line.

    Claude Code 2.x sends its ``<env>`` block as an ``isMeta`` *user*
    message rather than inside ``system`` (#3595), and Trae puts it in a
    user reminder (#1737). Only usable legacy cwd lines enable this
    fallback; pi cwd blocks are recognized in system context, not
    ordinary user text.
    """
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        user_text = content if isinstance(content, str) else _text_from_blocks(content)
        if (
            user_text
            and ProjectResolver._extract_cwd_from_system_prompt(user_text, allow_cwd_block=False)
            is not None
        ):
            return user_text
    return ""


def extract_system_prompt(body: Mapping[str, Any]) -> str:
    """Best-effort extraction of the system prompt across providers.

    Anthropic puts it on the top-level ``system`` field (string or list
    of content blocks); OpenAI/Gemini-style payloads put it as a message
    with ``role=system``. Returns an empty string when nothing is found
    rather than raising -- the resolver tolerates an empty prompt and
    will fall through to the configured fallback.

    Every source is *concatenated* rather than first-match-wins. The
    previous early return on a non-empty ``system`` field made the
    ``messages[]`` scan unreachable for every client that sends a system
    prompt at all -- which is every Claude Code request -- so the
    ``cwd:`` line in a 2.x ``isMeta`` user message was never seen and
    project resolution fell through to the fail-closed fallback (#3595).
    """
    parts: list[str] = []

    system_text = _system_field_text(body.get("system"))
    if system_text:
        parts.append(system_text)

    messages = body.get("messages")
    if isinstance(messages, list):
        role_system_text = _first_role_system_text(messages)
        if role_system_text:
            parts.append(role_system_text)

        # User content is client-controlled, so it is only a *fallback*: a
        # cwd already present in a trusted source (top-level ``system`` or a
        # ``role="system"`` message) wins, otherwise a user turn could
        # redirect this request at another project's memory store by pasting
        # its own ``cwd:`` line.
        trusted = "\n".join(parts)
        if ProjectResolver._extract_cwd_from_system_prompt(trusted) is None:
            cwd_text = _first_user_text_with_cwd(messages)
            if cwd_text:
                parts.append(cwd_text)

    return "\n".join(parts)
