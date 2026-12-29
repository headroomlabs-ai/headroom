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
import ntpath
import os
import posixpath
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from headroom.memory.backends.local import LocalBackend, LocalBackendConfig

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


class MemoryStorageMode(str, Enum):
    """Physical layout for the on-disk memory store."""

    PROJECT = "project"
    USER = "user"
    GLOBAL = "global"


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
    unresolved_project_fallback: str = "empty"


class ProjectResolver:
    """Resolve a request to a (key, display_name) project identity.

    Looks at request signals in priority order and returns ``None`` when
    no trusted signal yields a project. The router uses that ``None`` to
    apply the configured fallback (fail-closed ``empty`` by default).
    """

    def resolve(self, ctx: RequestContext) -> tuple[str, str] | None:
        """Return ``(project_key, display_name)`` or ``None``.

        ``project_key`` is a stable, filesystem-safe identifier suitable
        for use as a directory or hash. ``display_name`` is a
        human-readable label for log lines and the provenance header in
        the injected memory block.
        """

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
                explicit_cwd, percent_encoded=True, reject_relative=True
            )
            if ident is not None:
                return ident

        # Tier 3: CLI-level override of the project root. A native filesystem
        # path: leading and trailing spaces are part of the directory name,
        # so this tier does not strip them (#4173).
        if ctx.project_root_override:
            ident = self._identity_from_cwd(ctx.project_root_override, preserve_whitespace=True)
            if ident is not None:
                return ident

        # Tier 4: parse client working-directory context from the system prompt.
        for sys_cwd in self._iter_cwd_candidates(ctx.system_prompt):
            ident = self._identity_from_cwd(sys_cwd, reject_relative=True)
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
        # Extraction runs before project precedence is applied. It must not
        # probe a client path (notably a Windows network share).
        return next(
            (
                cwd
                for cwd in cls._iter_cwd_candidates(system_prompt, allow_cwd_block=allow_cwd_block)
                if cls._is_usable_client_cwd(cwd)
            ),
            None,
        )

    @staticmethod
    def _iter_cwd_candidates(system_prompt: str, *, allow_cwd_block: bool = True) -> Iterator[str]:
        if not system_prompt:
            return
        for prefix in _CWD_PREFIXES:
            for raw_line in system_prompt.split("\n"):
                line = raw_line.strip()
                if line.startswith("-"):
                    line = line[1:].lstrip()
                if not line.startswith(prefix):
                    continue
                chunk = line[len(prefix) :].strip()
                if chunk:
                    yield chunk
        if allow_cwd_block:
            block_start = system_prompt.find("<cwd>")
            while block_start >= 0:
                block_start += len("<cwd>")
                block_end = system_prompt.find("</cwd>", block_start)
                if block_end < 0:
                    break
                chunk = system_prompt[block_start:block_end].strip()
                if chunk:
                    yield chunk
                block_start = system_prompt.find("<cwd>", block_end + len("</cwd>"))

    @classmethod
    def _is_usable_client_cwd(cls, cwd: str) -> bool:
        if not (posixpath.isabs(cwd) or cls._is_windows_absolute(cwd)):
            return False
        try:
            cwd.encode("utf-8")
        except UnicodeEncodeError:
            return False
        return True

    @staticmethod
    def _is_windows_absolute(path: str) -> bool:
        """True when ``path`` is an absolute Windows path (drive-rooted or UNC).

        Client paths arrive from any OS while the proxy may run on another.
        ``os.path.isabs`` is host-relative, so on a POSIX proxy a Windows
        absolute path such as ``C:\\Users\\Client`` or ``\\\\server\\share``
        would be misread as a relative POSIX filename (and ``realpath`` would
        glue the proxy's own cwd onto it). This helper recognises the two
        Windows-absolute shapes explicitly so the resolver can normalise them
        with Windows semantics regardless of host.
        """
        # Drive-rooted: a single ASCII letter, ``:``, then a separator.
        if (
            len(path) >= 3
            and path[1] == ":"
            and path[0] in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        ):
            return path[2] in ("\\", "/")
        # UNC: two leading separators then a server/share component.
        return path.startswith("\\\\") or path.startswith("//")

    @classmethod
    def _identity_from_cwd(
        cls,
        raw_cwd: str,
        *,
        percent_encoded: bool = False,
        preserve_whitespace: bool = False,
        reject_relative: bool = False,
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
        # A relative client path (``./project``, ``project``) carries no
        # client base directory, so it cannot identify a remote project:
        # the proxy would resolve it against *its own* working directory and
        # mint a key that silently changes when the proxy's cwd changes
        # (#4170). Only the operator CLI ``project_root_override`` may stay
        # relative, because there the operator's process cwd is the legitimate
        # base. ``reject_relative`` is therefore set only on the client header
        # and system-prompt tiers.
        windows_absolute = cls._is_windows_absolute(cwd)
        posix_absolute = posixpath.isabs(cwd)
        if reject_relative and not cls._is_usable_client_cwd(cwd):
            return None
        # Only client metadata can be foreign. Operator overrides keep native
        # realpath and the existing key spelling, including relative paths,
        # symlinks and POSIX paths with two leading slashes. Classify client
        # syntax independently of the host (Windows 3.13 rejects '/home/...'
        # in os.path.isabs), and never resolve foreign paths on the proxy FS.
        # A client UNC path stays lexical even on Windows: realpath can open
        # the remote share. Only the operator's native override may do that.
        lexical_windows = (
            reject_relative
            and windows_absolute
            and (os.name != "nt" or cwd.startswith(("\\\\", "//")))
        )
        foreign_posix = (
            reject_relative and posix_absolute and not windows_absolute and os.name == "nt"
        )
        if lexical_windows:
            # Normalize client spelling without probing the filesystem. Keep
            # the native Windows key's backslashes for UNC compatibility below.
            normalised = ntpath.normpath(cwd).replace("\\", "/").rstrip("/")
            if normalised.endswith(":"):
                normalised += "/"
            elif not normalised:
                normalised = cwd
            if os.name == "nt":
                normalised = normalised.replace("/", "\\")
                basename = ntpath.basename(normalised) or "root"
            else:
                basename = posixpath.basename(normalised) or "root"
        elif foreign_posix:
            normalised = posixpath.normpath(cwd)
            basename = posixpath.basename(normalised) or "root"
        else:
            try:
                normalised = os.path.realpath(cwd)
            except (OSError, ValueError):
                normalised = cwd
            normalised = normalised.rstrip(os.sep) or os.sep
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
            encoded = normalised.encode("utf-8")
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
        self._resolver = resolver or ProjectResolver()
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
            existing = self._backends.get(db_path)
            if existing is not None:
                self._backends.move_to_end(db_path)
                return existing

            db_path.parent.mkdir(parents=True, exist_ok=True)

            template = self._config.backend_config_template
            cfg = LocalBackendConfig(
                db_path=str(db_path),
                graph_db_path=str(db_path.with_name(f"{db_path.stem}_graph{db_path.suffix}")),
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
