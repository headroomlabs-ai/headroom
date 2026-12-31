"""Encoding- and newline-safe text file I/O.

``Path.read_text()`` / ``Path.write_text()`` and the builtin ``open()`` default
to the *system locale* encoding and, in text mode, translate ``\\n`` to
``os.linesep`` on write. On non-UTF-8 Windows locales (e.g. GBK / cp936 on
zh-CN) this corrupts config files two ways:

1. Reading a UTF-8 file as GBK — or a GBK file as UTF-8 — raises
   ``UnicodeDecodeError``.
2. Writing re-translates ``\\n`` to ``\\r\\n``; content that already has
   ``\\r\\n`` becomes ``\\r\\r\\n``, which TOML parsers reject with
   "carriage return must be followed by newline".

These helpers always use UTF-8, fall back to the locale encoding when a file
predates the fix (tools may have written it in the locale encoding), and write
with ``newline=""`` so existing line endings pass through unchanged.

See issue #733.
"""

from __future__ import annotations

import errno
import locale
import os
import shutil
import stat
import tempfile
from pathlib import Path

# Sentinel so ``default=None`` can be a real return value if a caller wants it.
_RAISE = object()

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_BINARY = getattr(os, "O_BINARY", 0)
_NEW_FILE_MODE = 0o600


def _dirfd_supported() -> bool:
    """Whether the platform can anchor a write on an already-open directory."""
    return (
        os.name == "posix"
        and bool(_NOFOLLOW)
        and bool(_DIRECTORY)
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
    )


def _symlink_error(path: Path, detail: str) -> PermissionError:
    return PermissionError(
        f"refusing to write {path}: {detail}. Remove the symlink or choose a path "
        "inside the project root."
    )


def _outside_error(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> PermissionError:
    return PermissionError(
        f"refusing to write {path}: resolved target is outside the project root {root}."
    )


def _home_real() -> Path:
    return Path(os.path.realpath(os.path.abspath(Path.home())))


def is_home_path(path: str | os.PathLike[str]) -> bool:
    """True when *path* resolves to the user's home directory."""
    return Path(os.path.realpath(os.path.abspath(path))) == _home_real()


def _relative_to_root(
    path: str | os.PathLike[str], root: str | os.PathLike[str]
) -> tuple[Path, Path, Path]:
    """Return ``(root_abs, root_real, relative)`` for *path* under *root*.

    Rejects targets whose real resolution differs from the lexical path (for
    example ``link/../file``, where ``abspath`` would collapse ``link/..``
    while the filesystem traverses the symlink), so callers only ever act on
    the root-relative path returned here.
    """
    root_abs = Path(os.path.abspath(root))
    root_real = Path(os.path.realpath(root_abs))
    target_abs = Path(os.path.abspath(path))
    try:
        relative = target_abs.relative_to(root_abs)
    except ValueError:
        try:
            relative = target_abs.relative_to(root_real)
        except ValueError:
            raise _outside_error(path, root) from None
    _check_components(root_real, relative, Path(path))
    raw_real = Path(os.path.realpath(Path(path)))
    norm_real = Path(os.path.realpath(target_abs))
    if raw_real != norm_real:
        raise _symlink_error(Path(path), f"{path} traverses a symlink or '..'")
    try:
        norm_real.relative_to(root_real)
    except ValueError:
        raise _outside_error(path, root) from None
    return root_abs, root_real, relative


def _check_components(root_real: Path, relative: Path, target: Path) -> None:
    """Refuse a symlink (or non-directory parent) at any component below *root_real*."""
    current = root_real
    for index, part in enumerate(relative.parts):
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            return  # the rest does not exist yet, so none of it can be a symlink
        if stat.S_ISLNK(st.st_mode):
            raise _symlink_error(target, f"{current} is a symlink")
        if index < len(relative.parts) - 1 and not stat.S_ISDIR(st.st_mode):
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(current))


def _validated_relative(
    path: str | os.PathLike[str], root: str | os.PathLike[str]
) -> tuple[Path, Path, Path]:
    return _relative_to_root(path, root)


def confined_path(path: str | os.PathLike[str], *, root: str | os.PathLike[str]) -> Path:
    """Validate *path* for a project write and return its normalized absolute path."""
    _, root_real, relative = _validated_relative(path, root)
    return root_real / relative


def nearest_existing_dir(path: str | os.PathLike[str]) -> Path:
    """Return *path* or its nearest existing ancestor directory, refusing symlinks."""
    candidate = Path(os.path.abspath(path))
    while not candidate.exists() and not candidate.is_symlink():
        if candidate.parent == candidate:
            break
        candidate = candidate.parent
    if candidate.is_symlink() and len(candidate.parts) <= 2:
        # Top-level platform links such as macOS /tmp are trusted; resolve them.
        candidate = Path(os.path.realpath(candidate))
    _reject_symlink_leaf(candidate)
    if not candidate.is_dir():
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(candidate))
    return candidate


def project_root_for(path: str | os.PathLike[str]) -> Path | None:
    """Return cwd when *path* is a project-controlled write inside it.

    User-global configs outside the project and a cwd resolving to ``$HOME``
    return ``None`` so callers keep their dotfile-symlink behavior.
    """
    cwd_abs = Path(os.path.abspath(Path.cwd()))
    cwd_real = Path(os.path.realpath(cwd_abs))
    if cwd_real == _home_real():
        return None
    target_abs = Path(os.path.abspath(path))
    for base in (cwd_abs, cwd_real):
        try:
            target_abs.relative_to(base)
        except ValueError:
            continue
        return cwd_abs
    return None


def makedirs_confined(path: str | os.PathLike[str], *, root: str | os.PathLike[str]) -> Path:
    """Create *path* (and missing parents) under *root*, refusing symlinks.

    On POSIX each component is created and opened through directory descriptors
    with ``O_NOFOLLOW``, so a symlink swapped in mid-walk cannot redirect the
    creation outside *root*.
    """
    target = Path(path)
    _, root_real, relative = _relative_to_root(target, root)
    if not relative.parts:
        if not root_real.is_dir():
            raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(target))
        return root_real
    if _dirfd_supported():
        fd = os.open(root_real, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC)
        try:
            for part in relative.parts:
                try:
                    st = os.stat(part, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    try:
                        os.mkdir(part, 0o777, dir_fd=fd)
                    except FileExistsError:
                        pass
                    st = os.stat(part, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISLNK(st.st_mode):
                    raise _symlink_error(target, f"{target} traverses a symlink ({part})")
                if not stat.S_ISDIR(st.st_mode):
                    raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(target))
                next_fd = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC, dir_fd=fd)
                os.close(fd)
                fd = next_fd
        finally:
            os.close(fd)
        return root_real / relative
    _check_components(root_real, relative, target)
    result = root_real / relative
    result.mkdir(parents=True, exist_ok=True)
    return result


def check_write_path(
    path: str | os.PathLike[str],
    *,
    root: str | os.PathLike[str] | None = None,
) -> None:
    """Refuse a *path* a project writer must not write through.

    With *root*, every existing component from the project root down to the
    target is checked with ``lstat``: a symlink anywhere below the resolved
    root is refused, and both lexical and resolved targets must stay inside
    *root*. Without *root*, the target and its parent chain (below top-level
    platform links) are checked for symlinks.
    """
    target = Path(path)
    if root is not None:
        _validated_relative(target, root)
        return
    _reject_symlink_leaf(target)


def _reject_symlink_leaf(target: Path) -> None:
    """Refuse a symlinked target or a symlinked parent below top-level dirs.

    Top-level entries (``/var``, ``/tmp`` on macOS) may be platform links and
    are skipped; a repository-controlled symlink sits deeper in the tree.
    """
    current = Path(os.path.abspath(target))
    try:
        st = os.lstat(current)
    except FileNotFoundError:
        st = None
    if st is not None and stat.S_ISLNK(st.st_mode):
        raise _symlink_error(target, f"{target} is a symlink")
    parent = current.parent
    while parent != parent.parent and len(parent.parts) > 2:
        try:
            st = os.lstat(parent)
        except FileNotFoundError:
            parent = parent.parent
            continue
        if stat.S_ISLNK(st.st_mode):
            raise _symlink_error(target, f"{target} traverses a symlink ({parent})")
        parent = parent.parent


def read_text(path: str | os.PathLike[str], *, default: object = _RAISE) -> str:
    """Read text, preferring UTF-8 and falling back to the locale encoding.

    Decoding order: UTF-8 (strict) → locale preferred encoding (strict) →
    UTF-8 with ``errors="replace"`` (never raises on content). If the file
    cannot be opened (missing/unreadable) and ``default`` is given, it is
    returned; otherwise the ``OSError`` propagates.

    Line endings are normalised to ``\\n`` (universal-newline semantics,
    matching the stdlib text-mode default) so callers that search or rewrite
    the text work on a single ending, and a later :func:`write_text` cannot
    re-double an existing ``\\r\\n``.
    """
    try:
        raw = Path(path).read_bytes()
    except OSError:
        if default is not _RAISE:
            return default  # type: ignore[return-value]
        raise

    text: str | None = None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        loc = locale.getpreferredencoding(False)
        if loc and loc.lower().replace("-", "") != "utf8":
            try:
                text = raw.decode(loc)
            except (UnicodeDecodeError, LookupError):
                text = None
        if text is None:
            text = raw.decode("utf-8", errors="replace")

    return text.replace("\r\n", "\n").replace("\r", "\n")


def _replace_with_temp_file(target: Path, content: str) -> None:
    """Atomically replace *target* through a temp file beside it (does not follow symlinks)."""
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if target.exists():
            shutil.copymode(target, tmp_path)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _open_parent_nofollow(parent: Path) -> int:
    flags = os.O_RDONLY | _DIRECTORY | _CLOEXEC
    if len(Path(os.path.abspath(parent)).parts) > 2:
        flags |= _NOFOLLOW
    return os.open(parent, flags)


def _open_dir_nofollow(root_real: Path, parts: tuple[str, ...], target: Path) -> int:
    """Open *root_real* then walk *parts* opening each directory with ``O_NOFOLLOW``."""
    fd = os.open(root_real, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC)
    try:
        for part in parts:
            try:
                st = os.stat(part, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                raise FileNotFoundError(
                    errno.ENOENT, os.strerror(errno.ENOENT), str(target)
                ) from None
            if stat.S_ISLNK(st.st_mode):
                raise _symlink_error(target, f"{target} traverses a symlink ({part})")
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(target))
            try:
                next_fd = os.open(part, os.O_RDONLY | _DIRECTORY | _NOFOLLOW | _CLOEXEC, dir_fd=fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise _symlink_error(target, f"{target} traverses a symlink ({part})") from exc
                raise
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _atomic_write_in_dir(fd: int, name: str, target: Path, content: str) -> None:
    """Write *content* to *name* inside the trusted directory descriptor *fd*."""
    existing_mode: int | None = None
    try:
        st = os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISLNK(st.st_mode):
            raise _symlink_error(target, f"{target} is a symlink")
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"refusing to write {target}: not a regular file")
        existing_mode = stat.S_IMODE(st.st_mode)

    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _CLOEXEC | _BINARY
    tmp_fd = -1
    tmp_name = ""
    for _ in range(100):
        tmp_name = f".{name}.{os.urandom(6).hex()}.tmp"
        try:
            tmp_fd = os.open(tmp_name, flags, 0o600, dir_fd=fd)
            break
        except FileExistsError:
            continue
    if tmp_fd < 0:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target))
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            if existing_mode is not None:
                os.fchmod(f.fileno(), existing_mode)
        try:
            st_after = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISLNK(st_after.st_mode):
                raise _symlink_error(target, f"{target} is a symlink")
        os.replace(tmp_name, name, src_dir_fd=fd, dst_dir_fd=fd)
    except BaseException:
        try:
            os.unlink(tmp_name, dir_fd=fd)
        except OSError:
            pass
        raise


def _append_fd(fd: int, content: str) -> None:
    with os.fdopen(fd, "a", encoding="utf-8", newline="") as f:
        f.write(content)


def write_text(
    path: str | os.PathLike[str],
    content: str,
    *,
    follow_symlinks: bool = True,
    root: str | os.PathLike[str] | None = None,
) -> None:
    """Write text as UTF-8 without translating line endings, atomically.

    ``newline=""`` disables the platform ``\\n`` → ``\\r\\n`` rewrite, so the
    bytes written match ``content`` exactly and existing ``\\r\\n`` endings are
    never doubled.

    The write goes to a temp file in the same directory, is fsynced, then moved
    into place with :func:`os.replace` (atomic on POSIX and Windows). Opening a
    config file ``"w"`` truncates it to zero bytes *before* the new content is
    written, so a crash, SIGKILL, OOM or ENOSPC mid-write left the user with a
    half-written ``~/.claude.json`` / ``settings.local.json``. Callers now see
    either the old file or the complete new one.

    A symlink is followed rather than replaced (dotfile managers symlink these
    configs), and an existing file's mode is preserved — ``mkstemp`` creates
    0600, which would otherwise silently tighten a 0644 config.

    For project-controlled files pass ``follow_symlinks=False`` (and ``root``):
    a symlinked target or parent is refused with :class:`PermissionError`, and
    with *root* the target must resolve inside that directory. On POSIX the
    write is anchored on directory descriptors opened with ``O_NOFOLLOW`` so a
    symlink swapped in after validation cannot redirect it either.

    Known tradeoff: this needs a writable *parent directory*, whereas an in-place
    truncate only needed a writable *file*, so a read-only directory holding a
    writable config now raises ``PermissionError``. That is deliberate — there is
    no in-place fallback, because falling back on ``OSError`` would turn the
    ENOSPC case into "file truncated, rewrite failed", the exact data loss this
    function exists to prevent. A ``PermissionError`` naming the directory is
    both rarer and actionable.
    """
    target = Path(path)
    if root is not None:
        _, root_real, relative = _validated_relative(target, root)
        if not relative.parts:
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(target))
        normalized_target = root_real / relative
        if _dirfd_supported():
            parent_fd = _open_dir_nofollow(root_real, relative.parts[:-1], target)
            try:
                _atomic_write_in_dir(parent_fd, relative.parts[-1], target, content)
            finally:
                os.close(parent_fd)
            return
        _replace_with_temp_file(normalized_target, content)
        return

    if follow_symlinks:
        if target.is_symlink():
            target = Path(os.path.realpath(target))
        _replace_with_temp_file(target, content)
        return

    _reject_symlink_leaf(target)
    if _dirfd_supported():
        parent_fd = _open_parent_nofollow(target.parent)
        try:
            _atomic_write_in_dir(parent_fd, target.name, target, content)
        finally:
            os.close(parent_fd)
        return
    _replace_with_temp_file(target, content)


def append_text(
    path: str | os.PathLike[str],
    content: str,
    *,
    follow_symlinks: bool = True,
    root: str | os.PathLike[str] | None = None,
) -> None:
    """Append text as UTF-8 without translating line endings (see ``write_text``).

    ``follow_symlinks=False`` (and ``root`` for project-controlled paths)
    refuses a symlinked target/parent instead of appending through it.
    """
    target = Path(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | _CLOEXEC | _BINARY
    if root is not None:
        _, root_real, relative = _validated_relative(target, root)
        if not relative.parts:
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(target))
        normalized_target = root_real / relative
        flags |= _NOFOLLOW
        try:
            if _dirfd_supported():
                parent_fd = _open_dir_nofollow(root_real, relative.parts[:-1], target)
                try:
                    fd = os.open(relative.parts[-1], flags, _NEW_FILE_MODE, dir_fd=parent_fd)
                finally:
                    os.close(parent_fd)
            else:
                fd = os.open(normalized_target, flags, _NEW_FILE_MODE)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise _symlink_error(target, f"{target} is a symlink") from exc
            raise
        _append_fd(fd, content)
        return

    if follow_symlinks:
        with target.open("a", encoding="utf-8", newline="") as f:
            f.write(content)
        return

    _reject_symlink_leaf(target)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= _NOFOLLOW
    try:
        if _dirfd_supported():
            parent_fd = _open_parent_nofollow(target.parent)
            try:
                fd = os.open(target.name, flags, _NEW_FILE_MODE, dir_fd=parent_fd)
            finally:
                os.close(parent_fd)
        else:
            fd = os.open(target, flags, _NEW_FILE_MODE)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise _symlink_error(target, f"{target} is a symlink") from exc
        raise
    _append_fd(fd, content)
