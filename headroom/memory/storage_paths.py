"""Write guards for memory databases kept inside a project's ``.headroom`` store."""

from __future__ import annotations

import os
from pathlib import Path

from headroom import fsutil


def graph_db_path(db_path: str | os.PathLike[str]) -> Path:
    """Return the SQLite graph sidecar path for *db_path*."""
    path = Path(db_path)
    return path.with_name(f"{path.stem}_graph{path.suffix}")


def _project_root_under_headroom(path: Path) -> Path | None:
    parts = path.parts
    for index in range(len(parts) - 1, 0, -1):
        if parts[index] == ".headroom":
            root = Path(*parts[:index])
            if fsutil.is_home_path(root):
                return None
            return root
    return None


def guard_memory_db_path(
    db_path: str | os.PathLike[str],
    *,
    create_parent: bool = False,
    cwd: Path | None = None,
) -> Path:
    """Validate a memory DB path that may sit in a project-controlled ``.headroom``.

    Paths under a project's ``.headroom`` directory (or inside the current
    project when it is not ``$HOME``) are refused when any path component or the
    graph sidecar is a symlink or resolves outside the project root. With
    *create_parent*, the parent directory is created through directory
    descriptors that refuse symlinks. User-global stores and custom paths
    outside the project are returned unchanged so their existing behavior is
    preserved; with *create_parent* their directory is created normally.
    """
    raw = Path(db_path)
    base = Path(os.path.abspath(cwd or Path.cwd()))
    # Keep the caller's spelling (with any symlink + '..' segments) for
    # validation; only use the lexically normalized form to locate the root.
    raw_path = raw if raw.is_absolute() else base / raw
    target_abs = Path(os.path.abspath(raw_path))
    # Prefer the trusted project root (cwd or the caller's cwd) when the target
    # is lexically inside it: checking every component below that root catches
    # a repository symlink used as an intermediate path segment.
    root = fsutil.project_root_for(target_abs)
    if root is None and not fsutil.is_home_path(base):
        try:
            target_abs.relative_to(base)
        except ValueError:
            pass
        else:
            root = base
    if root is None:
        root = _project_root_under_headroom(target_abs)
        if root is not None:
            # An ancestor above a nested .headroom is not trusted on its own:
            # refuse symlinks in the root path itself (e.g. repo/alias/.headroom
            # where alias points outside the repository).
            fsutil.check_write_path(root)
            if create_parent:
                # A fresh store: its .headroom may sit in a directory that does
                # not exist yet, and the confined walk below opens the root.
                fsutil.makedirs_confined(root, root=fsutil.nearest_existing_dir(root))
    if root is None:
        if create_parent:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
        return raw
    candidates = (raw_path, graph_db_path(raw_path))
    for candidate in candidates:
        fsutil.check_write_path(candidate, root=root)
    if create_parent:
        fsutil.makedirs_confined(target_abs.parent, root=root)
        for candidate in candidates:
            fsutil.check_write_path(candidate, root=root)
    return fsutil.confined_path(raw_path, root=root)
