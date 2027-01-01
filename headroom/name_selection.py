"""Normalize an operator's allowlist of plugin, extension or compressor names."""

from __future__ import annotations

from collections.abc import Iterable


def normalize_names(names: Iterable[str] | None) -> set[str]:
    """Return the selected names, stripped and without empties.

    A plain string is one name. It is also an ``Iterable[str]``, so iterating it
    would select a plugin per letter and load ones the operator never named.
    """
    if names is None:
        return set()
    if isinstance(names, str):
        names = (names,)
    return {stripped for name in names if name and (stripped := name.strip())}
