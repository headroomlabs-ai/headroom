"""Parse Codex ``config.toml`` with the syntax Codex itself accepts."""

from __future__ import annotations

import re
import sys
from collections.abc import Collection, Iterator
from typing import Any, cast

import tomlkit
from tomlkit.exceptions import TOMLKitError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised only on Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]


def loads_codex_config(content: str) -> dict[str, Any]:
    """Parse Codex config text, falling back to ``tomlkit`` for TOML 1.1 syntax.

    Codex accepts TOML 1.1, where an inline table may span several lines and
    end with a trailing comma (#4378). ``tomllib`` before Python 3.15 only
    implements TOML 1.0 and rejects that, so retry with ``tomlkit`` (0.15+),
    which parses it. Text neither parser accepts raises the original
    ``tomllib.TOMLDecodeError``, so callers keep their existing error handling.
    """
    try:
        return cast("dict[str, Any]", tomllib.loads(content))
    except tomllib.TOMLDecodeError as exc:
        try:
            return cast("dict[str, Any]", tomlkit.parse(content).unwrap())
        except TOMLKitError:
            raise exc from None


def split_toml_lines(content: str, keepends: bool = False) -> list[str]:
    """Split ``content`` like ``str.splitlines``, but only at TOML newlines.

    TOML ends a line at LF or CRLF only. ``str.splitlines`` also breaks at
    characters such as U+2028 and U+0085, which TOML allows inside a
    single-line string or comment, so its pieces are not always TOML lines.
    """
    lines = [line + "\n" for line in content.split("\n")]
    lines[-1] = lines[-1][:-1]
    if not lines[-1]:
        lines.pop()
    if keepends:
        return lines
    return [line.removesuffix("\n").removesuffix("\r") for line in lines]


def root_assignment_lines(content: str) -> set[int]:
    """Return indexes of the lines that start a key/value pair at the document root.

    Indexes refer to ``split_toml_lines(content)``. Only lines before
    the first table header count, and a line inside a multi-line inline table,
    array, or string is skipped, so a key nested in a multi-line inline table
    (TOML 1.1, e.g. ``profiles = {\\n  work = { model_provider = ... } }``) is
    never mistaken for a root key.
    """
    roots: set[int] = set()
    for index, line in top_level_lines(content):
        stripped = line.lstrip(" \t")
        if stripped.startswith("["):
            break  # first table header ends the root
        if stripped and stripped[0] not in "#\r\n":
            roots.add(index)
    return roots


def top_level_lines(content: str) -> Iterator[tuple[int, str]]:
    """Yield ``(index, line)`` for each line that does not continue a multi-line value.

    Indexes refer to ``split_toml_lines(content)``; lines keep their newline. A
    yielded line starting with ``[`` is a real table header, never text inside a
    multi-line string or an element of a multi-line array.
    """
    depth = 0
    open_string: str | None = None  # delimiter of an open multi-line string
    for index, line in enumerate(split_toml_lines(content, keepends=True)):
        if depth == 0 and open_string is None:
            yield index, line
        pos = 0
        while pos < len(line):
            if open_string is not None:
                if line.startswith(open_string, pos):
                    pos += 3
                    # Up to two quotes may directly precede the closing delimiter.
                    for _ in range(2):
                        if pos < len(line) and line[pos] == open_string[0]:
                            pos += 1
                    open_string = None
                elif open_string == '"""' and line[pos] == "\\":
                    pos += 2
                else:
                    pos += 1
                continue
            char = line[pos]
            if char == "#":
                break
            if line.startswith('"""', pos) or line.startswith("'''", pos):
                open_string = line[pos : pos + 3]
                pos += 3
            elif char in "\"'":
                pos += 1
                while pos < len(line) and line[pos] not in (char, "\n"):
                    pos += 2 if char == '"' and line[pos] == "\\" else 1
                pos += 1
            else:
                if char in "[{":
                    depth += 1
                elif char in "]}" and depth:
                    depth -= 1
                pos += 1


def table_path(line: str) -> list[str] | None:
    """Key path of a ``[table]`` or ``[[array]]`` header line, else ``None``.

    Parsed by tomllib so quoted keys (``[mcp_servers."foo#bar"]``) and trailing
    comments are read as TOML reads them. Only a header line starts with ``[``
    and parses on its own; a continuation line of a multi-line array does not.
    """
    if not line.lstrip().startswith("["):
        return None
    try:
        node: Any = tomllib.loads(line)
    except tomllib.TOMLDecodeError:
        return None
    path: list[str] = []
    while isinstance(node, dict) and node:
        key, node = next(iter(node.items()))
        path.append(key)
    return path


def has_marker_line(content: str, marker: str) -> bool:
    """True when ``marker`` is a comment line of its own, not text in a string."""
    return any(line.strip() == marker for _, line in top_level_lines(content))


_HEADROOM_MARKER_RE = re.compile(r"# --- (?:end )?Headroom\b.*---")


def broken_value_hiding_marker(content: str) -> tuple[int, str] | None:
    """Find a value that hides a Headroom marker in a file that does not parse.

    A missing quote or bracket makes a value run on over the lines after it, so
    they cannot be told apart from its text. Returns the line number the value
    starts on and the parse error. None when every marker line can be trusted;
    in a file that parses, a marker inside a value really is the user's text.
    """
    try:
        loads_codex_config(content)
    except ValueError as exc:
        top_level = dict(top_level_lines(content))
        start = 0
        for index, line in enumerate(split_toml_lines(content)):
            if index in top_level:
                start = index
            elif _HEADROOM_MARKER_RE.fullmatch(line.strip()):
                return start + 1, str(exc)
    return None


def remove_marked_block(
    content: str,
    start_marker: str,
    end_marker: str,
    *,
    table: tuple[str, str],
    root_keys: Collection[str] = (),
) -> str:
    """Remove Headroom's marked blocks, keeping settings that are not Headroom's.

    Codex's TOML writer adds a root key after the last root key and a new table
    before the file's trailing comment, so either can land between our markers.
    Only ``table`` (with its subtables), ``root_keys`` and the markers are
    removed; anything else in the block stays where the block was. Markers
    without a partner are removed on their own.
    """
    while True:
        lines = split_toml_lines(content, keepends=True)
        top_level = dict(top_level_lines(content))
        start = next((i for i, line in top_level.items() if line.strip() == start_marker), None)
        end = next(
            (
                i
                for i, line in top_level.items()
                if start is not None and i > start and line.strip() == end_marker
            ),
            None,
        )
        if start is None or end is None:
            break
        kept: list[str] = []
        in_table = False
        owned = True
        for index in range(start + 1, end):
            line = lines[index]
            # A line that continues a multi-line value goes with its first line.
            if index in top_level:
                if line.lstrip(" \t").startswith("["):
                    in_table = True
                    owned = tuple((table_path(line) or [])[:2]) == table
                elif not in_table:
                    key = line.partition("=")[0].strip()
                    owned = not line.strip() or key in root_keys
            if not owned:
                kept.append(line)
        before = "".join(lines[:start]).rstrip("\n")
        after = "".join(lines[end + 1 :]).lstrip("\n")
        middle = "".join(kept).strip("\n")
        content = f"{before}\n{middle}\n\n{after}" if middle else f"{before}\n{after}"
    stray = {i for i, line in top_level.items() if line.strip() in (start_marker, end_marker)}
    return "".join(line for i, line in enumerate(lines) if i not in stray)
