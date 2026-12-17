"""Answer ``headroom_retrieve`` from the request's own history.

Clients resend the whole uncompressed conversation every turn, so the original
behind a compression marker is usually already in the incoming request. Marker
hashes are content hashes of that original: ``CompressionStore.store`` keys by
SHA-256[:24] and the Rust log/search compressors by MD5[:24]. Hashing the
request's text again finds the original without a stored copy, which is what
zero-data-retention deployments need and what survives a restart, a store TTL
expiry or a request landing on another replica.

The index lives only as long as the object holding it (one request or turn),
is built on first lookup, and holds references into the request it came from.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any


def _strings(node: Any) -> Iterator[str]:
    """Every string leaf of a JSON-like request (messages, items, a body).

    A list of several text blocks (a tool result with many MCP text items)
    also yields their join, which is what the content router compresses.
    """
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            yield current
        elif isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
            if len(current) > 1 and all(
                isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                for b in current
            ):
                from headroom.transforms.content_router import _join_tool_result_text_blocks

                yield _join_tool_result_text_blocks(current)


def _candidates(text: str) -> Iterator[str]:
    """``text`` and the sections the content router compresses one by one."""
    yield text
    if "\n" not in text:
        return
    from headroom.transforms.mixed_content import split_into_sections

    for section in split_into_sections(text):
        if section.content != text:
            yield section.content


class HistoryIndex:
    """Map a CCR hash to the original text found in a request's history."""

    def __init__(self, history: Any) -> None:
        self._history = history
        self._index: dict[str, str] | None = None

    @property
    def searchable(self) -> bool:
        """True when there is a request to search."""
        return self._history is not None

    def get(self, hash_key: str) -> str | None:
        if self._history is None:
            return None
        if self._index is None:
            # Built in full before it is kept: a failure part-way must not
            # leave a partial index that later lookups trust.
            index: dict[str, str] = {}
            md5_ok = True
            for text in _strings(self._history):
                for candidate in _candidates(text):
                    try:
                        data = candidate.encode("utf-8")
                    except UnicodeEncodeError:  # lone surrogate: no producer hashed it
                        continue
                    index.setdefault(hashlib.sha256(data).hexdigest()[:24], candidate)
                    if md5_ok:
                        try:  # Rust marker key; a FIPS build refuses MD5
                            md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()[:24]
                        except ValueError:
                            md5_ok = False  # SHA-256 markers still resolve
                            continue
                        index.setdefault(md5, candidate)
            self._index = index
        return self._index.get(hash_key.lower())
