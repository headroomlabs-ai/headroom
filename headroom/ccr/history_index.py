"""Answer ``headroom_retrieve`` from the request's own history.

Clients resend the whole uncompressed conversation every turn, so the original
behind a compression marker is usually already in the incoming request. Marker
hashes are content hashes of that original: ``CompressionStore.store`` keys by
SHA-256[:24], the Rust log/search compressors by MD5[:24], and SmartCrusher's
row-drop markers (``<<ccr:HASH N_rows_offloaded>>``) by SHA-256[:12] of the
dropped array as Rust ``serde_json`` writes it (see :func:`_json_arrays`). Hashing the
request's text again finds the original without a stored copy, which is what
zero-data-retention deployments need and what survives a restart, a store TTL
expiry or a request landing on another replica.

The index lives only as long as the object holding it (one request or turn),
is built on first lookup, and holds references into the request it came from.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from typing import Any

#: SmartCrusher row-drop marker hashes are this long (``hash_canonical`` in
#: crates/headroom-core/src/transforms/smart_crusher/crusher.rs).
_ROW_HASH_CHARS = 12
#: Most text one index hashes, and the largest text it parses as JSON. A
#: request past the first is indexed only up to it (later text misses, as if
#: the store had no entry), so a huge request costs bounded CPU.
MAX_INDEXED_CHARS = 64 * 1024 * 1024
MAX_JSON_CHARS = 8 * 1024 * 1024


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
    """``text`` and the sections the content router compresses one by one.

    Mirrors ``ContentRouter._compress_mixed``: custom-tag blocks are replaced
    by placeholders before splitting (with and without
    ``compress_tagged_content``, since the router's setting is not known
    here), so a section next to a tag block is the same text the router
    hashed. A section holding a placeholder is passed through by the router
    and never hashed.
    """
    yield text
    if "\n" not in text:
        return
    from headroom.transforms.mixed_content import split_into_sections
    from headroom.transforms.tag_protector import protect_tags

    seen = {text}
    sources: list[tuple[str, tuple[str, ...]]] = [(text, ())]
    for compress_tagged in (False, True):
        cleaned, protected = protect_tags(text, compress_tagged_content=compress_tagged)
        if protected:
            sources.append((cleaned, tuple(placeholder for placeholder, _ in protected)))
    for source, placeholders in sources:
        for section in split_into_sections(source, isolate=placeholders):
            content = section.content
            if content in seen or any(ph in content for ph in placeholders):
                continue
            seen.add(content)
            yield content


class _Number(str):
    """A JSON number kept as its source token, as ``arbitrary_precision`` does."""


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")  # serde_json refuses NaN/Infinity too


def _json_arrays(text: str) -> Iterator[str]:
    """Every array in ``text`` (parsed as JSON) in SmartCrusher's canonical form.

    That form is ``serde_json::to_string`` with the workspace's
    ``preserve_order`` and ``arbitrary_precision`` features: compact, keys in
    source order, numbers as written, strings escaped only where JSON requires
    (which ``json.dumps(..., ensure_ascii=False)`` matches). A string value that
    is itself a JSON document is searched too, as SmartCrusher recurses into it.
    """
    head = text.lstrip()[:1]
    if head not in ("[", "{") or len(text) > MAX_JSON_CHARS:
        return
    try:
        doc = json.loads(text, parse_int=_Number, parse_float=_Number, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        return
    found: list[str] = []
    nested: list[str] = []

    def write(node: Any) -> str:
        if isinstance(node, _Number):
            return str(node)
        if isinstance(node, str):
            if node.lstrip()[:1] in ("[", "{"):
                nested.append(node)
            return json.dumps(node, ensure_ascii=False)
        if node is True:
            return "true"
        if node is False:
            return "false"
        if node is None:
            return "null"
        if isinstance(node, dict):
            return (
                "{"
                + ",".join(
                    json.dumps(k, ensure_ascii=False) + ":" + write(v) for k, v in node.items()
                )
                + "}"
            )
        out = "[" + ",".join(write(item) for item in node) + "]"
        found.append(out)
        return out

    try:
        write(doc)
    except RecursionError:
        return
    yield from found
    for inner in nested:
        yield from _json_arrays(inner)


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
            budget = MAX_INDEXED_CHARS
            for text in _strings(self._history):
                if len(text) > budget:
                    break
                budget -= len(text)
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
                        else:
                            index.setdefault(md5, candidate)
                    for array in _json_arrays(candidate):
                        # A lone surrogate is a valid JSON escape but no producer hashed it.
                        array_data = array.encode("utf-8", errors="surrogatepass")
                        digest = hashlib.sha256(array_data).hexdigest()
                        index.setdefault(digest[:_ROW_HASH_CHARS], array)
            self._index = index
        return self._index.get(hash_key.lower())
