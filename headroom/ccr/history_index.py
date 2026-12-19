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
import re
from collections.abc import Generator, Iterator
from typing import Any, NamedTuple

#: SmartCrusher row-drop marker hashes are this long (``hash_canonical`` in
#: crates/headroom-core/src/transforms/smart_crusher/crusher.rs).
_ROW_HASH_CHARS = 12
#: Most text one index hashes, and the largest text it parses as JSON. A
#: request past the first is indexed only up to it (later text misses, as if
#: the store had no entry), so a huge request costs bounded CPU.
MAX_INDEXED_CHARS = 64 * 1024 * 1024
MAX_JSON_CHARS = 8 * 1024 * 1024
#: Most text serializing one JSON text's arrays may write, per char of it.
MAX_SERIALIZED_FACTOR = 4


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


#: serde_json's ``arbitrary_precision`` keeps a number as written, except
#: that an exponent is lowercased and given a sign (``1E3`` -> ``1e+3``).
_EXPONENT = re.compile(r"[eE]([+-]?)")


class _Number(str):
    """A JSON number token as serde_json keeps it (see :data:`_EXPONENT`)."""


def _number(token: str) -> _Number:
    return _Number(_EXPONENT.sub(lambda m: "e" + (m.group(1) or "+"), token))


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")  # serde_json refuses NaN/Infinity too


class _OverBudget(Exception):
    """Nested arrays wrote more than their share; see :func:`_json_arrays`."""


def _json_arrays(text: str) -> Iterator[str]:
    """Every array in ``text`` (parsed as JSON) in SmartCrusher's canonical form.

    That form is ``serde_json::to_string`` with the workspace's
    ``preserve_order`` and ``arbitrary_precision`` features: compact, keys in
    source order, numbers as written (exponents aside, see :data:`_EXPONENT`),
    strings escaped only where JSON requires (which ``json.dumps(...,
    ensure_ascii=False)`` matches). A string value that is itself a JSON
    document is searched too, as SmartCrusher recurses into it.

    Arrays come out one at a time, innermost first, always in the same order
    (:class:`_ArrayRef` relies on it). Only arrays and what they hold are
    serialized: an object outside every array is walked, never written, so
    metadata beside a row array costs nothing. An array holds its
    descendants' text, so nesting repeats work; the text of arrays nested in
    another array is capped at :data:`MAX_SERIALIZED_FACTOR` times ``text``'s
    length. Past the cap an outermost array is given up, but its independent
    siblings are still written (outermost arrays are disjoint, so together
    they cost about ``text``'s length): later outermost arrays come out whole,
    without their descendants, charging the text they repeat to a second cap
    of the same size, so a row array with list-valued fields is found in
    either sibling order.
    """
    head = text.lstrip()[:1]
    if head not in ("[", "{") or len(text) > MAX_JSON_CHARS:
        return
    try:
        doc = json.loads(text, parse_int=_number, parse_float=_number, parse_constant=_no_constant)
    except (ValueError, RecursionError):
        return
    # budget[0] while descendants come out too; budget[1] once it is spent.
    budget = [MAX_SERIALIZED_FACTOR * len(text)] * 2
    emit_descendants = [True]
    nested: list[str] = []

    def write(node: Any, depth: int) -> Generator[str, None, str]:
        """Serialize ``node``, inside ``depth`` enclosing arrays (>= 1)."""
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
            members = []
            for key, value in node.items():
                members.append(
                    json.dumps(key, ensure_ascii=False) + ":" + (yield from write(value, depth))
                )
            return "{" + ",".join(members) + "}"
        items = []
        for item in node:
            items.append((yield from write(item, depth + 1)))
        out = "[" + ",".join(items) + "]"
        if depth > 0:  # repeats text an enclosing array writes again
            slot = 0 if emit_descendants[0] else 1
            budget[slot] -= len(out)
            if budget[slot] < 0:
                raise _OverBudget
            if not emit_descendants[0]:
                return out
        yield out
        return out

    def discover(node: Any) -> Iterator[str]:
        """Write each outermost array under ``node``; walk everything else."""
        stack = [node]
        while stack:
            current = stack.pop()
            if isinstance(current, dict):
                stack.extend(reversed(list(current.values())))
            elif isinstance(current, list):
                try:
                    yield from write(current, 0)
                except _OverBudget:
                    # This array's nesting is too deep; siblings stay, written
                    # whole from here on.
                    emit_descendants[0] = False
            elif isinstance(current, str) and current.lstrip()[:1] in ("[", "{"):
                nested.append(current)

    try:
        yield from discover(doc)
    except RecursionError:
        return
    for inner in nested:
        yield from _json_arrays(inner)


class _ArrayRef(NamedTuple):
    """Where a row-drop original is: the ``ordinal``-th array of ``text``.

    The index keeps this rather than the array's text, which for nested
    arrays would repeat each descendant once per ancestor.
    """

    text: str
    ordinal: int

    def resolve(self) -> str | None:
        for n, array in enumerate(_json_arrays(self.text)):
            if n == self.ordinal:
                return array
        return None


class HistoryIndex:
    """Map a CCR hash to the original text found in a request's history."""

    def __init__(self, history: Any) -> None:
        self._history = history
        self._index: dict[str, str | _ArrayRef] | None = None

    @property
    def searchable(self) -> bool:
        """True when there is a request to search."""
        return self._history is not None

    def contains(self, hash_key: str) -> bool:
        """True when the history answers ``hash_key``.

        Membership only: a row-drop original is not re-serialized, so
        ownership checks stay cheap however many row markers miss the store.
        """
        if self._history is None:
            return False
        return hash_key.lower() in self._entries()

    def get(self, hash_key: str) -> str | None:
        if self._history is None:
            return None
        found = self._entries().get(hash_key.lower())
        return found.resolve() if isinstance(found, _ArrayRef) else found

    def _entries(self) -> dict[str, str | _ArrayRef]:
        if self._index is None:
            # Built in full before it is kept: a failure part-way must not
            # leave a partial index that later lookups trust.
            index: dict[str, str | _ArrayRef] = {}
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
                    for ordinal, array in enumerate(_json_arrays(candidate)):
                        try:
                            array_data = array.encode("utf-8")
                        except UnicodeEncodeError:  # serde_json refuses a lone surrogate
                            continue
                        digest = hashlib.sha256(array_data).hexdigest()
                        index.setdefault(digest[:_ROW_HASH_CHARS], _ArrayRef(candidate, ordinal))
            self._index = index
        return self._index
