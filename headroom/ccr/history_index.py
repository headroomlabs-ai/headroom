"""Answer ``headroom_retrieve`` from the request's own history.

Clients resend the whole uncompressed conversation every turn, so the original
behind a compression marker is usually already in the incoming request. Marker
hashes are content hashes of that original: ``CompressionStore.store`` keys by
SHA-256[:24], the Rust log/search compressors by MD5[:24], SmartCrusher's
offloaded strings (``<<ccr:HASH,KIND,SIZE>>``) by SHA-256[:12] of the string,
and its row-drop markers (``<<ccr:HASH N_rows_offloaded>>``) by SHA-256[:12] of the
dropped array as Rust ``serde_json`` writes it (see :func:`_json_arrays`). Hashing the
request's text again finds the original without a stored copy, which is what
zero-data-retention deployments need and what survives a restart, a store TTL
expiry or a request landing on another replica.

The index lives only as long as the object holding it (one request or turn),
is built on first lookup, and holds references into the request it came from.
Across requests, a later turn rehashes only what is new: per text, the process
keeps the IDs it answers and no text. Both are digests keyed with a random
per-process secret, so they cannot confirm a guess at the content. Under
``HEADROOM_STATE=none`` nothing is kept past the request.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
from collections import OrderedDict
from collections.abc import Generator, Iterator
from typing import Any, NamedTuple

from headroom.paths import state_level
from headroom.transforms.content_detector import _decode_concatenated_json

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
#: SmartCrusher offloads only strings longer than this many bytes
#: (``opaque_min_bytes`` in the Rust classifier).
_OPAQUE_MIN_BYTES = 256
#: How deep JSON held in a string, held in JSON, is followed.
_MAX_STRING_NESTING = 8
#: Most IDs remembered across requests (about 30 MB).
_MAX_CACHED_HASHES = 200_000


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
        for inner in nested:
            yield from _json_arrays(inner)
    except RecursionError:
        return
    finally:
        # ``write`` refers to itself, so it and ``nested`` wait for the cycle
        # collector: drop the request's strings now.
        nested.clear()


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


#: Integers are never looked up, and Python refuses very long ones.
_WITHOUT_INTEGERS = json.JSONDecoder(parse_int=lambda _digits: None)


def _offloaded_strings(text: str, depth: int = 0) -> Iterator[str]:
    """Strings inside ``text`` (parsed as JSON) long enough to be offloaded.

    ``{...} {...}`` counts as JSON, as it does for SmartCrusher.
    """
    if len(text) > MAX_JSON_CHARS or text.lstrip()[:1] not in ("[", "{"):
        return
    try:
        stack = _decode_concatenated_json(text, _WITHOUT_INTEGERS)
    except RecursionError:
        return
    if not stack or (len(stack) > 1 and not all(isinstance(item, dict) for item in stack)):
        return
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, str) and len(node) * 4 > _OPAQUE_MIN_BYTES:
            yield node
            if depth < _MAX_STRING_NESTING:
                yield from _offloaded_strings(node, depth + 1)


#: Marks a 12-char key that two different originals share: returning the wrong
#: text is worse than a miss.
_AMBIGUOUS = ""


def _resolve(value: str | _ArrayRef) -> str | None:
    return value.resolve() if isinstance(value, _ArrayRef) else value


def _add_short(
    index: dict[str, str | _ArrayRef],
    digests: dict[str, str],
    data: bytes,
    value: str | _ArrayRef,
) -> None:
    """Add ``value`` under its 12-char key, or mark the key ambiguous.

    Full digests tell originals apart without rebuilding a row array, which
    repeats thousands of times in some documents.
    """
    digest = hashlib.sha256(data).hexdigest()
    key = digest[:_ROW_HASH_CHARS]
    index.setdefault(key, value)
    if digests.setdefault(key, digest) != digest:
        index[key] = _AMBIGUOUS


def _text_entries(text: str) -> dict[str, str | _ArrayRef]:
    """Every hash one string of the request answers."""
    index: dict[str, str | _ArrayRef] = {}
    digests: dict[str, str] = {}
    for candidate in _candidates(text):
        try:
            data = candidate.encode("utf-8")
        except UnicodeEncodeError:  # lone surrogate: no producer hashed it
            continue
        index.setdefault(hashlib.sha256(data).hexdigest()[:24], candidate)
        try:  # Rust marker key; a FIPS build refuses MD5, SHA-256 markers still resolve
            index.setdefault(hashlib.md5(data, usedforsecurity=False).hexdigest()[:24], candidate)
        except ValueError:
            pass
        for ordinal, array in enumerate(_json_arrays(candidate)):
            try:
                array_data = array.encode("utf-8")
            except UnicodeEncodeError:  # serde_json refuses a lone surrogate
                continue
            _add_short(index, digests, array_data, _ArrayRef(candidate, ordinal))
        for value in _offloaded_strings(candidate):
            try:
                value_data = value.encode("utf-8")
            except UnicodeEncodeError:
                continue
            if len(value_data) > _OPAQUE_MIN_BYTES:
                _add_short(index, digests, value_data, value)
    return index


#: Keys every cached digest; new in each process, never stored.
_CACHE_SECRET = secrets.token_bytes(32)


def _keyed(data: bytes) -> bytes:
    return hashlib.blake2b(data, key=_CACHE_SECRET, digest_size=16).digest()


#: Keyed digest of a text -> keyed digests of the IDs it answers, oldest first.
_hash_cache: OrderedDict[bytes, frozenset[bytes]] = OrderedDict()
_hash_cache_size = 0
_hash_cache_lock = threading.Lock()


def _ids_of(text: str) -> frozenset[bytes]:
    """Keyed digests of every ID ``text`` answers."""
    global _hash_cache_size
    if state_level() == "none":  # nothing may outlive the request
        return frozenset(_keyed(h.encode()) for h in _text_entries(text))
    key = _keyed(text.encode("utf-8", "surrogatepass"))
    with _hash_cache_lock:
        known = _hash_cache.get(key)
        if known is not None:
            _hash_cache.move_to_end(key)
            return known
    known = frozenset(_keyed(h.encode()) for h in _text_entries(text))
    with _hash_cache_lock:
        # One entry larger than the cache would only flush everything else.
        if key not in _hash_cache and len(known) < _MAX_CACHED_HASHES:
            _hash_cache[key] = known
            _hash_cache_size += len(known) + 1
            while _hash_cache_size > _MAX_CACHED_HASHES:
                _hash_cache_size -= len(_hash_cache.popitem(last=False)[1]) + 1
    return known


class HistoryIndex:
    """Map a CCR hash to the original text found in a request's history."""

    def __init__(self, history: Any) -> None:
        self._history = history
        self._owners: dict[bytes, list[str]] | None = None
        self._found: dict[str, str | None] = {}
        #: Entries of the texts looked into, so one request builds each once.
        self._entries: dict[str, dict[str, str | _ArrayRef]] = {}

    @property
    def searchable(self) -> bool:
        """True when there is a request to search."""
        return self._history is not None

    def contains(self, hash_key: str) -> bool:
        """True when some text of the history answers ``hash_key``.

        Membership only: nothing is re-serialized, so ownership checks stay
        cheap however many markers miss the store.
        """
        if self._history is None:
            return False
        return _keyed(hash_key.lower().encode()) in self._texts_by_id()

    def get(self, hash_key: str) -> str | None:
        if self._history is None:
            return None
        key = hash_key.lower()
        if key not in self._found:
            owners = self._texts_by_id().get(_keyed(key.encode()), [])
            found: set[str | None] = set()
            # A 12-char key must agree across every text that answers it.
            for text in dict.fromkeys(owners) if len(key) == _ROW_HASH_CHARS else owners[:1]:
                if text not in self._entries:
                    self._entries[text] = _text_entries(text)
                value = self._entries[text].get(key)
                if value is not None:
                    found.add(None if value == _AMBIGUOUS else _resolve(value))
                if len(found) > 1:
                    break
            self._found[key] = found.pop() if len(found) == 1 else None
        return self._found[key]

    def _texts_by_id(self) -> dict[bytes, list[str]]:
        if self._owners is None:
            # Built in full before it is kept: a failure part-way must not
            # leave a partial index that later lookups trust.
            owners: dict[bytes, list[str]] = {}
            budget = MAX_INDEXED_CHARS
            for text in _strings(self._history):
                if len(text) > budget:
                    break
                budget -= len(text)
                for key in _ids_of(text):
                    owners.setdefault(key, []).append(text)
            self._owners = owners
        return self._owners
