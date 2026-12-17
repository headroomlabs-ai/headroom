"""Content-free recipes for compressed blocks.

A recipe rebuilds one compressor output from that block's original bytes,
which the client re-sends every turn. It holds only:

* ``Keep(start, length)``: a span of the original, by offset;
* ``Marker(template_id, numbers)``: a fixed marker from :data:`TEMPLATES`
  (code, not customer text) with numeric arguments such as a line count;
* ``Lit(s)``: punctuation and whitespace only (:func:`literal_allowed`):
  no letters, no digits.

So a cache of recipes keyed by an HMAC under a per-process secret holds no
customer text: without the original, a recipe is offsets, lengths, counts and
punctuation. :func:`derive` aligns any compressor's output with its input, so
no compressor changes; output it cannot express this way (a compressor that
rewrote content, e.g. re-serialised JSON) gets no recipe and is recomputed.
:func:`apply` is checked against the real output before a recipe is kept.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import zlib
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ..parser import CCR_RETRIEVAL_MARKER_RE

logger = logging.getLogger(__name__)

#: Op codes (the low two bits of each op's tag).
_KEEP, _MARKER, _LIT = 0, 1, 2
#: A run of the original shorter than this is only kept when nothing else fits.
MIN_KEEP = 4
#: Numbers a marker may carry: up to 9 digits, no leading zero.
_NUM = r"(0|[1-9][0-9]{0,8})"

CCR_MARKER_RE = CCR_RETRIEVAL_MARKER_RE

_EXTRA_SYMBOLS = frozenset("…→←↑↓─│├└┌┐┘┬┴┼•·—–⋯▸▾✓✗")


def literal_allowed(text: str) -> bool:
    """True when ``text`` is only whitespace, ASCII punctuation or a few symbols."""
    return all(
        (ch.isspace() or ch in _EXTRA_SYMBOLS or (ch.isascii() and not ch.isalnum())) for ch in text
    )


@dataclass(frozen=True)
class Template:
    """A fixed marker string with ``{}`` slots for non-negative integers."""

    fmt: str

    @property
    def regex(self) -> re.Pattern[str]:
        parts = self.fmt.split("{}")
        return re.compile(_NUM.join(re.escape(p) for p in parts))

    def render(self, args: Sequence[int]) -> str:
        return self.fmt.format(*args)


#: Marker texts Headroom's compressors write (found by aligning their output
#: with the input over a corpus of real tool output). Append only: a recipe
#: names a template by its index.
TEMPLATES: tuple[Template, ...] = ()
_TEMPLATE_RX: tuple[re.Pattern[str], ...] = ()
_DEFAULT_TEMPLATES = (
    "... (repeated {} times)",
    "[{} lines omitted]",
    "[{} lines omitted: {} INFO]",
    "[{} lines omitted",
    "[... and {} more matches]",
    "[... and {} more matches in ",
    "[{} files changed, +{} -{} lines]",
    "{} hunks omitted",
    "[... {} frames collapsed]",
    "… {} more items ",
    " __dropped:{}",
    " ...[{} chars of dense machine-generated content elided]... ",
    "[{} lines omitted: {} ERROR]",
    "[{} lines omitted: {} WARN]",
    "[{} lines omitted: {} FAIL",
)


_TEMPLATE_CHARS: frozenset[str] = frozenset()


def set_templates(templates: tuple[Template, ...]) -> None:
    """Install the template table (module init and tests)."""
    global TEMPLATES, _TEMPLATE_RX, _TEMPLATE_CHARS
    TEMPLATES = templates
    _TEMPLATE_RX = tuple(t.regex for t in templates)
    _TEMPLATE_CHARS = frozenset("".join(t.fmt for t in templates) + "0123456789")


Recipe = bytes


def _common_prefix(a: str, i: int, b: str, j: int) -> int:
    """Length of the common prefix of ``a[i:]`` and ``b[j:]``."""
    n = min(len(a) - i, len(b) - j)
    k, step = 0, 64
    while k < n:
        s = min(step, n - k)
        if a[i + k : i + k + s] == b[j + k : j + k + s]:
            k += s
            step *= 2
            continue
        lo, hi = 0, s - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if a[i + k : i + k + mid] == b[j + k : j + k + mid]:
                lo = mid
            else:
                hi = mid - 1
        return k + lo
    return k


class _Grams:
    """Positions of every ``MIN_KEEP``-character run of the original, built on first use.

    Plain ``str.find`` scans the whole original per lookup; a heavily
    fragmented output makes thousands of lookups, so past a few the index pays.
    """

    def __init__(self, original: str) -> None:
        self.original = original
        self.finds = 0
        self.index: dict[str, list[int]] | None = None

    def find(self, probe: str, q: int) -> int:
        """First position of ``probe`` at or after ``q``, else the first anywhere; -1 if none."""
        if self.index is None and len(probe) == MIN_KEEP:
            self.finds += 1
            if self.finds > 32:
                index: dict[str, list[int]] = {}
                o = self.original
                for i in range(len(o) - MIN_KEEP + 1):
                    index.setdefault(o[i : i + MIN_KEEP], []).append(i)
                self.index = index
        if self.index is not None and len(probe) == MIN_KEEP:
            hits = self.index.get(probe)
            if not hits:
                return -1
            j = bisect_left(hits, q)
            return hits[j] if j < len(hits) else hits[0]
        idx = self.original.find(probe, q)
        return idx if idx >= 0 else self.original.find(probe)


def _find_keep(grams: _Grams, output: str, p: int, q: int) -> tuple[int, int]:
    """(start, length) of a long run of the original equal to ``output[p:]``; length 0 if none.

    Looks near the previous keep first, then anywhere; extends the first hit.
    """
    probe = output[p : p + MIN_KEEP]
    if len(probe) < MIN_KEEP:
        return 0, 0
    idx = grams.find(probe, q)
    if idx < 0:
        return 0, 0
    return idx, _common_prefix(output, p, grams.original, idx)


def _match_template(output: str, p: int) -> tuple[int, tuple[int, ...], int]:
    """(template id, numbers, length) of the longest template at ``output[p]``; id -1 if none."""
    best: tuple[int, tuple[int, ...], int] = (-1, (), 0)
    for tid, rx in enumerate(_TEMPLATE_RX):
        m = rx.match(output, p)
        if m is not None and m.end() - p > best[2]:
            best = (tid, tuple(int(g) for g in m.groups()), m.end() - p)
    return best


def derive(original: str, output: str, *, max_ops: int | None = None) -> Recipe | None:
    """A recipe with ``apply(recipe, original) == output``, or None if there is none.

    None when some output text is neither a run of the original, a marker
    template, nor allowed punctuation/whitespace, or when the recipe would
    need more than ``max_ops`` ops (default: one per 2 output characters).
    """
    if max_ops is None:
        max_ops = 16 + len(output) // 2
    # Fail fast on output text that is in no form in the input (a rewrite).
    present = set(original) | _TEMPLATE_CHARS
    if any(ch not in present and not literal_allowed(ch) for ch in set(output)):
        return None
    grams = _Grams(original)
    ops: list[tuple[int, ...]] = []
    pending_lit: list[str] = []

    def flush_lit() -> bool:
        text = "".join(pending_lit)
        pending_lit.clear()
        # Short pieces keep the shared table small (whitespace runs vary).
        for i in range(0, len(text), _LITERAL_MAX_CHARS):
            lit_id = _intern_literal(text[i : i + _LITERAL_MAX_CHARS])
            if lit_id < 0:
                return False
            ops.append((_LIT, lit_id))
        return True

    p, q, n = 0, 0, len(output)
    while p < n:
        if len(ops) > max_ops:
            return None
        run = _common_prefix(output, p, original, q) if q < len(original) else 0
        if run >= MIN_KEEP or (run and p + run == n):
            start = q
        else:
            start, run = _find_keep(grams, output, p, q)
        tid, args, tlen = _match_template(output, p) if _TEMPLATE_RX else (-1, (), 0)
        if tid >= 0 and tlen >= run:
            if not flush_lit():
                return None
            ops.append((_MARKER, tid, *args))
            p += tlen
            continue
        if run >= MIN_KEEP:
            if not flush_lit():
                return None
            ops.append((_KEEP, start, run))
            p += run
            q = start + run
            continue
        ch = output[p]
        if literal_allowed(ch):
            pending_lit.append(ch)
            p += 1
            continue
        # A short run (a letter or digit the compressor moved): keep it by offset.
        idx = original.find(ch, q)
        if idx < 0:
            idx = original.find(ch)
        if idx < 0 or not flush_lit():
            return None
        short = max(1, _common_prefix(output, p, original, idx))
        ops.append((_KEEP, idx, short))
        p += short
        q = idx + short
    if not flush_lit():
        return None
    return _encode(ops)


# ---------------------------------------------------------------- packing
#
# A recipe is one ``bytes``: per op a varint tag ``(value << 2) | op`` and,
# for some ops, more varints. Keep: value = zigzag(start - end of the
# previous keep), then the length; most keeps continue where the last one
# ended, so they cost 2-3 bytes. Literal: value = id in the process-wide
# literal table (punctuation strings, shared by every recipe). Marker:
# value = template id, then the argument count and the arguments.

#: Interned literal strings (punctuation and whitespace only), by id.
_LITERALS: list[str] = []
_LITERAL_IDS: dict[str, int] = {}
_LITERALS_MAX = 65536
_LITERAL_MAX_CHARS = 16
_literals_full_logged = False
_literals_lock = threading.Lock()


def _intern_literal(text: str) -> int:
    """The id of a punctuation literal in the shared table; -1 when the table is full."""
    with _literals_lock:
        lit_id = _LITERAL_IDS.get(text)
        if lit_id is None:
            if not literal_allowed(text):
                return -1
            if len(_LITERALS) >= _LITERALS_MAX:
                global _literals_full_logged
                if not _literals_full_logged:
                    _literals_full_logged = True
                    logger.warning(
                        "recipe literal table is full (%d); output needing a new "
                        "literal is recomputed instead of cached",
                        _LITERALS_MAX,
                    )
                return -1
            lit_id = len(_LITERALS)
            _LITERALS.append(text)
            _LITERAL_IDS[text] = lit_id
        return lit_id


def literal_table() -> tuple[str, ...]:
    """Every interned literal (for inspection and tests)."""
    with _literals_lock:
        return tuple(_LITERALS)


def _varint(out: bytearray, value: int) -> None:
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    """The varint at ``buf[i:]`` and the index after it (IndexError if cut short)."""
    value, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if b < 0x80:
            return value, i
        shift += 7


def _encode(ops: list[tuple[int, ...]]) -> bytes:
    out = bytearray()
    q = 0
    for op in ops:
        if op[0] == _KEEP:
            delta = op[1] - q
            _varint(out, ((delta << 1) ^ (delta >> 63)) << 2 | _KEEP)
            _varint(out, op[2])
            q = op[1] + op[2]
        elif op[0] == _LIT:
            _varint(out, op[1] << 2 | _LIT)
        else:
            _varint(out, op[1] << 2 | _MARKER)
            _varint(out, len(op) - 2)
            for a in op[2:]:
                _varint(out, a)
    return bytes(out)


def _decode(recipe: Recipe) -> list[tuple[int, ...]]:
    """The ops of a packed recipe, keeps with absolute offsets."""
    ops: list[tuple[int, ...]] = []
    i, n, q = 0, len(recipe), 0

    def varint() -> int:
        nonlocal i
        value, i = _read_varint(recipe, i)
        return value

    while i < n:
        tag = varint()
        op, value = tag & 3, tag >> 2
        if op == _KEEP:
            start = q + ((value >> 1) ^ -(value & 1))
            if start < 0:
                raise ValueError("negative keep offset in a recipe")
            length = varint()
            ops.append((_KEEP, start, length))
            q = start + length
        elif op == _LIT:
            ops.append((_LIT, value))
        elif op == _MARKER:
            count = varint()
            ops.append((_MARKER, value, *(varint() for _ in range(count))))
        else:
            raise ValueError(f"unknown recipe op {op}")
    return ops


def apply(recipe: Recipe, original: str) -> str:
    """Rebuild the compressed text from ``original``."""
    out: list[str] = []
    literals = _LITERALS
    for op in _decode(recipe):
        if op[0] == _KEEP:
            out.append(original[op[1] : op[1] + op[2]])
        elif op[0] == _LIT:
            out.append(literals[op[1]])
        else:
            out.append(TEMPLATES[op[1]].render(op[2:]))
    return "".join(out)


def is_content_free(recipe: Recipe) -> bool:
    """Structural check: literals are interned punctuation, markers are known templates."""
    try:
        ops = _decode(recipe)
    except (IndexError, ValueError):
        return False
    with _literals_lock:
        n_literals = len(_LITERALS)
    for op in ops:
        if op[0] == _LIT:
            # Interned literals passed literal_allowed; ids only grow.
            if not 0 <= op[1] < n_literals:
                return False
        elif op[0] == _MARKER:
            if not 0 <= op[1] < len(TEMPLATES) or any(not 0 <= a < 10**9 for a in op[2:]):
                return False
        elif op[0] != _KEEP:
            return False
    return True


def op_count(recipe: Recipe) -> int:
    """Number of ops in a recipe."""
    return len(_decode(recipe))


# ---------------------------------------------------------------- JSON trees
#
# A JSON recipe maps one JSON document to another of the same shape (same
# keys in the same order, same list lengths, same non-string values) whose
# string values may differ. It is ``b"T"``, the number of changed strings,
# then per changed string: the gap since the previous one (counting every
# string value in document order), the length of its text recipe, and that
# recipe. A text recipe over a string value sees its decoded text, so escaped
# JSON inside a string costs no extra ops. Documents of another shape get a
# text recipe over the whole document instead, prefixed ``b"S"``.


def _string_slots(doc: Any) -> list[tuple[Any, Any]]:
    """Every string value of ``doc`` as ``(container, key)``, in document order."""
    slots: list[tuple[Any, Any]] = []
    stack: list[Any] = [doc]
    while stack:
        node = stack.pop()
        items = node.items() if isinstance(node, dict) else enumerate(node)
        children = []
        for k, v in items:
            if isinstance(v, str):
                slots.append((node, k))
            elif isinstance(v, (dict, list)):
                children.append(v)
            # Strings of a container come before its children's: a fixed order.
        stack.extend(reversed(children))
    return slots


def _same_shape(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and list(a) == list(b)
            and all(_same_shape(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_same_shape, a, b))
    if isinstance(a, str):
        return isinstance(b, str)
    return type(a) is type(b) and a == b


def derive_json(original: str, output: str) -> Recipe | None:
    """A recipe with ``apply_json(recipe, original) == output`` for two JSON documents."""
    src, dst = json.loads(original), json.loads(output)
    if not isinstance(src, (dict, list)) or not _same_shape(src, dst):
        text = derive(original, output)
        return None if text is None else b"S" + text
    out = bytearray(b"T")
    changed: list[tuple[int, bytes]] = []
    for i, ((sc, sk), (dc, dk)) in enumerate(zip(_string_slots(src), _string_slots(dst))):
        if sc[sk] != dc[dk]:
            recipe = derive(sc[sk], dc[dk])
            if recipe is None:  # one string has no recipe: try the whole document
                text = derive(original, output)
                return None if text is None else b"S" + text
            changed.append((i, recipe))
    _varint(out, len(changed))
    last = 0
    for i, recipe in changed:
        _varint(out, i - last)
        _varint(out, len(recipe))
        out += recipe
        last = i
    return bytes(out)


def _json_parts(recipe: Recipe) -> list[tuple[int, bytes]]:
    """``(string index, text recipe)`` per changed string of a ``b"T"`` recipe."""
    parts: list[tuple[int, bytes]] = []
    i, idx = 1, 0

    def varint() -> int:
        nonlocal i
        value, i = _read_varint(recipe, i)
        return value

    for _ in range(varint()):
        idx += varint()
        n = varint()
        parts.append((idx, recipe[i : i + n]))
        i += n
    if i != len(recipe):
        raise ValueError("trailing bytes in a JSON recipe")
    return parts


def apply_json_value(recipe: Recipe, original: str) -> Any:
    """The output document of a JSON recipe, parsed."""
    if recipe[:1] == b"S":
        return json.loads(apply(recipe[1:], original))
    doc = json.loads(original)
    parts = _json_parts(recipe)
    if parts:
        slots = _string_slots(doc)
        for idx, text_recipe in parts:
            node, k = slots[idx]
            node[k] = apply(text_recipe, node[k])
    return doc


def apply_json(recipe: Recipe, original: str) -> str:
    """The output document of a JSON recipe, serialised as the tail memo does."""
    if recipe[:1] == b"S":
        return apply(recipe[1:], original)
    return json.dumps(apply_json_value(recipe, original), ensure_ascii=False)


def is_content_free_json(recipe: Recipe) -> bool:
    """Every text recipe inside a JSON recipe is content-free."""
    if recipe[:1] == b"S":
        return is_content_free(recipe[1:])
    if recipe[:1] != b"T":
        return False
    try:
        parts = _json_parts(recipe)
    except (IndexError, ValueError):
        return False
    return all(is_content_free(r) for _, r in parts)


# ---------------------------------------------------------------- storage
#
# Stores keep recipes packed: one header byte, then the recipe as is (0) or
# raw-deflated (1) when that is shorter. Long recipes repeat their own op
# patterns (a kept line, a newline, the next kept line), so deflate halves them.
_PLAIN, _DEFLATED = b"\x00", b"\x01"
_PACK_MIN = 32


def pack(recipe: Recipe) -> bytes:
    """A recipe as a store keeps it (see :func:`unpack`)."""
    if len(recipe) >= _PACK_MIN:
        c = zlib.compressobj(9, zlib.DEFLATED, -15)
        small = c.compress(recipe) + c.flush()
        if len(small) < len(recipe):
            return _DEFLATED + small
    return _PLAIN + recipe


def unpack(stored: bytes) -> Recipe:
    """The recipe a store kept with :func:`pack`."""
    if stored[:1] == _DEFLATED:
        return zlib.decompress(stored[1:], -15)
    return stored[1:]


def recipe_size(recipe: Recipe) -> int:
    """Bytes a recipe takes (the shared literal table is counted once, elsewhere)."""
    return len(recipe)


def serialise(recipe: Recipe) -> str:
    """The recipe as text: ``K start len``, ``L literal id``, ``M template args``."""
    names = {_KEEP: "K", _LIT: "L", _MARKER: "M"}
    return ";".join(names[op[0]] + "," + ",".join(map(str, op[1:])) for op in _decode(recipe))


set_templates(tuple(Template(t) for t in _DEFAULT_TEMPLATES))

# Deriving a recipe costs more than applying one (up to tens of ms on a large
# fragmented output), so it runs off the request path: a recipe that is not
# ready yet is a miss, recomputed to the same bytes.
_MAX_PENDING = 256
#: Originals longer than this get no recipe (recomputed instead).
MAX_ORIGINAL_CHARS = 256 * 1024
_pending = threading.BoundedSemaphore(_MAX_PENDING)
_deriver = ThreadPoolExecutor(max_workers=1, thread_name_prefix="headroom-recipe")


#: HMAC keys whose output has no recipe, so it is not derived again every turn.
_NO_RECIPE_MAX = 65536
_no_recipe: OrderedDict[str | bytes, None] = OrderedDict()
_no_recipe_lock = threading.Lock()


def derive_later(
    store: Callable[[Recipe], None],
    original: str,
    output: str,
    key: str | bytes,
    *,
    json_tree: bool = False,
) -> None:
    """Derive in the background and pass a verified, content-free recipe to ``store``.

    ``key`` (an HMAC from :func:`keyed`) names the block; one that had no
    recipe before is skipped. Dropped (never derived) when too many are pending.
    With ``json_tree`` the texts are JSON documents and the recipe is a
    :func:`derive_json` recipe.
    """
    derive_fn, apply_fn, check = (
        (derive_json, apply_json, is_content_free_json)
        if json_tree
        else (derive, apply, is_content_free)
    )
    if len(original) > MAX_ORIGINAL_CHARS:
        return  # the n-gram index would cost too much memory and GIL time
    with _no_recipe_lock:
        if key in _no_recipe:
            return
    if not _pending.acquire(blocking=False):
        return

    def run() -> None:
        try:
            recipe = derive_fn(original, output)
            if recipe is not None and check(recipe) and apply_fn(recipe, original) == output:
                store(pack(recipe))
                return
        except (ValueError, IndexError, OverflowError, RecursionError):
            # A derivation bug costs a recompute, never a request; say so.
            logger.exception(
                "recipe derivation failed for block %s; it will be recomputed",
                (key.hex() if isinstance(key, bytes) else key)[:12],
            )
        finally:
            _pending.release()
        with _no_recipe_lock:
            _no_recipe[key] = None
            while len(_no_recipe) > _NO_RECIPE_MAX:
                _no_recipe.popitem(last=False)

    try:
        _deriver.submit(run)
    except RuntimeError:  # the executor is shut down (interpreter exit)
        _pending.release()


def drain() -> None:
    """Wait until every pending derivation is done (tests and benchmarks)."""
    _deriver.submit(lambda: None).result()


# A per-process key, never written anywhere: cache keys cannot be linked to
# content by anyone without this process's memory, nor across processes.
_SECRET = secrets.token_bytes(32)


def keyed(key: str) -> str:
    """HMAC-SHA256 of a cache key under the per-process secret, 128 bits as hex."""
    return keyed_bytes(key).hex()


def keyed_bytes(key: str) -> bytes:
    """HMAC-SHA256 of a cache key under the per-process secret, first 16 bytes."""
    return hmac.new(_SECRET, key.encode(), hashlib.sha256).digest()[:16]
