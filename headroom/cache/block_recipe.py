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
import logging
import re
import secrets
import threading
from array import array
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..parser import CCR_RETRIEVAL_MARKER_RE

logger = logging.getLogger(__name__)

#: Op codes inside a recipe's int array.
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


Recipe = tuple[bytes, tuple[str, ...]]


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
    ints: list[int] = []
    lits: list[str] = []
    lit_index: dict[str, int] = {}
    pending_lit: list[str] = []
    ops = 0

    def flush_lit() -> None:
        nonlocal ops
        if pending_lit:
            s = "".join(pending_lit)
            pending_lit.clear()
            ints.extend((_LIT, lit_index.setdefault(s, len(lit_index))))
            if len(lit_index) > len(lits):
                lits.append(s)
            ops += 1

    p, q, n = 0, 0, len(output)
    while p < n:
        if ops > max_ops:
            return None
        run = _common_prefix(output, p, original, q) if q < len(original) else 0
        if run >= MIN_KEEP or (run and p + run == n):
            start = q
        else:
            start, run = _find_keep(grams, output, p, q)
        tid, args, tlen = _match_template(output, p) if _TEMPLATE_RX else (-1, (), 0)
        if tid >= 0 and tlen >= run:
            flush_lit()
            ints.extend((_MARKER, tid, len(args), *args))
            ops += 1
            p += tlen
            continue
        if run >= MIN_KEEP:
            flush_lit()
            ints.extend((_KEEP, start, run))
            ops += 1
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
        if idx < 0:
            return None
        flush_lit()
        short = max(1, _common_prefix(output, p, original, idx))
        ints.extend((_KEEP, idx, short))
        ops += 1
        p += short
        q = idx + short
    flush_lit()
    return array("i", ints).tobytes(), tuple(lits)


def apply(recipe: Recipe, original: str) -> str:
    """Rebuild the compressed text from ``original``."""
    raw, lits = recipe
    ints = array("i")
    ints.frombytes(raw)
    out: list[str] = []
    i, n = 0, len(ints)
    while i < n:
        op = ints[i]
        if op == _KEEP:
            s = ints[i + 1]
            out.append(original[s : s + ints[i + 2]])
            i += 3
        elif op == _LIT:
            out.append(lits[ints[i + 1]])
            i += 2
        else:
            k = ints[i + 2]
            out.append(TEMPLATES[ints[i + 1]].render(ints[i + 3 : i + 3 + k]))
            i += 3 + k
    return "".join(out)


def is_content_free(recipe: Recipe) -> bool:
    """Structural check: literals are punctuation/whitespace, markers are known templates."""
    raw, lits = recipe
    if not all(literal_allowed(s) for s in lits):
        return False
    ints = array("i")
    ints.frombytes(raw)
    i, n = 0, len(ints)
    while i < n:
        op = ints[i]
        if op == _KEEP:
            i += 3
        elif op == _LIT:
            i += 2
        elif op == _MARKER and 0 <= ints[i + 1] < len(TEMPLATES):
            if any(not 0 <= a < 10**9 for a in ints[i + 3 : i + 3 + ints[i + 2]]):
                return False
            i += 3 + ints[i + 2]
        else:
            return False
    return True


def recipe_size(recipe: Recipe) -> int:
    """Bytes a recipe takes when serialised (ints plus literal text)."""
    return len(recipe[0]) + sum(len(s.encode()) for s in recipe[1])


def serialise(recipe: Recipe) -> str:
    """The recipe as text (numbers in decimal, then the literals), for inspection and tests."""
    ints = array("i")
    ints.frombytes(recipe[0])
    return ",".join(map(str, ints)) + "|" + "\x00".join(recipe[1])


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
_no_recipe: OrderedDict[str, None] = OrderedDict()
_no_recipe_lock = threading.Lock()


def derive_later(store: Callable[[Recipe], None], original: str, output: str, key: str) -> None:
    """Derive in the background and pass a verified, content-free recipe to ``store``.

    ``key`` (an HMAC from :func:`keyed`) names the block; one that had no
    recipe before is skipped. Dropped (never derived) when too many are pending.
    """
    if len(original) > MAX_ORIGINAL_CHARS:
        return  # the n-gram index would cost too much memory and GIL time
    with _no_recipe_lock:
        if key in _no_recipe:
            return
    if not _pending.acquire(blocking=False):
        return

    def run() -> None:
        try:
            recipe = derive(original, output)
            if recipe is not None and is_content_free(recipe) and apply(recipe, original) == output:
                store(recipe)
                return
        except (ValueError, IndexError, OverflowError):
            # A derivation bug costs a recompute, never a request; say so.
            logger.exception(
                "recipe derivation failed for block %s; it will be recomputed", key[:12]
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
    """HMAC-SHA256 of a cache key under the per-process secret."""
    return hmac.new(_SECRET, key.encode(), hashlib.sha256).hexdigest()
