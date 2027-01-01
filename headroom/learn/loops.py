"""Loop detection for Headroom Learn — find repeated tool-call patterns.

A *loop* is the single highest-value pattern for `headroom learn` to catch,
because its token waste scales with the number of repetitions rather than
being a one-time cost. Two loop shapes matter:

1. **Error loops** — the same call fails, the agent retries, it fails again
   (e.g. a wrong path read N times). Every repetition is pure waste.

2. **Re-fetch loops** — a shell command's output is limited or truncated
   (``grep foo | head -50``). When the limit drops what the agent needed, the
   agent re-runs a *variant* of the same command to fetch more (``head -100``,
   a new offset, a narrower pattern). Each call succeeds (``is_error=False``)
   but returns insufficient output, so the loop is invisible to failure-only
   analysis.

This module collapses such variants to a canonical signature, counts the
repetitions, and measures the wasted tokens so the analyzer can (a) surface
loops to the LLM and (b) weight loop-derived recommendations above one-offs.
The analyzer historically ranked recommendations purely by an LLM-guessed
``estimated_tokens_saved`` with a flat confidence — loops had no special
weight at all.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import unquote

from .models import Recommendation, SessionData, ToolCall

# Upper bound on the signature body kept for fuzzy rule matching. Matches the
# width that ``input_summary`` previously imposed, so the majority-overlap rule
# in ``apply_loop_weighting`` keeps behaving exactly as it did before identity
# stopped going through that truncation.
_SIGNATURE_MATCH_LIMIT = 100

# Minimum repetitions of one signature before it counts as a loop. Three is the
# smallest count that distinguishes a loop ("again, and again") from a one-off
# retry ("that failed once, try once more") — matching the analyzer's existing
# "2+ occurrences or explicit user direction" evidence bar but one stricter so
# a single retry is not mislabeled a loop.
DEFAULT_MIN_OCCURRENCES = 3

# Rough bytes-per-token used to convert measured output sizes into a token
# estimate. The analyzer's digest builder uses the same 4:1 approximation.
_BYTES_PER_TOKEN = 4

# Pagination / output-limiting fragments that vary between re-fetch
# attempts but do NOT change which command is being run. Stripping these is
# what collapses ``grep foo | head -50`` and ``grep foo | head -100`` to one
# signature. Order-independent: applied as a global substitution.
_PAGINATION_PATTERNS = [
    r"\|\s*head\s+-n?\s*\d+",  # | head -50, | head -n 50
    r"\|\s*tail\s+-n?\s*\d+",  # | tail -50
    r"-n\s*\d+",  # -n 50 (git log -n 50, grep -n is rare but harmless here)
    r"--max-count[= ]\d+",  # grep --max-count=50
    r"--lines[= ]\d+",
    r"\bhead\s+-\d+",  # head -50
    r"\b(limit|offset)[= ]\d+",  # LIMIT 50 / offset=100 (sql-ish)
    r"\bLIMIT\s+\d+",
    r"\bOFFSET\s+\d+",
]
_PAGINATION_RE = re.compile("|".join(_PAGINATION_PATTERNS), re.IGNORECASE)

# Collapse any remaining bare integers so e.g. line numbers / byte offsets in
# otherwise identical commands do not split a loop into singletons.
_INT_RE = re.compile(r"\b\d+\b")

# A loop's digest line shows its sample input cut to this many chars and its
# first _DIGEST_MAX_INDICES message indices beside its full repeat count.
_SAMPLE_INPUT_CHARS = 120
_DIGEST_MAX_INDICES = 20


@dataclass
class LoopPattern:
    """A repeated tool-call pattern detected within a session.

    ``wasted_tokens`` is a *measured* lower bound (from real output sizes),
    not an LLM guess — for an N-occurrence loop it counts the N-1 redundant
    repetitions, since the first call is legitimate work.
    """

    tool: str
    signature: str  # Canonical, variant-collapsed signature
    sample_input: str  # A human-readable example of the looped call
    count: int
    is_error_loop: bool
    wasted_tokens: int
    msg_indices: list[int] = field(default_factory=list)
    # Names this loop in the digest ("L2"). Set when another loop has the same
    # signature but reads differently there, so a rule has to say which one it
    # is about.
    ref: str = ""
    # Another loop with the same signature also shows the same kind and input.
    # The digest has nothing that tells them apart, so no rule can be credited
    # with one of them.
    ambiguous: bool = False
    # What the call is about, such as the whole file path. ``sample_input`` is
    # cut for the digest, possibly inside the file name a rule gives in full.
    target: str = ""

    def __post_init__(self) -> None:
        self.target = self.target or self.sample_input

    @property
    def kind(self) -> str:
        return "error-loop" if self.is_error_loop else "refetch-loop"


# Input fields that identify a call, per tool. ``ToolCall.input_summary`` reads
# the same fields but is a *display* helper — it cuts Bash commands at 100 chars
# and renders any tool missing from this table as ``str(input_data)[:80]``. Two
# distinct calls sharing a long prefix survive that truncation as equal strings,
# so identity is taken from the untruncated input here instead.
#
# Because identity no longer reads ``input_summary``, a field that distinguishes
# two calls has to be named here to count — adding one to the summary alone
# changes the display and leaves the grouping merged.
#
# Adding a *second* field to a tool listed here also moves it to the structured
# identity form in ``_identity_input``, which ``_PAGINATION_RE`` below is not
# written against — so a second field on ``bash``/``shell`` would stop
# re-fetch variants of one command collapsing.
_IDENTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "bash": ("command",),
    "shell": ("command",),
    "read": ("file_path",),
    # A search is identified by pattern *and* path: the same pattern swept
    # across three service directories is three searches, not a loop. #3455
    # pins this on the display side; identity has to agree or one undoes the
    # other depending on merge order.
    "grep": ("pattern", "path"),
    "glob": ("pattern", "path"),
    "edit": ("file_path",),
    "write": ("file_path",),
}


def _identity_input(tc: ToolCall) -> str:
    """Render a tool call's input in full, for identity comparison.

    Falls back to the whole input mapping — key-sorted so ordering cannot split
    a group — rather than to a truncated ``repr``. The fallback also covers a
    tool that *is* in :data:`_IDENTITY_FIELDS` but carries none of its fields:
    ``normalize_tool_name`` maps provider tools onto the builtin names without
    normalizing their input schema, and an empty identity would collapse every
    such call into one loop — the merge this function exists to prevent.
    """
    data = tc.input_data if isinstance(tc.input_data, dict) else {}
    fields = _IDENTITY_FIELDS.get(tc.name.lower())
    if fields is not None:
        parts = [str(data.get(field, "")) for field in fields]
        if any(parts):
            # A lone field is already unambiguous, and leaving it bare is what
            # the shell pagination normalization below matches against. Two or
            # more have to carry their own boundaries: joined on a space,
            # ("error in src", "logs") and ("error", "in src logs") are two
            # different searches rendering one string — and so one phantom loop.
            # Escaping stays off: ``\u00e9`` would reach _signature_tokens as a
            # token no recommendation can contain, diluting the majority overlap
            # apply_loop_weighting needs to credit the loop.
            return parts[0] if len(parts) == 1 else json.dumps(parts, ensure_ascii=False)
    try:
        return json.dumps(tc.input_data, sort_keys=True, default=repr, ensure_ascii=False)
    except TypeError:
        # Unorderable keys — not reachable from parsed JSON, but identity is
        # derived from files the user did not write, so it must not raise.
        return str(tc.input_data)


def _canonical_signature(tc: ToolCall) -> str:
    """Collapse a tool call to a signature stable across re-fetch variants.

    For shell commands this strips pagination/limit fragments and bare
    integers so output-limit variants of the same command map together.
    For other tools the identity input is normalized on whitespace only.
    """
    raw = _identity_input(tc).strip()
    if tc.name.lower() in ("bash", "shell"):
        raw = _PAGINATION_RE.sub(" ", raw)
        raw = _INT_RE.sub("N", raw)
    # ``" ".join(split())`` collapses whitespace runs and strips, identically to
    # ``re.sub(r"\s+", " ", raw).strip()`` but without the regex engine walking the
    # whole input — the dominant cost now that the signature is the untruncated one.
    raw = " ".join(raw.split()).lower()
    return f"{tc.name.lower()}::{raw}"


def _group_key(identity: str) -> str:
    """Fixed-size grouping key for a call identity.

    The identity is lossless, so it can be as large as the tool input itself.
    Hashing keeps the grouping tables bounded regardless of input size; the
    digest is never surfaced, only used to bucket identical calls.
    """
    return hashlib.blake2b(identity.encode("utf-8", "replace"), digest_size=16).hexdigest()


def _changed_file(tc: ToolCall) -> bool:
    return not tc.is_error and tc.name.lower() in ("edit", "write")


def _call_identity(tc: ToolCall, signature: str) -> str:
    """What a call must share with another one to count as its repetition.

    That is the signature, except for a successful Edit or Write. Those changed
    the file, so ten different edits of one file are ten pieces of work and the
    rest of the input has to match too. Failed ones group by file alone: an
    agent that cannot match ``old_string`` usually tries a different one each
    time. The signature itself stays the file, which is what a recommendation
    about the loop names.
    """
    if not _changed_file(tc):
        return signature
    try:
        rest = json.dumps(tc.input_data, sort_keys=True, default=repr, ensure_ascii=False)
    except TypeError:  # unorderable keys, see _identity_input
        rest = str(tc.input_data)
    return f"{signature}::{rest}"


def _fuzzy_signature(signature: str) -> str:
    """Bounded form of a canonical signature, for fuzzy rule matching.

    ``LoopPattern.signature`` is consumed only by :func:`_signature_tokens`,
    which requires a *majority* of its tokens to appear in a recommendation. An
    unbounded signature would put that threshold out of reach for large inputs
    and silently strip real loops of their measured-waste boost, so the stored
    value is capped. Identity still comes from the full signature above.
    """
    name, sep, body = signature.partition("::")
    return f"{name}{sep}{body[:_SIGNATURE_MATCH_LIMIT]}"


def _tokens(tc: ToolCall) -> int:
    """Token estimate for a single call's output."""
    nbytes = tc.output_bytes or len(tc.output)
    return nbytes // _BYTES_PER_TOKEN


def _without_replays(calls: list[ToolCall], seen: set[str]) -> list[ToolCall]:
    """Drop calls whose ``tool_call_id`` is already in ``seen``, recording the rest.

    ``seen`` is mutated, so the caller chooses the scope a replay is judged
    against: a fresh set collapses a transcript's own repeated turns, while a
    set carried across sessions suppresses a resume's replay of earlier ones.
    An id-less call is always kept — nothing identifies it as a replay.
    """
    kept: list[ToolCall] = []
    for call in calls:
        if call.tool_call_id:
            if call.tool_call_id in seen:
                continue
            seen.add(call.tool_call_id)
        kept.append(call)
    return kept


def detect_loops(
    sessions: list[SessionData],
    *,
    min_occurrences: int = DEFAULT_MIN_OCCURRENCES,
) -> list[LoopPattern]:
    """Detect repeated tool-call patterns across sessions.

    Calls are grouped by :func:`_call_identity` *within each session* (a loop is
    a within-conversation phenomenon; the same command in two unrelated
    sessions is not a loop). Groups meeting ``min_occurrences`` become
    ``LoopPattern`` results, sorted by measured wasted tokens descending.

    A call is counted once per ``tool_call_id``. A resumed conversation can be
    written as a fresh transcript that replays earlier turns, which presents the
    same provider-assigned call to the scanner more than once; without this the
    replayed turns would inflate the loop. Calls carrying no id are always
    counted, since nothing identifies them as replays.

    This makes ``tool_call_id`` uniqueness a scanner contract: an id must be
    unique across sessions, not just within one, or two unrelated sessions look
    like one replayed twice. Scanners that synthesize ids scope them by session
    (see ``GeminiPlugin`` and ``OpenCodePlugin``).

    Dedup runs *before* the threshold, twice over. A session is screened on its
    distinct calls, because the question the threshold asks — did this
    conversation repeat itself? — is not answered by one call written into the
    transcript three times. Only then are its calls merged, deduped again
    against the calls already collected for that signature so a resume that
    replays an earlier session adds only what is new. Screening the raw group
    instead would let three sessions that each merely replayed one call
    contribute one real call apiece and clear the bar together, reporting a loop
    no conversation ran.
    """
    groups: dict[str, list[ToolCall]] = {}
    signatures: dict[str, str] = {}
    seen_ids: dict[str, set[str]] = {}
    for session in sessions:
        per_session: dict[str, list[ToolCall]] = {}
        for tc in session.tool_calls:
            sig = _canonical_signature(tc)
            key = _group_key(_call_identity(tc, sig))
            signatures.setdefault(key, sig)
            per_session.setdefault(key, []).append(tc)
        # Merge each session's qualifying groups into the global view keyed by
        # signature so cross-session recurrence of the SAME loop accumulates.
        for key, calls in per_session.items():
            distinct = _without_replays(calls, set())
            if len(distinct) < min_occurrences:
                continue
            bucket = groups.setdefault(key, [])
            bucket.extend(_without_replays(distinct, seen_ids.setdefault(key, set())))

    loops: list[LoopPattern] = []
    for key, calls in groups.items():
        # No post-merge threshold re-check: every group here was seeded by a
        # session that cleared the bar on its own distinct calls, and merging
        # only ever adds.
        count = len(calls)
        is_error_loop = sum(1 for c in calls if c.is_error) >= (count / 2)
        if is_error_loop:
            # Every repetition of a failing call is waste — including the first,
            # since with upfront knowledge it would never have run.
            wasted = sum(_tokens(c) for c in calls)
        else:
            # Re-fetch loop: the first call is legitimate; the N-1 follow-ups
            # are the redundant re-fetches the output truncation provoked.
            per_call = sorted((_tokens(c) for c in calls), reverse=True)
            wasted = sum(per_call[1:])
        loops.append(
            LoopPattern(
                tool=calls[0].name,
                signature=_fuzzy_signature(signatures[key]),
                sample_input=calls[0].input_summary[:_SAMPLE_INPUT_CHARS],
                count=count,
                is_error_loop=is_error_loop,
                wasted_tokens=wasted,
                msg_indices=sorted(c.msg_index for c in calls),
                target=calls[0].input_summary,
            )
        )

    loops.sort(key=lambda lp: lp.wasted_tokens, reverse=True)
    # The signature is lowercased and cut, so targets the digest shows in full
    # can share one. What it shows decides whether they can be told apart.
    by_signature = Counter(lp.signature for lp in loops)
    shown = [(lp.signature, lp.kind, lp.sample_input) for lp in loops]
    by_display = Counter(shown)
    for number, (lp, display) in enumerate(zip(loops, shown, strict=True), start=1):
        if by_display[display] > 1:
            lp.ambiguous = True
        elif by_signature[lp.signature] > 1:
            lp.ref = f"L{number}"
    return loops


def _digest_entry(lp: LoopPattern) -> str:
    ref = f"loop_ref {lp.ref}, " if lp.ref else ""
    return (
        f'- [{ref}{lp.kind}] {lp.tool}: "{lp.sample_input[:_SAMPLE_INPUT_CHARS]}" '
        f"repeated {lp.count}x, ~{lp.wasted_tokens:,} tokens wasted "
        f"(messages {lp.msg_indices[:_DIGEST_MAX_INDICES]})"
    )


def creditable_loops(loops: list[LoopPattern], digest: str) -> list[LoopPattern]:
    """Leave out loops whose reference the digest had no room to show.

    The model cannot have meant one of those, so their reference is not valid.
    """
    return [lp for lp in loops if not lp.ref or _digest_entry(lp) in digest]


def format_loops_for_digest(loops: list[LoopPattern], max_chars: int | None = None) -> str:
    """Render detected loops as a high-priority digest section for the LLM.

    Loops are rendered in the given order (detect_loops sorts them costliest
    first). With *max_chars*, rendering stops at the first loop that would
    take the section past that many chars, so the costliest ones are kept.

    Returns "" when there are no loops, or none fits, so the digest is
    unchanged in the common case.
    """
    if not loops:
        return ""
    header = [
        "=== Detected Loops (HIGHEST PRIORITY) ===",
        (
            "These tool-call patterns REPEATED within a session — the most "
            "expensive kind of waste, since cost scales with repetition. A rule "
            "that prevents a loop is worth far more than one that prevents a "
            "one-off error. Emit a guardrail for EACH loop below and set its "
            "estimated_tokens_saved to at least the measured wasted tokens shown. "
            "Exception: loops that show the same kind, tool and input share one "
            "guardrail, and the rules say which of their figures it may claim."
        ),
        "",
    ]
    used = sum(len(ln) + 1 for ln in header)  # each line plus its newline
    entries: list[str] = []
    for lp in loops:
        entry = _digest_entry(lp)
        used += len(entry) + 1
        if max_chars is not None and used > max_chars:
            break
        entries.append(entry)
    if not entries:
        return ""
    return "\n".join([*header, *entries, ""])


def _signature_tokens(signature: str) -> set[str]:
    """Word tokens from a canonical signature, for fuzzy rule matching."""
    body = signature.split("::", 1)[-1]
    return {t for t in re.split(r"[^a-z0-9]+", body) if len(t) > 2}


def _overlaps(haystack: str, lp: LoopPattern) -> bool:
    """Whether a majority of the signature's salient tokens appear in *haystack*.

    Anything less would over-credit a generic rule.
    """
    tokens = _signature_tokens(lp.signature)
    found = sum(1 for t in tokens if t in haystack)
    return bool(tokens) and found >= max(1, (len(tokens) + 1) // 2)


def _is_about_a_file(lp: LoopPattern) -> bool:
    return _IDENTITY_FIELDS.get(lp.tool.lower()) == ("file_path",)


_LINK = re.compile(
    r"\[[^\[\]\n]*\]\(\s*(<[^<>\n]*>|(?:[^()\s]|\([^()\s]*\))*)"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)))?"
)
_OPEN_QUOTE = re.compile(r"(?:^|[\s(\[{=:,*_|>~])(?:`([^`\n]*)|\"([^\"\n]*)|'([^'\n]*))\Z")
# What ends a path. In quotes, punctuation and words like "and" can be part of it.
_PATH_END_IN_QUOTES = re.compile(r"&&|[|;]|\.\w+\s")
_PATH_END = re.compile(
    r"[`\"\n,;()&|]|[.:!?]\s|\.\w+\s"
    r"|\s(?:and|or|then|not|to|for|from|with|use|run|read|open|view|edit|check|cat|grep|head|tail|sed)\b"
)


def _in_another_path(before: str, path: str) -> bool:
    """Whether the name after *before* ends a path with spaces that is not *path*.

    In ``/other/my old app.py`` the name is not ``app.py``. In ``In /repo read
    app.py`` it is, as ``/repo`` is a folder of *path*.
    """
    if not before.endswith(" "):
        return False
    quote = _OPEN_QUOTE.search(before)
    if quote:
        before = quote[quote.lastindex or 0]
    ends = (_PATH_END_IN_QUOTES if quote else _PATH_END).finditer(before)
    start = max((m.end() for m in ends), default=0)
    folder = next((word.rstrip("/") + "/" for word in before[start:].split() if "/" in word), "")
    if re.match(r"(?:[~.]*|[A-Za-z]:|file:/*)/", folder):
        return not path.startswith(folder)
    return f"/{folder}" not in f"/{path}"


def _mention(text: str, end: int, path: str) -> tuple[int, bool]:
    """How much of *path* the mention ending at *end* gives, and if that is all.

    A file name or a longer end of the path counts, but not as part of another
    path: ``/other/app.py`` does not mention ``/repo/app.py``.
    """
    parts = path.split("/")
    for first in range(len(parts)):
        tail = "/".join(parts[first:])
        before = text[: end - len(tail)]
        if not text.endswith(tail, 0, end) or re.search(r"(?:[\w.~-]|\b[A-Za-z]:)\Z", before):
            continue
        if first == 0 and re.search(r"\bfile://?/?\Z", before):
            return len(tail), True
        here = re.search(r"(?<!\b[A-Za-z]:)(?:^|(?<=[^\w./~-]))(?:\.|\.\.\.|…)/\Z", before)
        if before.endswith("/") and not here:
            return 0, False
        if first and _in_another_path(before, path):
            return 0, False
        return len(tail), first == 0
    return 0, False


def _names_file(text: str, lp: LoopPattern, others: list[LoopPattern]) -> bool:
    """Whether *text* mentions the file of *lp* and gives more of it than of any other."""
    # A Markdown link names its destination, not what its label or title says.
    text = _LINK.sub(lambda link: f"(`{unquote(link[1].strip('<>'))}`", text.replace("\\", "/"))
    path, *theirs = (one.target.replace("\\", "/") for one in (lp, *others))
    name = path.rsplit("/", 1)[-1]
    return any(
        _mention(text, found.end(), path)
        > max((_mention(text, found.end(), other) for other in theirs), default=(0, False))
        for found in re.finditer(re.escape(name) + r"(?![\w/-]|\.\w)", text)
    )


def _names_target(text: str, lp: LoopPattern, loops: list[LoopPattern]) -> bool:
    """Whether *text* tells *lp*'s target from that of a loop sharing its signature.

    Case counts, so ``config.py`` does not name ``Config.py``. A file needs its
    name in one piece; other inputs, such as commands, a word only they have.
    """
    others = [o for o in loops if o.signature == lp.signature and o.target != lp.target]
    if _is_about_a_file(lp):
        return _names_file(text, lp, others)

    def words(value: str) -> set[str]:
        return {w.strip(".,;!?()[]*") for w in re.split(r"[\s/\\\"'`:#]+", value)} - {""}

    named, own = words(text), words(lp.target)
    for other in others:
        theirs = words(other.target)
        only_own, only_theirs = own - theirs, theirs - own
        told_apart = named & only_own if only_own else not named & only_theirs
        if not told_apart:
            return False
    return True


def apply_loop_weighting(recommendations: list[Recommendation], loops: list[LoopPattern]) -> None:
    """Boost recommendations that address a detected loop, in place.

    The analyzer ranks recommendations by ``estimated_tokens_saved`` (an LLM
    guess). For a recommendation whose text overlaps a detected loop's
    signature, we raise that figure to at least the loop's *measured* wasted
    tokens and tag it as loop-derived. Because measured loop waste aggregates
    many repetitions, this reliably lifts loop guardrails above one-off rules
    without trusting the LLM to have weighted them correctly.

    Loops that share a signature need more than wording. One the digest shows
    differently carries a ``ref`` and counts only for a recommendation that gave
    it back and names its target, with the same case. Those that look alike
    there are ``ambiguous``, so a rule about them keeps the model's own estimate.
    """
    if not loops:
        return
    for rec in recommendations:
        # On its own line, so a heading like "Read/Write Rules" is not read as a path.
        text = f"{rec.section}\n{rec.content}"
        haystack = text.lower()
        best: LoopPattern | None = None
        for lp in loops:
            if lp.ambiguous or (lp.ref and lp.ref not in rec.loop_refs):
                continue
            # A long folder path can fill the signature, so a file loop with a
            # reference is matched by its path alone.
            if not (lp.ref and _is_about_a_file(lp)) and not _overlaps(haystack, lp):
                continue
            if lp.ref and not _names_target(text, lp, loops):
                continue
            if best is None or lp.wasted_tokens > best.wasted_tokens:
                best = lp
        if best is not None:
            rec.estimated_tokens_saved = max(rec.estimated_tokens_saved, best.wasted_tokens)
            rec.is_loop_guardrail = True
            rec.loop_occurrences = best.count
