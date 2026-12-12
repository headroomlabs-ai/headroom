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
from dataclasses import dataclass, field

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
    cwd: str = ""  # Working directory of a shell loop, "" when it has none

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


def _shell_cwd(tc: ToolCall) -> str:
    """Working directory of a shell call without trailing separators, or "".

    Kept out of the signature (which feeds fuzzy rule matching and is shown
    nowhere) and out of its case/whitespace normalization: the same command in
    another directory is separate work, and directories can differ by case.
    """
    if tc.name.lower() not in ("bash", "shell") or not isinstance(tc.input_data, dict):
        return ""
    cwd = tc.input_data.get("cwd")
    if not isinstance(cwd, str):
        return ""
    cwd = cwd.strip()
    return cwd.rstrip("/\\") or cwd  # a bare root stays "/"


def _group_key(signature: str, cwd: str = "") -> str:
    """Fixed-size grouping key for a canonical signature and working directory.

    The signature is lossless, so it can be as large as the tool input itself.
    Hashing keeps the grouping tables bounded regardless of input size; the
    digest is never surfaced, only used to bucket identical signatures. The
    NUL separator keeps the two fields from running into each other.
    """
    material = f"{signature}\x00{cwd}" if cwd else signature
    return hashlib.blake2b(material.encode("utf-8", "replace"), digest_size=16).hexdigest()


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

    Calls are grouped by canonical signature *within each session* (a loop is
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
            key = _group_key(sig, _shell_cwd(tc))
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
                cwd=_shell_cwd(calls[0]),
            )
        )

    loops.sort(key=lambda lp: lp.wasted_tokens, reverse=True)
    return loops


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
            "estimated_tokens_saved to at least the measured wasted tokens shown."
        ),
        "",
    ]
    used = sum(len(ln) + 1 for ln in header)  # each line plus its newline
    entries: list[str] = []
    for lp in loops:
        where = f" (in {lp.cwd})" if lp.cwd else ""
        entry = (
            f'- [{lp.kind}] {lp.tool}: "{lp.sample_input[:_SAMPLE_INPUT_CHARS]}"{where} '
            f"repeated {lp.count}x, ~{lp.wasted_tokens:,} tokens wasted "
            f"(messages {lp.msg_indices[:_DIGEST_MAX_INDICES]})"
        )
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


# A directory name ends where no word character follows, nor a dot that starts
# an extension (``app.py`` is a file, ``app.`` ends a sentence).
_NAME_END = r"(?![\w-]|\.[\w-])"
# A quoted command ends where its last word does not run on into an extension,
# a child path or a script suffix (``app.py``, ``tests/unit``, ``test:watch``).
_COMMAND_END = r"(?![\w-]|[.:][\w-]|[/\\][\w.-])"


def _mentions(needle: str, text: str) -> bool:
    """Whether *needle* occurs in *text* as a whole word or path."""
    return re.search(rf"(?<![\w-]){re.escape(needle)}{_NAME_END}", text) is not None


def _names_path(path: str, text: str) -> bool:
    """Whether *text* names *path* completely: a terminal separator may follow,
    but not one that continues into a child component."""
    pattern = rf"(?<![\w-]){re.escape(path)}{_NAME_END}(?![/\\](?:[\w-]|\.[\w.-]))"
    return re.search(pattern, text) is not None


def _loop_commands(lp: LoopPattern) -> tuple[str, str]:
    """A loop's command as its signature normalized it and as the digest showed
    it, both lowercased and whitespace-collapsed, for masking in rule text."""
    sample = lp.sample_input.removesuffix("...")
    return lp.signature.partition("::")[2], " ".join(sample.split()).lower()


def _canonical_text(text: str) -> str:
    """*text* normalized the way :func:`_canonical_signature` normalizes a
    shell command, so a quoted ``head -n 50 logs`` reads ``head logs``."""
    return " ".join(_INT_RE.sub("N", _PAGINATION_RE.sub(" ", text)).split()).lower()


_CODE_SPAN_RE = re.compile(r"`([^`]+)`")


def _reorders(quoted: str, command: str) -> bool:
    """Whether *quoted* is *command* with its block of flags moved, as in
    ``pytest tests -q`` for ``pytest -q tests``. Flags and other words each
    keep their order, and the flags must be one contiguous run in both: a
    flag's value cannot be told from an operand, so ``grep -e foo -i file``
    is not ``grep -i foo -e file``, nor is ``cp a b`` the same as ``cp b a``.
    The run must also end one of the two, since a flag that ends a command
    takes no value: ``grep -e error logs`` is not ``grep error -e logs``.
    A ``--`` never moves, as it makes the words after it operands: in
    ``git diff -- main`` ``main`` is a path, in ``git diff main --`` a branch."""

    def parts(words: list[str]) -> tuple[list[str], list[str], bool] | None:
        at = [i for i, w in enumerate(words) if w.startswith("-")]
        if not at or at[-1] - at[0] + 1 != len(at) or "--" in words:
            return None
        flags = [words[i] for i in at]
        return [w for w in words if not w.startswith("-")], flags, at[-1] == len(words) - 1

    q, c = parts(quoted.split()), parts(command.split())
    return q is not None and c is not None and q[:2] == c[:2] and (q[2] or c[2])


def _complete_signatures(
    text: str, matches: list[LoopPattern], all_tokens: set[str]
) -> tuple[set[str], list[tuple[str, set[str]]]]:
    """Signatures among *matches* whose whole command rule *text* spells out,
    and per code span the shell signatures it spells out whole.

    A shell command is spelled out when it, or a variant sharing its
    signature, appears as one phrase, so prose words that merely cover its
    tokens ("run ... per build") do not spell out ``npm run build``. A
    command stored cut at the signature limit matches as a prefix; an uncut
    one also matches a code span that moves its flags (:func:`_reorders`).
    A command found only inside a longer spelled-out one (``npm test``
    within ``npm test --watch``) is not spelled out. Other tools' inputs have no word
    order, so all of their signature's tokens appearing (*all_tokens*) counts.

    Each code span comes back as written (lowercased, whitespace-collapsed,
    as :func:`_directory_match` reads text) with the signatures it equals or
    reorders, so loops one quote names can be ranked together and the quote
    masked from their directory lookup.
    """
    canonical = _canonical_text(text)
    # Normalization leaves backticks alone, so both texts hold the same spans.
    quotes = [
        (" ".join(raw.group(1).lower().split()), span.group(1), span.span(1))
        for raw, span in zip(
            _CODE_SPAN_RE.finditer(text), _CODE_SPAN_RE.finditer(canonical), strict=True
        )
    ]
    quoted: list[set[str]] = [set() for _ in quotes]
    spans: dict[str, list[tuple[int, int]]] = {}
    for lp in matches:
        if not lp.signature.startswith(("bash::", "shell::")):
            continue
        body, sample = _loop_commands(lp)
        for form, cut in (
            (body, len(body) >= _SIGNATURE_MATCH_LIMIT),
            (sample, lp.sample_input.endswith("...")),
        ):
            needle = _canonical_text(form)
            if needle:
                end = "" if cut else _COMMAND_END
                pattern = rf"(?<![\w-]){re.escape(needle)}{end}"
                found = [m.span() for m in re.finditer(pattern, canonical)]
                # A cut form is shared by commands that differ past the cut,
                # so only a whole command ties a quote to its loop.
                for members, (_, span_text, at) in zip(quoted, quotes, strict=True):
                    if cut:
                        continue
                    if span_text == needle:
                        members.add(lp.signature)
                    elif _reorders(span_text, needle):
                        members.add(lp.signature)
                        found.append(at)
                spans.setdefault(lp.signature, []).extend(found)

    def inside_longer(span: tuple[int, int], sig: str) -> bool:
        start, end = span
        return any(
            s <= start and end <= e and e - s > end - start
            for other, found in spans.items()
            if other != sig
            for s, e in found
        )

    shell = {
        sig for sig, found in spans.items() if any(not inside_longer(span, sig) for span in found)
    }
    named = [(raw, members) for (raw, _, _), members in zip(quotes, quoted, strict=True) if members]
    return shell | all_tokens, named


def _directory_match(text: str, cwd: str, commands: tuple[str, ...]) -> int:
    """How specifically rule *text* names *cwd*, most specific highest.

    3: the complete path as written; 2: the complete path ignoring case; 1:
    only its last component; 0: not at all. Before the last component is
    looked for, standalone mentions of the loop's own *commands* (its
    signature body and the sample the digest showed) are masked, so
    ``make test`` does not name a directory called ``test``. A multiword
    command is masked with an optional trailing separator on its last operand
    (``ls -l logs/``); a one-word command followed by a separator (``make/``)
    is a directory reference and stays, as does one inside a longer word
    (``makefile``).
    """
    path = cwd.rstrip("/\\")
    if not path:
        return 0
    haystack = " ".join(text.lower().split())  # commands are whitespace-collapsed too
    # A one-component path can equal a command operand, which only masking
    # below tells apart, so full-path ranks need a separator in the path.
    if re.search(r"[/\\]", path):
        if _names_path(path, text):
            return 3
        if _names_path(path.lower(), haystack):
            return 2
    path = path.lower()
    for command in commands:
        if command:
            tail = r"[/\\]?(?![\w/\\-])" if " " in command else r"(?![\w/\\-])"
            haystack = re.sub(rf"(?<![\w-]){re.escape(command)}{tail}", " ", haystack)
    base = re.split(r"[/\\]", path)[-1]
    return 1 if base and _mentions(base, haystack) else 0


def apply_loop_weighting(recommendations: list[Recommendation], loops: list[LoopPattern]) -> None:
    """Boost recommendations that address a detected loop, in place.

    The analyzer ranks recommendations by ``estimated_tokens_saved`` (an LLM
    guess). For a recommendation whose text overlaps a detected loop's
    signature, we raise that figure to at least the loop's *measured* wasted
    tokens and tag it as loop-derived. Because measured loop waste aggregates
    many repetitions, this reliably lifts loop guardrails above one-off rules
    without trusting the LLM to have weighted them correctly.

    When the same shell command loops in several directories, a rule that
    names one of them is credited with that directory's loop only; an exact
    full path outranks a case-folded one, which outranks a bare last component.
    """
    if not loops:
        return
    for rec in recommendations:
        text = f"{rec.section} {rec.content}"
        haystack = text.lower()
        matches: list[LoopPattern] = []
        all_tokens: set[str] = set()
        for lp in loops:
            sig_tokens = _signature_tokens(lp.signature)
            if not sig_tokens:
                continue
            overlap = sum(1 for t in sig_tokens if t in haystack)
            # Require a majority of the signature's salient tokens to appear so
            # we don't over-credit a generic rule.
            if overlap >= max(1, (len(sig_tokens) + 1) // 2):
                matches.append(lp)
                if overlap == len(sig_tokens) and not lp.signature.startswith(
                    ("bash::", "shell::")
                ):
                    all_tokens.add(lp.signature)
        # A rule that spells out a loop's whole command is about that command,
        # not about a sibling sharing one word (``npm test`` vs ``npm install``).
        complete, quotes = _complete_signatures(text, matches, all_tokens)
        matches = [lp for lp in matches if lp.signature in complete] or matches
        # Loops sharing a signature are variants of one command (pagination,
        # integers), so each is masked with every variant's rendering. A
        # quote that spells out several signatures (moved flags) makes them
        # variants of one command too, masked with that quote as written.
        group = {lp.signature: lp.signature for lp in matches}
        variants: dict[str, set[str]] = {}
        for lp in matches:
            variants.setdefault(lp.signature, set()).update(_loop_commands(lp))
        for raw, members in quotes:
            members &= group.keys()
            if not members:
                continue
            merged = {group[sig] for sig in members}
            for sig in group:
                if group[sig] in merged:
                    group[sig] = min(merged)
            for sig in members:
                variants[sig].add(raw)
        masks = {
            sig: tuple(sorted(forms, key=len, reverse=True)) for sig, forms in variants.items()
        }
        ranked = [(_directory_match(text, lp.cwd, masks[lp.signature]), lp) for lp in matches]
        # Directory rank narrows only among loops of the same command; loops of
        # different commands compete on measured waste alone.
        top: dict[str, int] = {}
        for rank, lp in ranked:
            key = group[lp.signature]
            top[key] = max(top.get(key, 0), rank)
        pool = [lp for rank, lp in ranked if rank == top[group[lp.signature]]]
        best = max(pool, key=lambda lp: lp.wasted_tokens, default=None)
        if best is not None:
            rec.estimated_tokens_saved = max(rec.estimated_tokens_saved, best.wasted_tokens)
            rec.is_loop_guardrail = True
            rec.loop_occurrences = best.count
