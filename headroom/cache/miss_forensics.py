"""Whole-cache-key forensics for a prompt-cache miss.

The provider keys its prompt cache per model on the entire request prefix,
in order: ``tools``, then ``system``, then the messages. The ``speed`` setting
invalidates the system and message parts; ``tool_choice``, the thinking
configuration and ``output_config`` (effort) invalidate the message part
(https://platform.claude.com/docs/en/build-with-claude/prompt-caching,
"What invalidates the cache"). ``PrefixCacheTracker`` compares only the
forwarded messages, so a miss caused by a rewritten system prompt, a tool list
that grew or re-ordered, a model switch or a thinking change was reported as
``unknown``, or, where the change started a new lineage, not at all (#1309;
the hand-diagnosed causes behind #2375, #2767, #4203, #4548, #3933, #4156,
#4213 and #4284).

:class:`RequestKeyFingerprint` keeps a compact, content-free summary of every
cache-key segment of one forwarded request: per-segment hashes plus the small
structural facts needed to say *what* changed (tool names in order, their
``defer_loading`` flags, the ``cache_control`` TTL per breakpoint, block
counts). :func:`diagnose` compares two fingerprints in cache-key order and
names the first changed segment and a cause from :data:`MISS_CAUSES`.

Nothing here is on the wire: it is observability for the attribution log line,
the Prometheus cause counter and the ``/stats`` ``miss_attribution`` block.
"""

from __future__ import annotations

import hashlib
import re
import uuid as _uuid
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from headroom.cache.prefix_tracker import _canonicalize_for_prefix_compare, segment_fingerprint

#: Every value ``MissCause.cause`` can take; metric labels outside it are
#: clamped to ``unknown`` (see :func:`metric_cause`).
MISS_CAUSES: frozenset[str] = frozenset(
    {
        "model_changed",
        "tools_added",
        "tools_removed",
        "tools_reordered",
        "tool_defer_toggled",
        "tool_schema_changed",
        "speed_changed",
        "system_volatile",
        "system_changed",
        "tool_choice_changed",
        "thinking_changed",
        "output_config_changed",
        "ttl_downgraded",
        "history_shortened",
        "message_rewritten",
        "unknown",
    }
)

#: Segments whose change means the provider hashed different prefix bytes. A
#: TTL downgrade leaves the bytes alone, so it is reported but is not a prefix
#: change.
PREFIX_SEGMENTS: frozenset[str] = frozenset(
    {
        "model",
        "tools",
        "speed",
        "system",
        "tool_choice",
        "thinking",
        "output_config",
        "messages",
    }
)

_DEFAULT_TTL = "5m"
_TTL_RANK = {"5m": 1, "1h": 2}
_HASH_LEN = 12
_HEX_HASH_LENGTHS = frozenset({32, 40, 64})
# Pure digit runs this long are epoch seconds/milliseconds or counters, not a
# number a prompt author changes by hand.
_VOLATILE_DIGIT_RUN = 9
# Tool names and model ids are client-supplied: cap them and drop control
# characters before they reach a log line or /stats.
_LABEL_LIMIT = 128
# Models whose effort defaults to ``medium``; every other model that takes
# effort defaults to ``high`` (https://platform.claude.com/docs/en/build-with-claude/effort,
# "Default effort level"). Matches first-party and Bedrock/Vertex ids.
_MEDIUM_EFFORT_DEFAULT = re.compile(r"claude-(?:opus|haiku)-5-5(?![0-9])")
_STANDARD_SPEED = "standard"


def safe_label(value: Any, limit: int = _LABEL_LIMIT) -> str:
    """``value`` as a short printable string for logs and ``/stats``."""
    text = "".join(ch if ch.isprintable() else "?" for ch in str(value)[: limit + 1])
    return text if len(text) <= limit else text[: limit - 3] + "..."


def metric_cause(cause: Any) -> str:
    """``cause`` if it is one of :data:`MISS_CAUSES`, else ``unknown``."""
    return cause if isinstance(cause, str) and cause in MISS_CAUSES else "unknown"


def _short_hash(value: Any) -> str:
    return segment_fingerprint(value)[:_HASH_LEN]


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:_HASH_LEN]


# --- volatile-token detection (system prompts) --------------------------------


def _is_uuid(token: str) -> bool:
    if len(token) != 36 or token.count("-") != 4:
        return False
    try:
        _uuid.UUID(token)
    except (ValueError, AttributeError):
        return False
    return True


def _is_iso8601(token: str) -> bool:
    if len(token) < 8 or ("T" not in token and "-" not in token):
        return False
    candidate = token[:-1] + "+00:00" if token.endswith("Z") else token
    try:
        datetime.fromisoformat(candidate)
    except (ValueError, TypeError):
        return False
    return True


def _is_hex_hash(token: str) -> bool:
    if len(token) not in _HEX_HASH_LENGTHS:
        return False
    try:
        int(token, 16)
    except ValueError:
        return False
    return True


def _is_volatile_token(token: str) -> bool:
    if token.isdigit() and len(token) >= _VOLATILE_DIGIT_RUN:
        return True
    return _is_uuid(token) or _is_iso8601(token) or _is_hex_hash(token)


def stabilize_volatile_text(text: str) -> str:
    """``text`` with timestamp/uuid/hash/epoch tokens replaced by a placeholder.

    Two system prompts that differ only in such tokens stabilize to the same
    string, which is how ``system_volatile`` is told apart from a real edit.
    Whitespace runs collapse, so the result is a comparison key, never content.
    """
    out: list[str] = []
    for raw in text.split():
        core = raw.strip(".,;:!?\"'()[]{}<>")
        if core and _is_volatile_token(core):
            out.append("\x00")
            continue
        # ``session=<uuid>`` / ``rev:<sha>``: the value after the last separator.
        head, sep, tail = core.rpartition("=") if "=" in core else core.rpartition(":")
        if sep and tail and _is_volatile_token(tail):
            out.append(f"{head}{sep}\x00")
            continue
        out.append(raw)
    return " ".join(out)


# --- per-segment digests -------------------------------------------------------


@dataclass(frozen=True)
class SystemBlockDigest:
    """One system block: its hash and the hash of its stabilized text."""

    digest: str
    stable_digest: str
    ttl: str | None = None


@dataclass(frozen=True)
class ToolDigest:
    """One tool definition: name, deferred flag and a hash of the rest."""

    name: str
    deferred: bool
    digest: str
    ttl: str | None = None


@dataclass(frozen=True)
class MessageDigest:
    """One message: role and ``(block type, hash)`` per canonical block."""

    role: str
    blocks: tuple[tuple[str, str], ...]
    ttl: str | None = None


@dataclass(frozen=True)
class ThinkingDigest:
    kind: str | None
    budget: int | None
    digest: str


@dataclass(frozen=True)
class ChoiceDigest:
    """``tool_choice`` or ``output_config``: a short label and a hash."""

    label: str | None
    digest: str


def digest_tool_choice(tool_choice: Any) -> ChoiceDigest:
    if tool_choice is None:
        return ChoiceDigest(None, "")
    if not isinstance(tool_choice, dict):
        return ChoiceDigest(None, _short_hash(tool_choice))
    kind = tool_choice.get("type")
    label = kind if isinstance(kind, str) else None
    if label == "tool" and isinstance(tool_choice.get("name"), str):
        label = f"tool/{tool_choice['name']}"
    return ChoiceDigest(label, _short_hash(tool_choice))


def default_effort(model: str | None) -> str | None:
    """The effort ``model`` runs at when the request omits it (None: unknown)."""
    if not isinstance(model, str) or not model:
        return None
    return "medium" if _MEDIUM_EFFORT_DEFAULT.search(model.lower()) else "high"


def digest_output_config(output_config: Any, model: str | None = None) -> ChoiceDigest:
    """Digest ``output_config``; an explicit default effort equals omitting it.

    The docs say setting effort to the model's default "is equivalent to
    omitting it and does not invalidate" the cache, so with a known model
    that ``effort`` is dropped before hashing.
    """
    if output_config is None:
        return ChoiceDigest(None, "")
    if not isinstance(output_config, dict):
        return ChoiceDigest(None, _short_hash(output_config))
    effort = output_config.get("effort")
    if isinstance(effort, str) and effort == default_effort(model):
        output_config = {k: v for k, v in output_config.items() if k != "effort"}
        effort = None
        if not output_config:
            return ChoiceDigest(None, "")
    return ChoiceDigest(effort if isinstance(effort, str) else None, _short_hash(output_config))


def normalize_speed(speed: Any) -> str:
    """``speed`` as the provider bills it: omitted is ``standard``."""
    if speed is None:
        return _STANDARD_SPEED
    return speed if isinstance(speed, str) and speed else _short_hash(speed)


def _cache_control_ttl(holder: Any) -> str | None:
    """The TTL a ``cache_control`` marker on ``holder`` asks for, or None."""
    if not isinstance(holder, dict):
        return None
    cc = holder.get("cache_control")
    if not isinstance(cc, dict):
        return None
    ttl = cc.get("ttl")
    return ttl if isinstance(ttl, str) and ttl else _DEFAULT_TTL


def digest_system(system: Any) -> tuple[SystemBlockDigest, ...]:
    """Digest an Anthropic ``system`` field (string or list of blocks)."""
    if system is None:
        return ()
    if isinstance(system, str):
        return (SystemBlockDigest(_text_hash(system), _text_hash(stabilize_volatile_text(system))),)
    if not isinstance(system, list):
        digest = _short_hash(system)
        return (SystemBlockDigest(digest, digest),)
    out: list[SystemBlockDigest] = []
    for block in system:
        text = block.get("text") if isinstance(block, dict) else None
        if isinstance(text, str):
            stable = _text_hash(stabilize_volatile_text(text))
            out.append(SystemBlockDigest(_text_hash(text), stable, _cache_control_ttl(block)))
        else:
            digest = _short_hash(block)
            out.append(SystemBlockDigest(digest, digest, _cache_control_ttl(block)))
    return tuple(out)


def digest_tools(tools: Any) -> tuple[ToolDigest, ...]:
    """Digest an Anthropic ``tools`` list, keeping names and deferred flags."""
    if not isinstance(tools, list):
        return ()
    out: list[ToolDigest] = []
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            out.append(ToolDigest(f"#{index}", False, _short_hash(tool)))
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            name = str(tool.get("type") or f"#{index}")
        rest = {k: v for k, v in tool.items() if k not in ("defer_loading", "cache_control")}
        deferred = bool(tool.get("defer_loading"))
        out.append(ToolDigest(name, deferred, _short_hash(rest), _cache_control_ttl(tool)))
    return tuple(out)


def digest_thinking(thinking: Any) -> ThinkingDigest:
    if thinking is None:
        return ThinkingDigest(None, None, "")
    if not isinstance(thinking, dict):
        return ThinkingDigest(None, None, _short_hash(thinking))
    kind = thinking.get("type")
    budget = thinking.get("budget_tokens")
    return ThinkingDigest(
        kind if isinstance(kind, str) else None,
        budget if isinstance(budget, int) else None,
        _short_hash(thinking),
    )


def digest_messages(messages: Any) -> tuple[MessageDigest, ...]:
    """Digest a message list on its canonical form (annotations ignored)."""
    if not isinstance(messages, list):
        return ()
    out: list[MessageDigest] = []
    for raw in messages:
        if not isinstance(raw, dict):
            out.append(MessageDigest("?", (("?", _short_hash(raw)),)))
            continue
        ttl = _cache_control_ttl(raw)
        if isinstance(raw.get("content"), list):
            for block in raw["content"]:
                ttl = ttl or _cache_control_ttl(block)
        canonical = _canonicalize_for_prefix_compare(raw)
        role = str(canonical.get("role", "?"))
        content = canonical.get("content")
        blocks: list[tuple[str, str]] = []
        if isinstance(content, list):
            for block in content:
                kind = str(block.get("type", "?")) if isinstance(block, dict) else "?"
                blocks.append((kind, _short_hash(block)))
        elif content is not None:
            blocks.append(("?", _short_hash(content)))
        extra = {k: v for k, v in canonical.items() if k not in ("role", "content")}
        if extra:
            blocks.append(("fields", _short_hash(extra)))
        out.append(MessageDigest(role, tuple(blocks), ttl))
    return tuple(out)


@dataclass(frozen=True)
class RequestKeyFingerprint:
    """Content-free summary of every prompt-cache-key segment of one request.

    ``messages`` is optional: handlers build the fingerprint on every turn and
    the per-message digests are only needed on a miss, so the tracker computes
    them then from the forwarded lists it already keeps.

    ``deferred_tools_keyed`` records whether ``defer_loading`` tools reach the
    provider's cache key on this request's route. On a first-party Anthropic
    upstream they stay out of the prompt until loaded, so a ToolSearch load is
    not a key change; a third-party upstream or a translating backend (Bedrock)
    gets them eagerly, and there they count (the handler's ``cache_affinity``
    uses the same predicate).
    """

    model: str | None = None
    system: tuple[SystemBlockDigest, ...] = ()
    tools: tuple[ToolDigest, ...] = ()
    thinking: ThinkingDigest = field(default_factory=lambda: ThinkingDigest(None, None, ""))
    messages: tuple[MessageDigest, ...] | None = None
    tool_choice: ChoiceDigest = field(default_factory=lambda: ChoiceDigest(None, ""))
    output_config: ChoiceDigest = field(default_factory=lambda: ChoiceDigest(None, ""))
    deferred_tools_keyed: bool = False
    speed: str = _STANDARD_SPEED

    @classmethod
    def from_request(
        cls,
        body: Any,
        *,
        include_messages: bool = False,
        deferred_tools_keyed: bool = False,
    ) -> RequestKeyFingerprint:
        """Fingerprint a forwarded Anthropic request body.

        The message segment is left out unless ``include_messages`` is set:
        handlers call this on every turn, and the tracker digests the message
        lists it already holds only when a miss needs explaining.
        """
        if not isinstance(body, dict):
            body = {}
        model = body.get("model")
        messages = body.get("messages") if include_messages else None
        return cls(
            model=model if isinstance(model, str) else None,
            system=digest_system(body.get("system")),
            tools=digest_tools(body.get("tools")),
            thinking=digest_thinking(body.get("thinking")),
            messages=digest_messages(messages) if isinstance(messages, list) else None,
            tool_choice=digest_tool_choice(body.get("tool_choice")),
            output_config=digest_output_config(
                body.get("output_config"), model if isinstance(model, str) else None
            ),
            deferred_tools_keyed=deferred_tools_keyed,
            speed=normalize_speed(body.get("speed")),
        )

    @property
    def keyed(self) -> bool:
        """True when the non-message segments were captured."""
        return self.model is not None or bool(
            self.system
            or self.tools
            or self.thinking.digest
            or self.tool_choice.digest
            or self.output_config.digest
            or self.speed != _STANDARD_SPEED
        )

    def with_messages(self, messages: list[dict[str, Any]] | None) -> RequestKeyFingerprint:
        return replace(self, messages=digest_messages(messages or []))

    def max_ttl(self) -> str | None:
        """The longest ``cache_control`` TTL any breakpoint asks for."""
        ttls = [d.ttl for d in self.system if d.ttl] + [d.ttl for d in self.tools if d.ttl]
        if self.messages:
            ttls.extend(d.ttl for d in self.messages if d.ttl)
        if not ttls:
            return None
        return max(ttls, key=lambda t: _TTL_RANK.get(t, 0))


@dataclass
class MissCause:
    """Where in the cache key a miss came from, and what it cost to rewrite.

    ``segment`` is the first changed segment in cache-key order (``model``,
    ``tools``, ``speed``, ``system``, ``tool_choice``, ``thinking``,
    ``output_config``, ``messages``, ``ttl``) or None when
    nothing the proxy can see changed. ``detail`` names the element without
    quoting content: ``tool:WebSearch``, ``system[1]``,
    ``msg[216]/user:block[0].tool_result``.
    """

    cause: str = "unknown"
    segment: str | None = None
    detail: str = ""
    rewrite_tokens: int = 0
    rewrite_usd: float = 0.0

    @property
    def prefix_changed(self) -> bool:
        return self.segment in PREFIX_SEGMENTS


def _name_list(prefix: str, names: list[str]) -> str:
    first = f"{prefix}:{names[0]}"
    return first if len(names) == 1 else f"{first}(+{len(names) - 1})"


def _diff_system(
    prev: tuple[SystemBlockDigest, ...], cur: tuple[SystemBlockDigest, ...]
) -> tuple[str, str] | None:
    if [(d.digest, d.stable_digest) for d in prev] == [(d.digest, d.stable_digest) for d in cur]:
        return None
    if len(prev) != len(cur):
        return "system_changed", f"system:blocks:{len(prev)}->{len(cur)}"
    first = -1
    volatile_only = True
    for index, (p, c) in enumerate(zip(prev, cur, strict=True)):
        if p.digest == c.digest:
            continue
        if first < 0:
            first = index
        if p.stable_digest != c.stable_digest:
            volatile_only = False
    return ("system_volatile" if volatile_only else "system_changed"), f"system[{first}]"


def _multiset_minus(left: list[str], right: list[str]) -> list[str]:
    """``left``'s names not matched by one in ``right``, in ``left``'s order."""
    spare = Counter(right)
    out: list[str] = []
    for name in left:
        if spare[name] > 0:
            spare[name] -= 1
        else:
            out.append(name)
    return out


def _diff_tools(
    prev: tuple[ToolDigest, ...],
    cur: tuple[ToolDigest, ...],
    *,
    deferred_keyed: bool = False,
) -> tuple[str, str] | None:
    # On a first-party upstream a deferred tool stays out of the prompt until
    # the model loads it (see prefix_tracker.cache_key_tools), so only the
    # loaded view keys the cache. Where deferred tools are sent eagerly, every
    # tool keys it.
    prev_key = [t for t in prev if deferred_keyed or not t.deferred]
    cur_key = [t for t in cur if deferred_keyed or not t.deferred]
    if [(t.name, t.digest) for t in prev_key] == [(t.name, t.digest) for t in cur_key]:
        return None
    prev_names = [t.name for t in prev_key]
    cur_names = [t.name for t in cur_key]
    # Names compare as multisets: a client (or a non-first-party upstream that
    # does not reject them) may repeat a tool name.
    added = _multiset_minus(cur_names, prev_names)
    removed = _multiset_minus(prev_names, cur_names)
    prev_deferred = {t.name for t in prev if t.deferred}
    cur_deferred = {t.name for t in cur if t.deferred}
    toggled = [n for n in added if n in prev_deferred] + [n for n in removed if n in cur_deferred]
    if toggled:
        return "tool_defer_toggled", _name_list("tool", toggled)
    if added:
        return "tools_added", _name_list("tool", added)
    if removed:
        return "tools_removed", _name_list("tool", removed)
    if prev_names != cur_names:
        moved = next(
            (i for i, (p, c) in enumerate(zip(prev_names, cur_names, strict=False)) if p != c),
            0,
        )
        name = cur_names[moved]
        return "tools_reordered", f"tool:{name}@{prev_names.index(name)}->{moved}"
    changed = [p.name for p, c in zip(prev_key, cur_key, strict=False) if p.digest != c.digest]
    return "tool_schema_changed", _name_list("tool", changed or [cur_names[0]])


def _thinking_label(d: ThinkingDigest) -> str:
    if not d.digest:
        return "off"
    kind = d.kind or "?"
    return f"{kind}/{d.budget}" if d.budget is not None else kind


def _diff_thinking(prev: ThinkingDigest, cur: ThinkingDigest) -> tuple[str, str] | None:
    if prev.digest == cur.digest:
        return None
    return "thinking_changed", f"thinking:{_thinking_label(prev)}->{_thinking_label(cur)}"


def _choice_label(d: ChoiceDigest) -> str:
    if not d.digest:
        return "unset"
    return d.label or "?"


def _diff_tool_choice(prev: ChoiceDigest, cur: ChoiceDigest) -> tuple[str, str] | None:
    if prev.digest == cur.digest:
        return None
    return "tool_choice_changed", f"tool_choice:{_choice_label(prev)}->{_choice_label(cur)}"


def _diff_output_config(prev: ChoiceDigest, cur: ChoiceDigest) -> tuple[str, str] | None:
    if prev.digest == cur.digest:
        return None
    if prev.label != cur.label:
        return "output_config_changed", (
            f"output_config:effort:{_choice_label(prev)}->{_choice_label(cur)}"
        )
    return "output_config_changed", "output_config"


def _diff_speed(prev: str, cur: str) -> tuple[str, str] | None:
    if prev == cur:
        return None
    return "speed_changed", f"speed:{prev}->{cur}"


def _diff_messages(
    prev: tuple[MessageDigest, ...], cur: tuple[MessageDigest, ...]
) -> tuple[str, str] | None:
    if len(cur) < len(prev):
        return "history_shortened", f"msgs:{len(prev)}->{len(cur)}"
    for index, (p, c) in enumerate(zip(prev, cur, strict=False)):
        if p.role == c.role and p.blocks == c.blocks:
            continue
        if p.role != c.role:
            return "message_rewritten", f"msg[{index}]:role:{p.role}->{c.role}"
        where = f"msg[{index}]/{c.role}"
        if len(p.blocks) != len(c.blocks):
            return "message_rewritten", f"{where}:blocks:{len(p.blocks)}->{len(c.blocks)}"
        for b, (pb, cb) in enumerate(zip(p.blocks, c.blocks, strict=True)):
            if pb != cb:
                return "message_rewritten", f"{where}:block[{b}].{cb[0]}"
    return None


def _diff_ttl(prev: RequestKeyFingerprint, cur: RequestKeyFingerprint) -> tuple[str, str] | None:
    before, after = prev.max_ttl(), cur.max_ttl()
    if before is None or after is None:
        return None
    if _TTL_RANK.get(after, 0) < _TTL_RANK.get(before, 0):
        return "ttl_downgraded", f"ttl:{before}->{after}"
    return None


def diagnose(
    prev: RequestKeyFingerprint | None,
    cur: RequestKeyFingerprint | None,
    *,
    previous_messages: list[dict[str, Any]] | None = None,
    current_messages: list[dict[str, Any]] | None = None,
    rewrite_tokens: int = 0,
    model: str | None = None,
    rewrite_5m_tokens: int = 0,
    rewrite_1h_tokens: int = 0,
) -> MissCause:
    """Name the first cache-key segment that changed between two requests.

    Segments are compared in the order the provider hashes them (the cache
    is per model; then tools, speed, system, and the message-level settings
    and messages), so the cause is the earliest point from which the cached
    prefix could no longer match. ``previous_messages`` / ``current_messages``
    supply the message digests when the fingerprints were built without
    them. The non-message segments are compared only when both fingerprints
    captured them.

    ``rewrite_tokens`` (this turn's ``cache_creation_input_tokens``) is priced
    at ``model``'s cache-write rates. When the response split it by TTL
    (``usage.cache_creation.ephemeral_5m/1h_input_tokens``, passed as
    ``rewrite_5m_tokens`` / ``rewrite_1h_tokens``) each part is priced at its
    own rate; otherwise all of it is priced at the longest TTL the request
    asked for.
    """
    if previous_messages is not None:
        prev = (prev or RequestKeyFingerprint()).with_messages(previous_messages)
    if current_messages is not None:
        cur = (cur or RequestKeyFingerprint()).with_messages(current_messages)

    found: tuple[str, str] | None = None
    segment: str | None = None
    if prev is not None and cur is not None:
        keyed = prev.keyed and cur.keyed
        checks: list[tuple[str, tuple[str, str] | None]] = []
        if keyed:
            if prev.model != cur.model and prev.model is not None and cur.model is not None:
                checks.append(("model", ("model_changed", f"model:{prev.model}->{cur.model}")))
            deferred_keyed = cur.deferred_tools_keyed
            checks.append(
                ("tools", _diff_tools(prev.tools, cur.tools, deferred_keyed=deferred_keyed))
            )
            # Speed keeps the tools cache but invalidates system and messages,
            # so it sits between the two.
            checks.append(("speed", _diff_speed(prev.speed, cur.speed)))
            checks.append(("system", _diff_system(prev.system, cur.system)))
            checks.append(("tool_choice", _diff_tool_choice(prev.tool_choice, cur.tool_choice)))
            checks.append(("thinking", _diff_thinking(prev.thinking, cur.thinking)))
            checks.append(
                ("output_config", _diff_output_config(prev.output_config, cur.output_config))
            )
        if prev.messages is not None and cur.messages is not None:
            checks.append(("messages", _diff_messages(prev.messages, cur.messages)))
        if keyed:
            checks.append(("ttl", _diff_ttl(prev, cur)))
        for name, diff in checks:
            if diff is not None:
                found, segment = diff, name
                break

    ttl = (cur.max_ttl() if cur is not None else None) or _DEFAULT_TTL
    cause = MissCause(
        cause=found[0] if found else "unknown",
        segment=segment,
        detail=safe_label(found[1]) if found else "",
        rewrite_tokens=max(0, int(rewrite_tokens or 0)),
    )
    if model and cause.rewrite_tokens:
        tokens_1h = max(0, int(rewrite_1h_tokens or 0))
        tokens_5m = max(0, int(rewrite_5m_tokens or 0))
        if tokens_1h + tokens_5m > 0:
            cause.rewrite_usd = round(
                price_cache_write(model, tokens_5m, "5m")
                + price_cache_write(model, tokens_1h, "1h"),
                6,
            )
        else:
            cause.rewrite_usd = price_cache_write(model, cause.rewrite_tokens, ttl)
    return cause


def price_cache_write(model: str, tokens: int, ttl: str = _DEFAULT_TTL) -> float:
    """USD to write ``tokens`` into the prompt cache at ``ttl`` for ``model``.

    Prefers the catalog's published cache-write rate, then derives one from the
    model's base input rate with Anthropic's structural multipliers. ``0.0``
    when the model is unpriced; callers show the token count alongside so an
    unpriced miss never reads as free.
    """
    if tokens <= 0 or not model:
        return 0.0
    try:
        from headroom.pricing.cache_ttl import cache_write_multiplier
        from headroom.pricing.litellm_pricing import get_model_pricing

        ttl = ttl if ttl in _TTL_RANK else _DEFAULT_TTL
        multiplier = cache_write_multiplier(ttl)
        rate: float | None = None
        pricing = get_model_pricing(model)
        if pricing is not None:
            rate = pricing.cache_write_1h_per_1m if ttl == "1h" else pricing.cache_write_5m_per_1m
            if rate is None and pricing.input_cost_per_1m:
                rate = pricing.input_cost_per_1m * multiplier
        if rate is None:
            from headroom.pricing.anthropic_prices import ANTHROPIC_PRICES

            row = ANTHROPIC_PRICES.get(model)
            if row is not None:
                rate = row.input_per_1m * multiplier
        if rate is None:
            return 0.0
        return round(tokens / 1_000_000 * rate, 6)
    except Exception:
        # Pricing is decoration on a diagnostic; it must never fail a request.
        return 0.0


__all__ = [
    "MISS_CAUSES",
    "PREFIX_SEGMENTS",
    "ChoiceDigest",
    "MessageDigest",
    "MissCause",
    "RequestKeyFingerprint",
    "SystemBlockDigest",
    "ThinkingDigest",
    "ToolDigest",
    "default_effort",
    "diagnose",
    "digest_messages",
    "digest_output_config",
    "digest_system",
    "digest_thinking",
    "digest_tool_choice",
    "digest_tools",
    "metric_cause",
    "normalize_speed",
    "price_cache_write",
    "safe_label",
    "stabilize_volatile_text",
]
