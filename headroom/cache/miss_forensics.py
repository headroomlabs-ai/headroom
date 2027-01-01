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

import copy
import hashlib
import logging
import math
import os
import re
import threading
import uuid as _uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from headroom.cache.prefix_tracker import _canonicalize_for_prefix_compare, segment_fingerprint
from headroom.paths import retains_content

logger = logging.getLogger(__name__)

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
        "images_added",
        "images_removed",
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
_MEDIUM_EFFORT_DEFAULT = re.compile(r"^claude-(?:opus|haiku)-5-5(?![0-9])")
# Gateway and catalog decorations around a Claude model id (see claude_model_key).
_DATE_SUFFIX = re.compile(r"-(?:20\d{6}|latest)$")
_BEDROCK_VERSION_SUFFIX = re.compile(r"-v\d+(?::\d+)?$")
# OpenRouter variant tags: ``:beta``, ``:thinking``, ``:extended``.
_ROUTE_TAG = re.compile(r":[a-z][a-z0-9_-]*$")
_VERSION_DOTS = re.compile(r"(?<=\d)\.(?=\d)")
# Digests of recently seen system blocks and tool lists. A Claude Code session
# resends the same tools and system prompt on every turn, so the fingerprint
# taken on each response reuses the last one's digests instead of re-hashing
# (and re-stabilising) a few hundred KB per turn.
_MEMO_LOCK = threading.Lock()
_SYSTEM_MEMO: OrderedDict[str, tuple[str, str]] = OrderedDict()
_SYSTEM_MEMO_SIZE = 64
# The memo keeps the block texts it is keyed on; cap what they add up to.
_SYSTEM_MEMO_CHARS = 4_000_000
_system_memo_chars = 0
# Keyed by the tool names; each entry keeps a few lists under the same names
# (Claude Code in two repos sends the same tools with different descriptions).
# An entry is (kept list, its digests, its size in characters).
_TOOLS_MEMO: OrderedDict[tuple[Any, ...], list[tuple[list[Any], tuple[Any, ...], int]]] = (
    OrderedDict()
)
_TOOLS_MEMO_SIZE = 8
_TOOLS_MEMO_VARIANTS = 4
# The memo keeps the lists themselves; cap what they add up to.
_TOOLS_MEMO_CHARS = 4_000_000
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


@dataclass(frozen=True, slots=True)
class SystemBlockDigest:
    """One system block: its hash and the hash of its stabilized text."""

    digest: str
    stable_digest: str
    ttl: str | None = None


@dataclass(frozen=True, slots=True)
class ToolDigest:
    """One tool definition: name, deferred flag and a hash of the rest."""

    name: str
    deferred: bool
    digest: str
    ttl: str | None = None


@dataclass(frozen=True, slots=True)
class MessageDigest:
    """One message: role and ``(block type, hash)`` per canonical block."""

    role: str
    blocks: tuple[tuple[str, str], ...]
    ttl: str | None = None
    #: ``(where, ttl)`` for each ``cache_control`` marker: ``""`` for the
    #: message's own, ``block[i]`` for one on its i-th content block.
    checkpoints: tuple[tuple[str, str], ...] = ()
    #: Index of the content block of each image, in order; a tool result
    #: holding two images is listed twice.
    image_blocks: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ThinkingDigest:
    kind: str | None
    budget: int | None
    digest: str


@dataclass(frozen=True, slots=True)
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


def claude_model_key(model: str) -> str:
    """``model`` reduced to the plain Claude id the price tables use.

    Resolves a ``HEADROOM_MODEL_ALIAS_MAP`` gateway alias, then drops a
    provider path (``anthropic/``, ``bedrock/``, ``openrouter/anthropic/``),
    a Bedrock region and ``anthropic.`` prefix, a Vertex ``@date``, a Bedrock
    ``-v1:0``, an OpenRouter ``:beta`` tag, a ``[1m]`` context tag and a
    release date, and spells dotted versions with hyphens:
    ``bedrock/us.anthropic.claude-opus-5-5-v1:0``, ``claude-opus-5.5`` and
    ``claude-opus-5-5-20261101`` all give ``claude-opus-5-5``. Ids that are
    not Claude come back lower-cased.
    """
    name = model.strip()
    if os.environ.get("HEADROOM_MODEL_ALIAS_MAP", "").strip():
        from headroom.pricing.litellm_pricing import alias_target

        name = alias_target(name)
    name = name.lower().rsplit("/", 1)[-1]
    start = name.find("claude-")
    if start < 0:
        return name
    name = _ROUTE_TAG.sub("", name[start:].split("@", 1)[0])
    if name.endswith("]") and "[" in name:
        name = name[: name.rindex("[")]
    name = _BEDROCK_VERSION_SUFFIX.sub("", name)
    name = _DATE_SUFFIX.sub("", name)
    return _VERSION_DOTS.sub("-", name)


def default_effort(model: str | None) -> str | None:
    """The effort ``model`` runs at when the request omits it (None: unknown)."""
    if not isinstance(model, str) or not model:
        return None
    return "medium" if _MEDIUM_EFFORT_DEFAULT.search(claude_model_key(model)) else "high"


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


def _system_text_digests(text: str) -> tuple[str, str]:
    """``(hash, hash of the stabilized text)`` of a system block, memoised."""
    if not retains_content():
        return _text_hash(text), _text_hash(stabilize_volatile_text(text))
    with _MEMO_LOCK:
        hit = _SYSTEM_MEMO.get(text)
        if hit is not None:
            _SYSTEM_MEMO.move_to_end(text)
            return hit
    digests = (_text_hash(text), _text_hash(stabilize_volatile_text(text)))
    if len(text) > _SYSTEM_MEMO_CHARS:
        return digests
    global _system_memo_chars
    with _MEMO_LOCK:
        if text not in _SYSTEM_MEMO:
            _system_memo_chars += len(text)
        _SYSTEM_MEMO[text] = digests
        while len(_SYSTEM_MEMO) > _SYSTEM_MEMO_SIZE or _system_memo_chars > _SYSTEM_MEMO_CHARS:
            evicted, _ = _SYSTEM_MEMO.popitem(last=False)
            _system_memo_chars -= len(evicted)
    return digests


def digest_system(system: Any) -> tuple[SystemBlockDigest, ...]:
    """Digest an Anthropic ``system`` field (string or list of blocks)."""
    if system is None:
        return ()
    if isinstance(system, str):
        return (SystemBlockDigest(*_system_text_digests(system)),)
    if not isinstance(system, list):
        digest = _short_hash(system)
        return (SystemBlockDigest(digest, digest),)
    out: list[SystemBlockDigest] = []
    for block in system:
        text = block.get("text") if isinstance(block, dict) else None
        if isinstance(text, str):
            digest, stable = _system_text_digests(text)
            out.append(SystemBlockDigest(digest, stable, _cache_control_ttl(block)))
        else:
            digest = _short_hash(block)
            out.append(SystemBlockDigest(digest, digest, _cache_control_ttl(block)))
    return tuple(out)


def digest_tools(tools: Any) -> tuple[ToolDigest, ...]:
    """Digest an Anthropic ``tools`` list, keeping names and deferred flags.

    A list equal to a recently digested one reuses its digests: comparing it
    with the kept copy is a memory compare, hashing it is a JSON encode.
    """
    if not isinstance(tools, list):
        return ()
    if not retains_content():
        return _digest_tools_uncached(tools)
    key = tuple(
        t.get("name") if isinstance(t, dict) and isinstance(t.get("name"), str) else None
        for t in tools
    )
    with _MEMO_LOCK:
        variants = list(_TOOLS_MEMO.get(key, ()))
    for kept, digests, _ in variants:
        if kept == tools and _same_types(kept, tools):
            with _MEMO_LOCK:
                entry = _TOOLS_MEMO.get(key)
                if entry is not None:
                    _TOOLS_MEMO.move_to_end(key)
                    for i, variant in enumerate(entry):
                        if variant[0] is kept:
                            entry.insert(0, entry.pop(i))
                            break
            return digests  # type: ignore[return-value]
    fresh = _digest_tools_uncached(tools)
    size = len(repr(tools))
    if size > _TOOLS_MEMO_CHARS:
        return fresh
    copied = copy.deepcopy(tools)
    with _MEMO_LOCK:
        entry = _TOOLS_MEMO.setdefault(key, [])
        entry.insert(0, (copied, fresh, size))
        del entry[_TOOLS_MEMO_VARIANTS:]
        _TOOLS_MEMO.move_to_end(key)
        while len(_TOOLS_MEMO) > _TOOLS_MEMO_SIZE:
            _TOOLS_MEMO.popitem(last=False)
        total = sum(variant[2] for entry in _TOOLS_MEMO.values() for variant in entry)
        while total > _TOOLS_MEMO_CHARS:
            oldest = next(iter(_TOOLS_MEMO))
            total -= _TOOLS_MEMO[oldest].pop()[2]
            if not _TOOLS_MEMO[oldest]:
                del _TOOLS_MEMO[oldest]
    return fresh


def _same_types(a: Any, b: Any) -> bool:
    """True when two ``==`` values also match type for type (``1``, ``1.0``
    and ``True`` are equal but encode, and so hash, differently; so do ``0.0``
    and ``-0.0``)."""
    if a is b:
        return True
    kind = type(a)
    if kind is not type(b):
        return False
    if isinstance(a, float):
        return math.copysign(1.0, a) == math.copysign(1.0, b)
    if isinstance(a, dict):
        pairs: Any = ((v, b[k]) for k, v in a.items())
    elif isinstance(a, (list, tuple)):
        pairs = zip(a, b, strict=True)
    else:
        return True
    # Most leaves are strings; checking them here skips a call per leaf.
    for x, y in pairs:
        if not (type(x) is str and type(y) is str) and not _same_types(x, y):
            return False
    return True


def _digest_tools_uncached(tools: list[Any]) -> tuple[ToolDigest, ...]:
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


def _message_ttl(raw: dict[str, Any]) -> str | None:
    """The TTL of the message's own marker, else of its first marked block."""
    ttl = _cache_control_ttl(raw)
    if isinstance(raw.get("content"), list):
        for block in raw["content"]:
            ttl = ttl or _cache_control_ttl(block)
    return ttl


def _message_checkpoints(raw: Any) -> tuple[tuple[str, str], ...]:
    """Every ``cache_control`` marker on a message and its blocks, in order."""
    if not isinstance(raw, dict):
        return ()
    out: list[tuple[str, str]] = []
    own = _cache_control_ttl(raw)
    if own:
        out.append(("", own))
    content = raw.get("content")
    if isinstance(content, list):
        for index, block in enumerate(content):
            ttl = _cache_control_ttl(block)
            if ttl:
                out.append((f"block[{index}]", ttl))
    return tuple(out)


def _block_images(block: Any) -> int:
    """How many images ``block`` is or holds (in a tool result's content)."""
    if not isinstance(block, dict):
        return 0
    if block.get("type") == "image":
        return 1
    inner = block.get("content") if block.get("type") == "tool_result" else None
    if not isinstance(inner, list):
        return 0
    return sum(1 for b in inner if isinstance(b, dict) and b.get("type") == "image")


def _message_image_blocks(raw: Any) -> tuple[int, ...]:
    """The block index of each image in ``raw``, in order."""
    content = raw.get("content") if isinstance(raw, dict) else None
    if not isinstance(content, list):
        return ()
    return tuple(i for i, block in enumerate(content) for _ in range(_block_images(block)))


Image = tuple[int, str, int]


def _prompt_images(per_message: Iterable[tuple[str, tuple[int, ...]]]) -> tuple[Image, ...]:
    """``(message index, role, block index)`` of every image, in order."""
    return tuple(
        (index, role, block) for index, (role, blocks) in enumerate(per_message) for block in blocks
    )


def _diff_images(
    before: tuple[Image, ...], after: tuple[Image, ...]
) -> tuple[str, str, int] | None:
    """Images added to or dropped from the prompt, which re-keys the message cache.

    Anthropic's caching docs list adding or removing images anywhere in the
    prompt among the changes that invalidate the message blocks. Returns the
    cause, its detail and the index of the message it points at. Images that
    only moved (same count) are left to the message diff.
    """
    if len(before) == len(after):
        return None
    k = next(
        (i for i, (b, a) in enumerate(zip(before, after, strict=False)) if b != a),
        min(len(before), len(after)),
    )
    cause, (index, role, block) = (
        ("images_added", after[k]) if len(after) > len(before) else ("images_removed", before[k])
    )
    return cause, f"msg[{index}]/{role}:block[{block}].image", index


_MESSAGE_INDEX = re.compile(r"^msg\[(\d+)\]|^msgs:\d+->(\d+)")


def _message_index(found: tuple[str, str]) -> int:
    """The message a message-segment cause points at (its detail's ``msg[i]``)."""
    match = _MESSAGE_INDEX.match(found[1])
    return int(match.group(1) or match.group(2)) if match else 0


def _digest_message(raw: Any) -> MessageDigest:
    if not isinstance(raw, dict):
        return MessageDigest("?", (("?", _short_hash(raw)),))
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
    return MessageDigest(
        role,
        tuple(blocks),
        _message_ttl(raw),
        _message_checkpoints(raw),
        _message_image_blocks(raw),
    )


def digest_messages(messages: Any) -> tuple[MessageDigest, ...]:
    """Digest a message list on its canonical form (annotations ignored)."""
    if not isinstance(messages, list):
        return ()
    return tuple(_digest_message(raw) for raw in messages)


def _longest_ttl(ttls: Iterable[str | None]) -> str | None:
    present: list[str] = [t for t in ttls if t]
    if not present:
        return None
    longest: str = max(present, key=lambda t: _TTL_RANK.get(t, 0))
    return longest


def _message_checkpoint_ttls(
    per_message: Any,
) -> list[tuple[str, str]]:
    """``(msg[k][.block[i]], ttl)`` from an iterable of per-message checkpoints."""
    out: list[tuple[str, str]] = []
    for index, checkpoints in enumerate(per_message):
        for where, ttl in checkpoints:
            out.append((f"msg[{index}].{where}" if where else f"msg[{index}]", ttl))
    return out


@dataclass(frozen=True, slots=True)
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
        return _longest_ttl(ttls)

    def _max_ttl_with(self, messages: list[Any] | None) -> str | None:
        """``max_ttl`` with ``messages`` (when given) as the message segment."""
        if messages is None:
            return self.max_ttl()
        return _longest_ttl(
            [replace(self, messages=None).max_ttl()]
            + [_message_ttl(raw) for raw in messages if isinstance(raw, dict)]
        )

    def _checkpoint_ttls(
        self, messages: list[Any] | None, *, deferred_keyed: bool = False
    ) -> dict[str, str]:
        """Each ``cache_control`` checkpoint's TTL, keyed by where it sits.

        ``messages`` (when given) supplies the message segment from the raw
        list, reading only the markers. A tool's position is its index among
        the tools that key the cache (:func:`_keyed_tools`), so repeated names
        keep separate checkpoints and a deferred tool does not shift them.
        """
        out: dict[str, str] = {}
        for index, block in enumerate(self.system):
            if block.ttl:
                out[f"system[{index}]"] = block.ttl
        for index, tool in enumerate(_keyed_tools(self.tools, deferred_keyed)):
            if tool.ttl:
                out[f"tool:{tool.name}@{index}"] = tool.ttl
        if messages is not None:
            per_message: Any = (_message_checkpoints(raw) for raw in messages)
        else:
            per_message = (d.checkpoints for d in self.messages or ())
        out.update(_message_checkpoint_ttls(per_message))
        return out


def fingerprint_or_none(
    body: Any, *, deferred_tools_keyed: bool = False
) -> RequestKeyFingerprint | None:
    """The request's fingerprint, or None when it cannot be taken.

    Handlers call this after the provider answered: a body that cannot be
    hashed (nested too deep, a lone surrogate) must not fail that response.
    """
    try:
        return RequestKeyFingerprint.from_request(body, deferred_tools_keyed=deferred_tools_keyed)
    except Exception:
        logger.debug("Cache-key fingerprint failed", exc_info=True)
        return None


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


def _keyed_tools(tools: tuple[ToolDigest, ...], deferred_keyed: bool) -> list[ToolDigest]:
    """The tools that key the cache.

    On a first-party upstream a deferred tool stays out of the prompt until
    the model loads it (see prefix_tracker.cache_key_tools), so only the
    loaded view keys the cache. Where deferred tools are sent eagerly, every
    tool keys it.
    """
    return [t for t in tools if deferred_keyed or not t.deferred]


def _diff_tools(
    prev: tuple[ToolDigest, ...],
    cur: tuple[ToolDigest, ...],
    *,
    deferred_keyed: bool = False,
) -> tuple[str, str] | None:
    prev_key = _keyed_tools(prev, deferred_keyed)
    cur_key = _keyed_tools(cur, deferred_keyed)
    if [(t.name, t.digest) for t in prev_key] == [(t.name, t.digest) for t in cur_key]:
        return None
    prev_names = [t.name for t in prev_key]
    cur_names = [t.name for t in cur_key]
    # Names compare as multisets: a client (or a non-first-party upstream that
    # does not reject them) may repeat a tool name.
    added = _multiset_minus(cur_names, prev_names)
    removed = _multiset_minus(prev_names, cur_names)
    # Where deferred tools key the cache, toggling the flag moves no name in or
    # out of the key: a repeated name was added or removed.
    if not deferred_keyed:
        prev_deferred = {t.name for t in prev if t.deferred}
        cur_deferred = {t.name for t in cur if t.deferred}
        toggled = [n for n in added if n in prev_deferred]
        toggled += [n for n in removed if n in cur_deferred]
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
        # Positions before ``moved`` match, so a repeated name came from after it.
        return "tools_reordered", f"tool:{name}@{prev_names.index(name, moved)}->{moved}"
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


def _diff_message_pair(index: int, p: MessageDigest, c: MessageDigest) -> tuple[str, str] | None:
    if p.role == c.role and p.blocks == c.blocks:
        return None
    if p.role != c.role:
        return "message_rewritten", f"msg[{index}]:role:{p.role}->{c.role}"
    where = f"msg[{index}]/{c.role}"
    if len(p.blocks) != len(c.blocks):
        return "message_rewritten", f"{where}:blocks:{len(p.blocks)}->{len(c.blocks)}"
    for b, (pb, cb) in enumerate(zip(p.blocks, c.blocks, strict=True)):
        if pb != cb:
            return "message_rewritten", f"{where}:block[{b}].{cb[0]}"
    return None


def _diff_messages(
    prev: tuple[MessageDigest, ...], cur: tuple[MessageDigest, ...]
) -> tuple[str, str] | None:
    if len(cur) < len(prev):
        return "history_shortened", f"msgs:{len(prev)}->{len(cur)}"
    for index, (p, c) in enumerate(zip(prev, cur, strict=False)):
        found = _diff_message_pair(index, p, c)
        if found is not None:
            return found
    return None


def _diff_raw_messages(prev: list[Any], cur: list[Any]) -> tuple[str, str] | None:
    """``_diff_messages`` on raw lists, hashing only the first differing message.

    Equal messages are skipped by comparing them as objects, a memory compare
    rather than serialising and hashing every block (base64 images included)
    of both histories.
    """
    if len(cur) < len(prev):
        return "history_shortened", f"msgs:{len(prev)}->{len(cur)}"
    for index, (p, c) in enumerate(zip(prev, cur, strict=False)):
        if p is c or (p == c and _same_types(p, c)):
            continue
        cp, cc = _canonicalize_for_prefix_compare(p), _canonicalize_for_prefix_compare(c)
        if cp == cc and _same_types(cp, cc):
            continue
        found = _diff_message_pair(index, _digest_message(p), _digest_message(c))
        if found is not None:
            return found
    return None


def _diff_ttl(
    before: dict[str, str],
    after: dict[str, str],
    before_max: str | None,
    after_max: str | None,
) -> tuple[str, str] | None:
    """A checkpoint that now asks for a shorter TTL than it did last turn.

    Checkpoints are matched by position (``system[i]``,
    ``tool:<name>@<i>``, ``msg[k]``, ``msg[k].block[i]``), so one marker moved from 1h to 5m is
    found even when another still asks for 1h. A breakpoint that moved to a
    new position falls back to comparing the longest TTL either request
    asked for.
    """
    for where, ttl in after.items():
        was = before.get(where)
        if was is not None and _TTL_RANK.get(ttl, 0) < _TTL_RANK.get(was, 0):
            return "ttl_downgraded", f"ttl:{where}:{was}->{ttl}"
    if before_max is None or after_max is None:
        return None
    if _TTL_RANK.get(after_max, 0) < _TTL_RANK.get(before_max, 0):
        return "ttl_downgraded", f"ttl:{before_max}->{after_max}"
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
    # Raw lists are read lazily: messages are compared only when no earlier
    # segment explains the miss, and only up to the first one that differs.
    if previous_messages is not None:
        prev = prev or RequestKeyFingerprint()
    if current_messages is not None:
        cur = cur or RequestKeyFingerprint()

    found: tuple[str, str] | None = None
    segment: str | None = None
    if prev is not None and cur is not None:
        p, c = prev, cur

        def diff_messages() -> tuple[str, str] | None:
            if previous_messages is not None and current_messages is not None:
                return _diff_raw_messages(previous_messages, current_messages)
            before = (
                digest_messages(previous_messages) if previous_messages is not None else p.messages
            )
            after = (
                digest_messages(current_messages) if current_messages is not None else c.messages
            )
            return _diff_messages(before or (), after or ())

        def images(fp: RequestKeyFingerprint, raw: list[Any] | None) -> tuple[Image, ...]:
            if raw is not None:
                return _prompt_images(
                    (
                        str(m.get("role", "?")) if isinstance(m, dict) else "?",
                        _message_image_blocks(m),
                    )
                    for m in raw
                )
            return _prompt_images((d.role, d.image_blocks) for d in fp.messages or ())

        def diff_message_segment() -> tuple[str, str] | None:
            # An image change names the cause unless the history was already
            # rewritten in an earlier message, which keys the cache first.
            found = diff_messages()
            image = _diff_images(images(p, previous_messages), images(c, current_messages))
            if image is not None and (found is None or image[2] <= _message_index(found)):
                return image[0], image[1]
            return found

        def diff_ttl() -> tuple[str, str] | None:
            return _diff_ttl(
                p._checkpoint_ttls(previous_messages, deferred_keyed=c.deferred_tools_keyed),
                c._checkpoint_ttls(current_messages, deferred_keyed=c.deferred_tools_keyed),
                p._max_ttl_with(previous_messages),
                c._max_ttl_with(current_messages),
            )

        keyed = p.keyed and c.keyed
        checks: list[tuple[str, Callable[[], tuple[str, str] | None]]] = []
        if keyed:
            if p.model != c.model and p.model is not None and c.model is not None:
                checks.append(("model", lambda: ("model_changed", f"model:{p.model}->{c.model}")))
            deferred_keyed = c.deferred_tools_keyed
            checks.append(
                ("tools", lambda: _diff_tools(p.tools, c.tools, deferred_keyed=deferred_keyed))
            )
            # Speed keeps the tools cache but invalidates system and messages,
            # so it sits between the two.
            checks.append(("speed", lambda: _diff_speed(p.speed, c.speed)))
            checks.append(("system", lambda: _diff_system(p.system, c.system)))
            checks.append(("tool_choice", lambda: _diff_tool_choice(p.tool_choice, c.tool_choice)))
            checks.append(("thinking", lambda: _diff_thinking(p.thinking, c.thinking)))
            checks.append(
                ("output_config", lambda: _diff_output_config(p.output_config, c.output_config))
            )
        has_prev = previous_messages is not None or p.messages is not None
        has_cur = current_messages is not None or c.messages is not None
        if has_prev and has_cur:
            checks.append(("messages", diff_message_segment))
        if keyed:
            checks.append(("ttl", diff_ttl))
        for name, check in checks:
            diff = check()
            if diff is not None:
                found, segment = diff, name
                break

    ttl = (cur._max_ttl_with(current_messages) if cur is not None else None) or _DEFAULT_TTL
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
    model's base input rate with Anthropic's structural multipliers. The id is
    looked up as sent, as the cost tracker resolves it (gateway alias and
    provider prefix), and as its plain Claude id (:func:`claude_model_key`), so
    dated, Bedrock, Vertex and dotted ids are priced like the model they name.
    ``0.0`` when the model is unpriced; callers show the token count alongside
    so an unpriced miss never reads as free.
    """
    if tokens <= 0 or not model:
        return 0.0
    try:
        from headroom.pricing.cache_ttl import cache_write_multiplier
        from headroom.pricing.litellm_pricing import get_model_pricing, resolve_litellm_model

        ttl = ttl if ttl in _TTL_RANK else _DEFAULT_TTL
        multiplier = cache_write_multiplier(ttl)
        plain = claude_model_key(model)
        rate: float | None = None
        for candidate in dict.fromkeys((model, resolve_litellm_model(model), plain)):
            pricing = get_model_pricing(candidate)
            if pricing is None:
                continue
            rate = pricing.cache_write_1h_per_1m if ttl == "1h" else pricing.cache_write_5m_per_1m
            if rate is None and pricing.input_cost_per_1m:
                rate = pricing.input_cost_per_1m * multiplier
            if rate is not None:
                break
        if rate is None:
            from headroom.pricing.anthropic_prices import ANTHROPIC_PRICES

            row = ANTHROPIC_PRICES.get(model) or ANTHROPIC_PRICES.get(plain)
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
    "claude_model_key",
    "SystemBlockDigest",
    "ThinkingDigest",
    "ToolDigest",
    "default_effort",
    "diagnose",
    "fingerprint_or_none",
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
