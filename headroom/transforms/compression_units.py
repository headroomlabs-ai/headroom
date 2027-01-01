"""Provider-neutral compression units.

Provider adapters own request-envelope details and cache/live-zone decisions.
They should extract only safe, mutable text ranges into ``CompressionUnit``
objects, ask ContentRouter to compress each unit, then splice accepted
replacements back into their native request shape.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Protocol

from headroom.ccr_files import FILE_HINT_PREFIX, FileRetrieval

from .content_router import (
    CCR_MARKER_HASH,
    CompressionStrategy,
    ContentRouter,
    RouterCompressionResult,
)
from .exec_envelope import unwrap_exec_envelope


class TokenCounterLike(Protocol):
    def count_text(self, text: str) -> int: ...


@dataclass(frozen=True)
class CompressionUnit:
    """One provider-extracted, cache-safe text slot."""

    text: str
    provider: str
    endpoint: str
    role: str
    item_type: str
    cache_zone: str = "live"
    mutable: bool = True
    context: str = ""
    question: str | None = None
    bias: float = 1.0
    min_bytes: int = 512
    metadata: dict[str, str] = field(default_factory=dict)


# Categorical buckets for unit-level outcomes. Lets log readers filter
# by "what kind of decision" without parsing per-event reason strings.
# - applied:           the compressor ran and produced shorter bytes
# - protected_role:    role guard (user/system/assistant) refused compression
# - cache_zone:        unit lived in a non-live cache zone (e.g. prefix)
# - size_floor:        text_bytes < min_bytes — too small to be worth it
# - immutable:         caller marked the unit unmutable
# - compressor_noop:   router returned identical bytes (no compression possible)
# - already_compressed: input already carried a CCR retrieval marker
# - rejected_not_smaller: compressor produced output >= input tokens
# - cache_hit:         reserved; cached unit reuse is caller-level (the OpenAI
#                      Responses handler's unit-result cache) and is surfaced
#                      via RouterCompressionResult.cache_hit, not as a reason
#                      here — no code path produces this category today
# - deadline:          the request's compression deadline had passed before
#                      this unit started, so it was left unchanged
UNIT_REASON_CATEGORIES = {
    None: "applied",
    "protected_user_message": "protected_role",
    "protected_system_message": "protected_role",
    "protected_assistant_message": "protected_role",
    "immutable": "immutable",
    "below_unit_floor": "size_floor",
    "router_no_change": "compressor_noop",
    "already_compressed": "already_compressed",
    "rejected_not_smaller": "rejected_not_smaller",
    "deadline_exceeded": "deadline",
}


def _categorize_reason(reason: str | None) -> str:
    if reason is None:
        return "applied"
    if reason in UNIT_REASON_CATEGORIES:
        return UNIT_REASON_CATEGORIES[reason] or "applied"
    # cache_zone_* uses a dynamic suffix (cache_zone_frozen, cache_zone_prefix, …)
    if reason.startswith("cache_zone_"):
        return "cache_zone"
    return "other"


@dataclass(frozen=True)
class UnitCompressionResult:
    original: str
    compressed: str
    modified: bool
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    transforms_applied: list[str]
    strategy: str
    reason: str | None = None
    router_result: RouterCompressionResult | None = None
    # Context for log readers: why the outcome looked the way it did.
    # `text_bytes` + `min_bytes` together explain size_floor decisions;
    # `reason_category` is the high-level bucket for dashboard grouping.
    text_bytes: int = 0
    min_bytes: int = 0
    reason_category: str = "applied"


@dataclass(frozen=True)
class RoutedCompressionUnit:
    """A unit paired with its provider-owned slot reference."""

    unit: CompressionUnit
    slot: object


# Marker lines must carry a real hash (or a file hint path/URL), not just the
# literal phrase. File hints are concrete: FileRetrieval emits
# "Read full output: /<abs path>" and GatewayRetrieval emits
# "Read full output: GET https?://<gateway>/v1/ccr/<handle> ...". The hash
# shape is shared with the router's already-compressed check. The suffix/path
# parts are bounded or fixed-prefix matches so matching stays linear on
# attacker-controlled lines.
_CCR_MARKER_RE = re.compile(
    rf"(?m)^.*(?:"
    rf"Retrieve (?:more|original): hash={CCR_MARKER_HASH}"
    rf"|<<ccr:{CCR_MARKER_HASH}[^<>\n]{{0,64}}>>"
    rf"|{re.escape(FILE_HINT_PREFIX)}(?:/[^\r\n]+|GET https?://[^\s\r\n]+)"
    rf").*$"
)

_LOSSY_UNMARKED_STRATEGIES = {
    CompressionStrategy.KOMPRESS.value,
    CompressionStrategy.TEXT.value,
    CompressionStrategy.CODE_AWARE.value,
    CompressionStrategy.HTML.value,
}


def _is_structured_shell_output(text: str) -> bool:
    nonempty_lines = [line for line in text.splitlines() if line.strip()]
    return len(nonempty_lines) >= 3


def find_content_router(transforms: object) -> ContentRouter | None:
    """Return the first ContentRouter in a pipeline or iterable."""

    candidates = getattr(transforms, "transforms", transforms)
    if not isinstance(candidates, Iterable):
        return None
    for transform in candidates:
        if isinstance(transform, ContentRouter):
            return transform
    return None


def _compress_live_text_with_markers(
    unit: CompressionUnit,
    *,
    router: ContentRouter,
) -> tuple[str, list[str], RouterCompressionResult | None]:
    """Compress text around CCR markers while preserving marker bytes."""

    parts: list[str] = []
    transforms: list[str] = []
    last_end = 0
    last_router_result: RouterCompressionResult | None = None

    for match in _CCR_MARKER_RE.finditer(unit.text):
        prefix = unit.text[last_end : match.start()]
        if prefix:
            compressed_prefix, prefix_transforms, last_router_result = _compress_marker_free_text(
                prefix,
                unit=unit,
                router=router,
                last_router_result=last_router_result,
            )
            parts.append(compressed_prefix)
            transforms.extend(prefix_transforms)
        # The hint owns its line ending. Keep subsequent indentation and
        # trailing whitespace in the byte-exact payload we publish.
        last_end = match.end()
        if unit.text.startswith("\n", last_end):
            last_end += 1
        parts.append(unit.text[match.start() : last_end])

    suffix = unit.text[last_end:]
    if suffix:
        compressed_suffix, suffix_transforms, last_router_result = _compress_marker_free_text(
            suffix,
            unit=unit,
            router=router,
            last_router_result=last_router_result,
        )
        parts.append(compressed_suffix)
        transforms.extend(suffix_transforms)

    if transforms:
        transforms.insert(0, "ccr_marker_preserving")

    return "".join(parts), transforms, last_router_result


def _render_tool_retrieval(
    unit: CompressionUnit, router: ContentRouter, original: str, replacement: str
) -> str:
    """Render only newly compressed text, leaving existing hints untouched."""
    config = getattr(router, "config", None)
    files: FileRetrieval | None = getattr(config, "file_retrieval", None)
    if (
        config is not None
        and files is not None
        and config.ccr_inject_marker
        and unit.role == "tool"
    ):
        return files.render(original, replacement)
    return replacement


def _compress_marker_free_text(
    text: str,
    *,
    unit: CompressionUnit,
    router: ContentRouter,
    last_router_result: RouterCompressionResult | None,
) -> tuple[str, list[str], RouterCompressionResult | None]:
    # Equivalent to the old `^(\s*)(.*?)(\s*)$` groups, but linear: `str` strip
    # methods use the same Unicode whitespace class as `\s`.
    stripped = text.lstrip()
    leading = text[: len(text) - len(stripped)]
    core = stripped.rstrip()
    trailing = stripped[len(core) :]
    if len(core.encode("utf-8", errors="replace")) < unit.min_bytes:
        return text, [], last_router_result

    router_result = router.compress(
        core,
        context=unit.context,
        question=unit.question,
        bias=unit.bias,
    )
    replacement = _render_tool_retrieval(
        unit, router, text, f"{leading}{router_result.compressed}{trailing}"
    )
    if replacement == text:
        return text, [], router_result

    strategy = router_result.strategy_used.value
    return (
        replacement,
        [
            f"router:{unit.provider}:{unit.endpoint}:{unit.item_type}:{strategy}",
            strategy,
        ],
        router_result,
    )


def check_unit_protection(unit: CompressionUnit) -> str | None:
    """Return the early refusal reason if a unit is protected, else None."""
    if not unit.mutable:
        return "immutable"
    if unit.role == "user" and unit.metadata.get("compress_user") != "true":
        return "protected_user_message"
    if unit.role in {"system", "developer"}:
        return "protected_system_message"
    if unit.role == "assistant" and unit.metadata.get("compress_assistant") != "true":
        return "protected_assistant_message"
    if unit.cache_zone != "live":
        return f"cache_zone_{unit.cache_zone}"
    return None


def compress_unit_with_router(
    unit: CompressionUnit,
    *,
    router: ContentRouter,
    tokenizer: TokenCounterLike,
    target_ratio: float | None = None,
    deadline_started_at: float | None = None,
) -> UnitCompressionResult:
    """Compress one safe text unit through ContentRouter.

    The final accept/reject gate uses the provider/model tokenizer, not the
    router's internal word-count estimates.

    ``deadline_started_at`` is the deadline origin of the request this unit
    belongs to (see ``ContentRouter.share_request_deadline``). Once that
    deadline has passed the unit is returned unchanged without entering the
    router.
    """

    tokens_before = tokenizer.count_text(unit.text)
    text_bytes = len(unit.text.encode("utf-8", errors="replace"))
    envelope = (
        unwrap_exec_envelope(unit.text)
        if unit.role == "tool" and check_unit_protection(unit) is None
        else None
    )
    if envelope is not None:
        fields, output = envelope
        inner = compress_unit_with_router(
            replace(unit, text=output),
            router=router,
            tokenizer=tokenizer,
            target_ratio=target_ratio,
            deadline_started_at=deadline_started_at,
        )
        text = fields + inner.compressed
        tokens_after = tokenizer.count_text(text)
        if tokens_after < tokens_before:
            return replace(
                inner,
                original=unit.text,
                compressed=text,
                modified=True,
                tokens_before=tokens_before,
                tokens_after=tokens_after,
                tokens_saved=tokens_before - tokens_after,
                transforms_applied=[
                    f"router:{unit.provider}:{unit.endpoint}:{unit.item_type}:exec_envelope",
                    *inner.transforms_applied,
                ],
                reason=None,
                reason_category="applied",
                text_bytes=text_bytes,
            )
    base = UnitCompressionResult(
        original=unit.text,
        compressed=unit.text,
        modified=False,
        tokens_before=tokens_before,
        tokens_after=tokens_before,
        tokens_saved=0,
        transforms_applied=[],
        strategy=CompressionStrategy.PASSTHROUGH.value,
        router_result=None,
        text_bytes=text_bytes,
        min_bytes=unit.min_bytes,
        reason_category="applied",
    )

    def _with_reason(**kw: object) -> UnitCompressionResult:
        # Every early-return path goes through here so reason_category
        # stays in sync with reason. Log readers grep by category for
        # quick "how many units were size-floored this hour" answers.
        reason_val = kw.get("reason")
        if isinstance(reason_val, str) or reason_val is None:
            kw["reason_category"] = _categorize_reason(reason_val)
        return replace(base, **kw)  # type: ignore[arg-type]

    protection_reason = check_unit_protection(unit)
    if protection_reason is not None:
        return _with_reason(reason=protection_reason)
    if text_bytes < unit.min_bytes:
        # The floor keeps small text off the lossy compressors; a fold loses nothing.
        # The caller says which outputs are known not to be file reads.
        fold = router.fold_below_floor(unit.text) if "fold_small" in unit.metadata else None
        tokens_after = tokenizer.count_text(fold[0]) if fold else tokens_before
        if fold is None or tokens_after >= tokens_before:
            return _with_reason(reason="below_unit_floor")
        return replace(
            base,
            compressed=fold[0],
            modified=True,
            tokens_after=tokens_after,
            tokens_saved=tokens_before - tokens_after,
            transforms_applied=[
                f"router:{unit.provider}:{unit.endpoint}:{unit.item_type}:{fold[1]}"
            ],
            strategy=CompressionStrategy.LOSSLESS.value,
        )
    if deadline_started_at is not None and not router.share_request_deadline(deadline_started_at):
        return _with_reason(reason="deadline_exceeded")

    prior_target_ratio = getattr(router, "_runtime_target_ratio", None)
    if target_ratio is not None:
        router._runtime_target_ratio = target_ratio
    if _CCR_MARKER_RE.search(unit.text):
        try:
            replacement, marker_transforms, router_result = _compress_live_text_with_markers(
                unit,
                router=router,
            )
        finally:
            if target_ratio is not None:
                router._runtime_target_ratio = prior_target_ratio
        if replacement == unit.text:
            return _with_reason(
                router_result=router_result,
                reason="already_compressed",
            )

        tokens_after = tokenizer.count_text(replacement)
        if tokens_after >= tokens_before:
            return _with_reason(
                compressed=replacement,
                tokens_after=tokens_after,
                router_result=router_result,
                reason="rejected_not_smaller",
            )

        return UnitCompressionResult(
            original=unit.text,
            compressed=replacement,
            modified=True,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_saved=tokens_before - tokens_after,
            transforms_applied=marker_transforms,
            strategy="ccr_marker_preserving",
            reason=None,
            router_result=router_result,
            text_bytes=text_bytes,
            min_bytes=unit.min_bytes,
            reason_category="applied",
        )

    try:
        router_result = router.compress(
            unit.text,
            context=unit.context,
            question=unit.question,
            bias=unit.bias,
        )
    finally:
        if target_ratio is not None:
            router._runtime_target_ratio = prior_target_ratio
    replacement = _render_tool_retrieval(unit, router, unit.text, router_result.compressed)
    strategy = router_result.strategy_used.value
    if replacement == unit.text:
        return _with_reason(
            strategy=strategy,
            router_result=router_result,
            reason="router_no_change",
        )

    tokens_after = tokenizer.count_text(replacement)
    if tokens_after >= tokens_before:
        return _with_reason(
            compressed=replacement,
            tokens_after=tokens_after,
            strategy=strategy,
            router_result=router_result,
            reason="rejected_not_smaller",
        )

    if (
        unit.role == "tool"
        and unit.item_type == "local_shell_call_output"
        and _is_structured_shell_output(unit.text)
        and strategy in _LOSSY_UNMARKED_STRATEGIES
    ):
        if not _CCR_MARKER_RE.search(replacement):
            return _with_reason(
                strategy=strategy,
                router_result=router_result,
                reason="lossy_unrecoverable_tool_output",
            )

    return UnitCompressionResult(
        original=unit.text,
        compressed=replacement,
        modified=True,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_saved=tokens_before - tokens_after,
        transforms_applied=[
            f"router:{unit.provider}:{unit.endpoint}:{unit.item_type}:{strategy}",
            strategy,
        ],
        strategy=strategy,
        reason=None,
        router_result=router_result,
        text_bytes=text_bytes,
        min_bytes=unit.min_bytes,
        reason_category="applied",
    )


def compress_units_with_router(
    units: Iterable[RoutedCompressionUnit],
    *,
    router: ContentRouter,
    tokenizer: TokenCounterLike,
) -> list[tuple[object, UnitCompressionResult]]:
    """Compress provider-extracted units and preserve provider slot refs.

    Provider adapters use this when they have many candidate text slots in one
    request envelope. The slot object is intentionally opaque here; only the
    provider adapter knows how to splice the result back into its native shape.
    """

    return [
        (routed.slot, compress_unit_with_router(routed.unit, router=router, tokenizer=tokenizer))
        for routed in units
    ]
