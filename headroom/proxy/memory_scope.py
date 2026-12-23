"""Memory-scope partitioning for response caches and prefix trackers.

When Headroom injects stored memories into a request, the forwarded bytes (and
so the answer) depend on the caller's memory scope — the resolved user and
project store — not just the client's raw request. Response-cache entries and
prefix-tracker replay state must never cross those scopes.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any

from headroom.proxy.internal_header_policy import MEMORY_SCOPE_HEADERS
from headroom.proxy.modes import is_cache_mode

logger = logging.getLogger(__name__)


def _resolve_store_scope(memory_handler: Any, request_context: Any | None) -> Any | None:
    router = getattr(memory_handler, "_router", None)
    scope_for = getattr(router, "scope_for", None)
    if request_context is not None and callable(scope_for):
        return scope_for(request_context)
    return None


def _scope_unresolved(memory_handler: Any, request_context: Any | None, scope: Any | None) -> bool:
    if scope is not None:
        mode = getattr(scope, "mode", None)
        return (
            getattr(mode, "value", str(mode)) == "project"
            and getattr(scope, "project_key", None) is None
            and getattr(scope, "db_path", None) is None
        )
    is_unresolved = getattr(memory_handler, "is_project_unresolved", None)
    return bool(callable(is_unresolved) and is_unresolved(request_context))


def _header_value(headers: Any, name: str) -> str | None:
    if not hasattr(headers, "items"):
        return None
    for key, value in headers.items():
        if str(key).lower() == name and value is not None:
            text = str(value).strip()
            return text or None
    return None


def _memory_scope_for(
    user_id: str | None,
    request_context: Any | None,
    scope: Any | None,
) -> str | None:
    if not user_id:
        return None
    material: dict[str, Any] = {"user_id": str(user_id)}
    if scope is not None:
        project_key = getattr(scope, "project_key", None)
        db_path = getattr(scope, "db_path", None)
        if project_key is None and db_path is None:
            return None
        mode = getattr(scope, "mode", None)
        material["mode"] = getattr(mode, "value", str(mode))
        material["project_key"] = project_key
        material["db_path"] = str(db_path) if db_path is not None else None
    else:
        headers = getattr(request_context, "headers", None) or {}
        for name in sorted(MEMORY_SCOPE_HEADERS):
            value = _header_value(headers, name)
            if value:
                material[name] = value
    payload = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def memory_scope_key(
    memory_handler: Any | None,
    user_id: str | None,
    request_context: Any | None,
) -> str | None:
    """Stable digest of the memory store + user a request resolves to.

    Returns ``None`` when no usable memory scope exists: no handler/user, or a
    fail-closed unresolved project (``project`` storage mode with no target).
    """
    if memory_handler is None:
        return None
    scope = _resolve_store_scope(memory_handler, request_context)
    return _memory_scope_for(user_id, request_context, scope)


def _context_injection_active(
    decision: Any,
    memory_handler: Any | None,
    request_context: Any | None,
    mode: str | None,
    scope: Any | None,
) -> bool:
    if not decision or not getattr(decision, "inject", False) or memory_handler is None:
        return False
    if is_cache_mode(mode):
        return False
    config = getattr(memory_handler, "config", None)
    if config is not None and not getattr(config, "inject_context", False):
        return False
    memory_mode = getattr(config, "mode", None) if config is not None else None
    if getattr(memory_mode, "value", memory_mode) == "tool":
        return False
    mode_name = getattr(decision, "mode_name", None)
    if mode_name is None:
        from headroom.proxy.helpers import get_memory_injection_mode

        mode_name = get_memory_injection_mode()
    if mode_name in ("disabled", "tool"):
        return False
    return not _scope_unresolved(memory_handler, request_context, scope)


def memory_context_injection_active(
    *,
    decision: Any,
    memory_handler: Any | None,
    request_context: Any | None,
    mode: str | None,
) -> bool:
    """True when this request can receive auto-injected memory context.

    Cache mode skips context injection to keep the provider prefix byte-stable,
    a handler without ``inject_context`` never appends context, ``tool`` memory
    mode and the disabled/tool injection modes return no context, and a
    fail-closed unresolved project has no store to read.
    """
    if not decision or not getattr(decision, "inject", False) or memory_handler is None:
        return False
    scope = _resolve_store_scope(memory_handler, request_context)
    return _context_injection_active(decision, memory_handler, request_context, mode, scope)


def resolve_memory_scope(
    *,
    decision: Any,
    memory_handler: Any | None,
    user_id: str | None,
    request_context: Any | None,
    mode: str | None,
) -> tuple[str | None, str | None]:
    """Return ``(memory_scope, tracker_partition)`` for one request.

    Resolves the memory store once and reuses ``decision.mode_name`` instead of
    re-reading the injection-mode environment. ``memory_scope`` keys the
    response-cache partition for any memory-enabled request;
    ``tracker_partition`` is set only when memory context may be injected
    (where the forwarded bytes carry scope-specific memory), and namespaces
    the prefix tracker. Both are ``None`` when memory is inactive.
    """
    if not decision or not getattr(decision, "inject", False) or memory_handler is None:
        return None, None
    scope = _resolve_store_scope(memory_handler, request_context)
    memory_scope = _memory_scope_for(user_id, request_context, scope)
    if memory_scope is None:
        return None, None
    if not _context_injection_active(decision, memory_handler, request_context, mode, scope):
        return memory_scope, None
    return memory_scope, memory_scope


@dataclass(frozen=True)
class InjectedMemory:
    """The memory block Headroom appended and where it was appended.

    ``anchor_text`` is the exact pre-append text of the mutated message/block,
    captured at injection time. ``message_index``/``block_index`` preserve its
    verified location (``block_index is None`` means string content); stripping
    tries that location first, requiring the anchor suffix to still be present.
    """

    text: str
    anchor_text: str | None = None
    message_index: int | None = None
    block_index: int | None = None


def _coerce_injected_memory(value: InjectedMemory | str | None) -> InjectedMemory | None:
    if value is None:
        return None
    if isinstance(value, InjectedMemory):
        return value if value.text else None
    if isinstance(value, str):
        return InjectedMemory(text=value, anchor_text=None) if value else None
    return None


def max_frozen_messages_for_injected_memory(
    injected_memory_text: InjectedMemory | str | None,
) -> int | None:
    """Upper bound on leading frozen messages when memory was injected.

    A provider cache breakpoint after the memory-bearing text can report the
    whole user message as cached, which would freeze that message. The replay
    snapshot strips the memory, so freezing it would stop the next repeated
    live turn from receiving recalled context. Capping the boundary before the
    injected message keeps that turn eligible for a fresh injection.
    """
    injected = _coerce_injected_memory(injected_memory_text)
    if injected is None or injected.message_index is None:
        return None
    return max(injected.message_index, 0)


def capture_injected_memory(
    before_messages: list[dict[str, Any]],
    after_messages: list[dict[str, Any]],
    injected_text: str,
) -> InjectedMemory:
    """Capture the exact injection anchor from the before/after message lists."""
    suffix = "\n\n" + injected_text
    for idx in range(len(after_messages) - 1, -1, -1):
        after = after_messages[idx]
        if not isinstance(after, dict):
            continue
        before = before_messages[idx] if idx < len(before_messages) else None
        before = before if isinstance(before, dict) else {}
        after_content = after.get("content")
        before_content = before.get("content")
        if isinstance(after_content, str) and after_content.endswith(suffix):
            if isinstance(before_content, str):
                if after_content != before_content + suffix:
                    continue
                anchor = before_content
            else:
                anchor = after_content[: -len(suffix)]
            return InjectedMemory(
                text=injected_text,
                anchor_text=anchor,
                message_index=idx,
                block_index=None,
            )
        if isinstance(after_content, list):
            before_blocks = before_content if isinstance(before_content, list) else []
            for block_idx, block in enumerate(after_content):
                if not isinstance(block, dict):
                    continue
                text = block.get("text")
                if not isinstance(text, str) or not text.endswith(suffix):
                    continue
                before_block = (
                    before_blocks[block_idx]
                    if block_idx < len(before_blocks) and isinstance(before_blocks[block_idx], dict)
                    else {}
                )
                before_text = before_block.get("text")
                if isinstance(before_text, str):
                    if text != before_text + suffix:
                        continue
                    anchor = before_text
                else:
                    anchor = text[: -len(suffix)]
                return InjectedMemory(
                    text=injected_text,
                    anchor_text=anchor,
                    message_index=idx,
                    block_index=block_idx,
                )
    return InjectedMemory(text=injected_text, anchor_text=None)


def _strip_memory_from_text(text: str, injected_text: str) -> str | None:
    for separator in ("\n\n", "\n"):
        needle = separator + injected_text
        index = text.rfind(needle)
        if index >= 0:
            return text[:index] + text[index + len(needle) :]
    return None


def _strip_anchored_memory(text: str, injected: InjectedMemory) -> str | None:
    anchor = injected.anchor_text
    if anchor is None:
        return None
    for separator in ("\n\n", "\n"):
        needle = anchor + separator + injected.text
        index = text.rfind(needle)
        if index >= 0:
            end_of_anchor = index + len(anchor)
            return text[:end_of_anchor] + text[index + len(needle) :]
    return None


def _injection_target_block_index(content: list[Any]) -> int | None:
    """Legacy fallback target selection for bare-string ``injected_text`` callers.

    Real requests carry an :class:`InjectedMemory` anchor captured at injection
    time; this preserves the old behavior for callers/tests passing only text.
    """
    has_cache_controlled = any(
        isinstance(block, dict) and "cache_control" in block for block in content
    )
    for block_idx, block in enumerate(content):
        if not isinstance(block, dict):
            continue
        if block.get("type") not in ("text", "input_text"):
            continue
        if has_cache_controlled and "cache_control" in block:
            continue
        return block_idx
    # Defensive fallback for test doubles/blocks without an explicit type.
    for block_idx, block in enumerate(content):
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            if has_cache_controlled and "cache_control" in block:
                continue
            return block_idx
    return None


def _strip_at_location(
    messages: list[dict[str, Any]],
    injected: InjectedMemory,
    message_index: int,
    block_index: int | None,
) -> list[dict[str, Any]] | None:
    if not (0 <= message_index < len(messages)):
        return None
    message = messages[message_index]
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if block_index is None:
        if not isinstance(content, str):
            return None
        stripped = _strip_anchored_memory(content, injected)
        if stripped is None:
            return None
        return [
            *messages[:message_index],
            {**message, "content": stripped},
            *messages[message_index + 1 :],
        ]
    if not isinstance(content, list) or not (0 <= block_index < len(content)):
        return None
    block = content[block_index]
    if not isinstance(block, dict):
        return None
    text = block.get("text")
    if not isinstance(text, str):
        return None
    stripped = _strip_anchored_memory(text, injected)
    if stripped is None:
        return None
    trimmed_block = {**block, "text": stripped}
    new_content = [*content[:block_index], trimmed_block, *content[block_index + 1 :]]
    return [
        *messages[:message_index],
        {**message, "content": new_content},
        *messages[message_index + 1 :],
    ]


def _anchor_candidates(
    messages: list[dict[str, Any]],
    injected: InjectedMemory,
) -> list[tuple[int, int | None]]:
    candidates: list[tuple[int, int | None]] = []
    for message_index in range(len(messages) - 1, -1, -1):
        message = messages[message_index]
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            if _strip_anchored_memory(content, injected) is not None:
                candidates.append((message_index, None))
        elif isinstance(content, list):
            for block_index, block in enumerate(content):
                if (
                    isinstance(block, dict)
                    and isinstance(block.get("text"), str)
                    and _strip_anchored_memory(block["text"], injected) is not None
                ):
                    candidates.append((message_index, block_index))
    return candidates


def _strip_injected_memory_outcome(
    messages: list[dict[str, Any]],
    injected_memory_text: InjectedMemory | str | None,
) -> tuple[list[dict[str, Any]], bool]:
    injected = _coerce_injected_memory(injected_memory_text)
    if injected is None or not messages:
        return messages, False
    if injected.anchor_text is not None:
        # Prefer the location captured at injection time; it must still match
        # the anchor suffix (indices may have shifted, so never trust blindly).
        if injected.message_index is not None:
            verified = _strip_at_location(
                messages, injected, injected.message_index, injected.block_index
            )
            if verified is not None:
                return verified, False
        candidates = _anchor_candidates(messages, injected)
        if len(candidates) == 1:
            message_index, block_index = candidates[0]
            unique = _strip_at_location(messages, injected, message_index, block_index)
            if unique is not None:
                return unique, False
            return messages, True
        if len(candidates) > 1:
            return messages, True
        # No block carries anchor + memory (a hook rewrote or removed it):
        # fail closed rather than recording a snapshot that may retain memory.
        return messages, True

    injected_text = injected.text
    for idx in range(len(messages) - 1, -1, -1):
        message = messages[idx]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            stripped = _strip_memory_from_text(content, injected_text)
            if stripped is not None:
                return [
                    *messages[:idx],
                    {**message, "content": stripped},
                    *messages[idx + 1 :],
                ], False
            return messages, False
        if isinstance(content, list):
            target_idx = _injection_target_block_index(content)
            if target_idx is None:
                return messages, False
            block = content[target_idx]
            text = block.get("text")
            if not isinstance(text, str):
                return messages, False
            stripped = _strip_memory_from_text(text, injected_text)
            if stripped is None:
                return messages, False
            trimmed_block = {**block, "text": stripped}
            new_content = [*content[:target_idx], trimmed_block, *content[target_idx + 1 :]]
            new_message = {**message, "content": new_content}
            return [*messages[:idx], new_message, *messages[idx + 1 :]], False
    return messages, False


def strip_injected_memory(
    messages: list[dict[str, Any]],
    injected_memory_text: InjectedMemory | str | None,
) -> list[dict[str, Any]]:
    """Remove the memory-context block Headroom appended before recording a snapshot.

    With an :class:`InjectedMemory`, tries the verified injection location
    first and then an unambiguous anchored text match, preserving later hook
    steering and never guessing between multiple matching blocks. A bare string
    falls back to legacy target selection. Returns the input list unchanged
    when nothing matches or the target is ambiguous.
    """
    stripped, _ambiguous = _strip_injected_memory_outcome(messages, injected_memory_text)
    return stripped


def strip_injected_memory_for_snapshot(
    messages: list[dict[str, Any]],
    injected_memory_text: InjectedMemory | str | None,
) -> list[dict[str, Any]] | None:
    """Stripped snapshot for replay tracking, or ``None`` when unaccounted for.

    Callers must not record a replay snapshot when this returns ``None``:
    guessing could corrupt client content or retain injected memory.
    """
    stripped, unaccounted = _strip_injected_memory_outcome(messages, injected_memory_text)
    if unaccounted:
        logger.warning(
            "Injected memory target is ambiguous or missing after transformation; "
            "skipping replay snapshot"
        )
        return None
    return stripped


def message_token_counts_for_stripped_snapshot(
    tracker: Any,
    forwarded_messages: list[dict[str, Any]],
    injected_memory_text: InjectedMemory | str | None,
    *,
    extra_messages: tuple[dict[str, Any], ...] = (),
) -> list[int] | None:
    """Token counts for ``update_from_response`` when its snapshot stripped memory.

    The provider's cache token counts were earned by the messages actually
    forwarded, which include the injected memory block. Letting the tracker
    estimate from the shortened replay snapshot undercounts that message and
    can mark it frozen; the next turn's memory append then skips the frozen
    user message and drops recalled context. Returns ``None`` when no memory
    was injected so non-memory behavior is unchanged.
    """
    if _coerce_injected_memory(injected_memory_text) is None:
        return None
    from headroom.cache.prefix_tracker import PrefixCacheTracker

    estimator = getattr(tracker, "_estimate_message_tokens", None)
    if not callable(estimator):
        estimator = PrefixCacheTracker._estimate_message_tokens
    return estimator([*forwarded_messages, *extra_messages])
