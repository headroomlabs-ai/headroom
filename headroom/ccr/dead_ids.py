"""Replace references to originals the request cannot answer (context mode).

An incoming message that carries a complete
Headroom marker or retrieval hint whose original is in no earlier message gets
a short fixed text in its place. The decision for message ``i`` reads only
``messages[:i]``, so it is the same on every later turn, after a restart and on
another replica, and the provider's cached prefix is not disturbed.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .context_mode import has_own_retrieval_tool
from .history_index import _ids_of, _keyed, _strings

NOTICE = "[full output no longer available; rerun the tool if needed]"
_HASH = r"(?:[a-f0-9]{24}|[a-f0-9]{12})"
#: Complete reference shapes only: a bare ID may be a git SHA or the caller's own.
_REFERENCE = re.compile(
    rf"<<ccr:(?P<row>{_HASH})(?: \d+_(?:rows|items)_offloaded|,[a-z0-9_]{{1,20}},[0-9.]+[KMG]?B)>>"
    rf"|\[[^\[\]\n]{{0,200}}?Retrieve (?:more|original): hash=(?P<bracket>{_HASH})[^\[\]\n]{{0,60}}\]"
    # The diff compressor writes it after a newline: one after an escaped newline,
    # a quote or a diff's +/- is file content.
    rf"|(?<!\\n)(?<![\"'+-])\[\d+ lines compressed to \d+\. Retrieve full diff: hash=(?P<diff>{_HASH})\]"
)
#: Quoted syntax (docs, tests, code about the markers) is left alone.
_CODE_SPAN = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)
#: Not applied to JSON documents: compressors put real markers in JSON strings.
_QUOTED = re.compile(_CODE_SPAN.pattern + r"|([\"'])(?:(?!\1)[^\n]){0,300}?\1", re.DOTALL)


def _replace(text: str, known: Callable[[str], bool]) -> str:
    if "ccr:" not in text and "hash=" not in text:
        return text
    pattern = _CODE_SPAN if text.lstrip()[:1] in ("{", "[") else _QUOTED
    quoted = [m.span() for m in pattern.finditer(text)]

    def swap(match: re.Match) -> str:
        key = match.group("row") or match.group("bracket") or match.group("diff")
        if known(key) or any(a < match.start() and match.end() < b for a, b in quoted):
            return str(match.group(0))
        return NOTICE

    return _REFERENCE.sub(swap, text)


_SIGNED = ("thinking", "redacted_thinking", "reasoning")
#: Gemini, Responses and Bedrock Converse mark a signed block with a key instead.
_SIGNED_KEYS = ("thoughtSignature", "encrypted_content", "reasoningContent")


def _rewrite(node: Any, known: Callable[[str], bool]) -> Any:
    """``node`` with dead references replaced; the same object when none were."""
    if isinstance(node, str):
        new = _replace(node, known)
        return node if new == node else new
    if isinstance(node, list):
        items = [_rewrite(item, known) for item in node]
        return node if all(a is b for a, b in zip(node, items, strict=True)) else items
    if isinstance(node, dict):
        # The provider rejects a request whose signed blocks were edited.
        if node.get("type") in _SIGNED or any(key in node for key in _SIGNED_KEYS):
            return node
        out = {key: _rewrite(value, known) for key, value in node.items()}
        return node if all(out[key] is node[key] for key in node) else out
    return node


def drop_dead_references(
    body: dict[str, Any], kept: Callable[[str], bool] = lambda _: False
) -> int:
    """Rewrite ``body``'s history in place; returns how many messages changed.

    ``kept`` answers for IDs held elsewhere (the opt-in late copy). A request
    relying on server-side history is left alone: the provider may still hold
    the original. So is one whose client has its own retrieval tool, which may
    answer from a store this request cannot show. Messages the caller pinned
    (``config.frozen_message_count``) are read but never changed.
    """
    if body.get("previous_response_id") or body.get("conversation"):
        return 0
    if has_own_retrieval_tool(body):
        return 0
    config = body.get("config")
    frozen = config.get("frozen_message_count") if isinstance(config, dict) else None
    if not isinstance(frozen, int):  # the handler reports a bad value
        frozen = 0
    changed = 0
    for name in ("messages", "input", "contents"):
        messages = body.get(name)
        if not isinstance(messages, list):
            continue
        # Index only up to the last message that carries a reference.
        cited = [i for i, m in enumerate(messages) if any(map(_REFERENCE.search, _strings(m)))]
        seen: set[bytes] = set()

        def known(key: str, seen: set[bytes] = seen) -> bool:
            return _keyed(key.encode()) in seen or kept(key)

        for i, message in enumerate(messages[: cited[-1] + 1] if cited else []):
            new = message if i < frozen else _rewrite(message, known)
            if i < cited[-1]:
                for text in _strings(message):
                    seen.update(_ids_of(text))
            if new is not message:
                messages[i] = new
                changed += 1
    return changed
