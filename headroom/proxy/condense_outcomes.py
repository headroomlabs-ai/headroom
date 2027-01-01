"""How turn-hook condensing went, per request and per conversation.

Plugins that condense prompt text with headroom-condense tag each request with
the outcome (``Condenser.outcome``): ``skill_listing`` for skill-search's
listing and ``tool_descriptions`` for tool-search's description condense, each
``condensed``, ``as_written_pinned`` (the conversation's first request missed
the condense wait, so it keeps the text as written for its whole life, which is
what keeps its prompt cache) or ``as_written`` (no conversation to pin).

This counts them for ``/stats`` and ``/stats/savings``: requests by outcome, and
conversations by the outcome of their first tagged request (a pinned
conversation keeps that outcome). A high ``as_written_pinned`` share means
first requests are missing the wait: a cold model, or a wait set too short
(``HEADROOM_CONDENSE_FIRST_WAIT_SECONDS``).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

TAGS = ("skill_listing", "tool_descriptions")
#: Conversations remembered per tag before the oldest is forgotten; a forgotten
#: live conversation is counted again once.
MAX_CONVERSATIONS = 4096


class CondenseOutcomes:
    def __init__(self, max_conversations: int = MAX_CONVERSATIONS) -> None:
        self._max = max(1, int(max_conversations))
        self._lock = threading.Lock()
        self._requests: dict[str, dict[str, int]] = {t: {} for t in TAGS}
        self._conversations: dict[str, dict[str, int]] = {t: {} for t in TAGS}
        self._seen: dict[str, OrderedDict[str, None]] = {t: OrderedDict() for t in TAGS}

    def record(self, conversation: str | None, tags: Mapping[str, Any] | None) -> None:
        if not tags:
            return
        with self._lock:
            for tag in TAGS:
                value = tags.get(tag)
                if not isinstance(value, str) or not value:
                    continue
                counts = self._requests[tag]
                counts[value] = counts.get(value, 0) + 1
                if not conversation:
                    continue
                seen = self._seen[tag]
                if conversation in seen:
                    seen.move_to_end(conversation)
                    continue
                seen[conversation] = None
                if len(seen) > self._max:
                    seen.popitem(last=False)
                convs = self._conversations[tag]
                convs[value] = convs.get(value, 0) + 1

    def snapshot(self) -> dict[str, dict[str, dict[str, int]]]:
        """``{tag: {"requests": {outcome: n}, "conversations": {outcome: n}}}``
        for each tag seen since start."""
        with self._lock:
            return {
                tag: {
                    "requests": dict(self._requests[tag]),
                    "conversations": dict(self._conversations[tag]),
                }
                for tag in TAGS
                if self._requests[tag]
            }

    def reset(self) -> None:
        with self._lock:
            for tag in TAGS:
                self._requests[tag].clear()
                self._conversations[tag].clear()
                self._seen[tag].clear()


_outcomes = CondenseOutcomes()


def get_condense_outcomes() -> CondenseOutcomes:
    return _outcomes
