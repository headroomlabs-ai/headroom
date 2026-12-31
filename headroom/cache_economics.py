"""Lightweight provider cache fallbacks shared by all pricing surfaces.

Published per-model catalog rates always take precedence. These ratios are
estimates for priced models whose catalog row has no cache rates. xAI uses
a 0.16 read ratio and no write premium; known model rates override it.

Anthropic's read ratio is not one number per family: some Claude releases bill
cache hits below the standard 0.1x. :func:`cache_read_multiplier` is the one
place that knows which (https://platform.claude.com/docs/en/about-claude/pricing).
"""

import os
import re
from typing import Any

CACHE_ECONOMICS: dict[str, dict[str, Any]] = {
    "anthropic": {
        "read_multiplier": 0.1,
        "write_multiplier": 1.25,
        "label": "Explicit breakpoints, 5-min TTL",
    },
    "openai": {
        "read_multiplier": 0.5,
        "write_multiplier": 1.0,
        "label": "Automatic, no TTL control",
    },
    "gemini": {
        "read_multiplier": 0.1,
        "write_multiplier": 1.0,
        "label": "Explicit cachedContent, configurable TTL",
    },
    "bedrock": {
        "read_multiplier": 0.1,
        "write_multiplier": 1.25,
        "label": "Same as Anthropic (Bedrock)",
    },
    "xai": {"read_multiplier": 0.16, "write_multiplier": 1.0, "label": "Automatic, no TTL control"},
}

#: Claude releases whose cache hits are billed below the standard 0.1x of base
#: input. Matched anywhere in the id so dated, Bedrock (``anthropic.``,
#: ``us.anthropic.``), Vertex (``@``) and dotted (``claude-opus-5.5``) forms hit.
_CLAUDE_CACHE_READ_MULTIPLIERS: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(fable|mythos)-5[-.][12](?!\d)"), 0.025),
    (re.compile(r"(opus|sonnet)-5[-.][56](?!\d)"), 0.05),
)


def _alias_target(model: str) -> str:
    """The model ``HEADROOM_MODEL_ALIAS_MAP`` maps a gateway alias to.

    The rate follows the model the gateway serves, not the name the client
    sent. The pricing module is imported only when a map is configured.
    """
    if not os.environ.get("HEADROOM_MODEL_ALIAS_MAP", "").strip():
        return model
    from headroom.pricing.litellm_pricing import alias_target

    return alias_target(model)


def caches_only_at_breakpoints(model: str | None) -> bool:
    """True for a Claude model, whose prompt cache works only at ``cache_control`` breakpoints.

    Other models served through the Anthropic API may cache a prefix on their
    own. A gateway alias in ``HEADROOM_MODEL_ALIAS_MAP`` counts as the model it
    maps to.
    """
    return isinstance(model, str) and "claude" in _alias_target(model).lower()


def cache_read_multiplier(model: str | None, default: float = 0.1) -> float:
    """Base-input multiplier for a cache read (hit or refresh) on ``model``.

    Claude Fable/Mythos 5.1 and 5.2 bill 0.025x, Opus/Sonnet 5.5 and 5.6 0.05x,
    and every other Claude model the standard 0.1x. ``default`` is returned
    for any model not listed, so callers keep their own family ratio for
    non-Claude models. A gateway alias in ``HEADROOM_MODEL_ALIAS_MAP`` is
    priced as the model it maps to.
    """
    name = _alias_target(model).lower() if isinstance(model, str) else ""
    if "claude" not in name:
        return default
    for pattern, multiplier in _CLAUDE_CACHE_READ_MULTIPLIERS:
        if pattern.search(name):
            return multiplier
    return default
