"""Pure memory ranking policy helpers.

This module owns timestamp parsing and recency score math for proxy memory
ranking. It deliberately avoids backend objects and ranker classes so the
formula can be tested, ported, and reused independently of retrieval adapters.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

UTC = timezone.utc

# Verification evidence kinds that raise a memory's trust score.
VERIFICATION_EVIDENCE = frozenset({"test_pass", "human_review"})


def parse_memory_created_at(value: object) -> datetime | None:
    """Best-effort parse of a memory timestamp into a UTC-aware datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def memory_recency_factor(
    *,
    now: datetime,
    created_at: datetime | None,
    decay_days: float,
) -> float:
    """Compute the recency multiplier for one memory candidate.

    Missing timestamps and future timestamps are neutral. For normal historical
    timestamps the multiplier is ``exp(-age_days / decay_days)``.
    """
    if created_at is None:
        return 1.0
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)

    age_days = (now - created_at).total_seconds() / 86400.0
    if age_days <= 0:
        return 1.0
    return math.exp(-age_days / decay_days)


def memory_trust_score(*, metadata: Mapping[str, Any], now: datetime) -> float | None:
    """Compute the opt-in trust score for one memory, or None without confidence.

    Confidence is clamped to ``[0, 1]``. Each distinct verification evidence kind
    halves the remaining distrust, and a positive ``decay_half_life_days`` halves
    trust once per elapsed half-life. Missing, malformed, or future timestamps
    are neutral, mirroring :func:`memory_recency_factor`.
    """
    raw_confidence = metadata.get("confidence")
    if raw_confidence is None or isinstance(raw_confidence, bool):
        return None
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    score = min(1.0, max(0.0, confidence))

    verification = metadata.get("verification")
    if isinstance(verification, list):
        kinds = {
            entry
            for entry in verification
            if isinstance(entry, str) and entry in VERIFICATION_EVIDENCE
        }
        score = 1.0 - (1.0 - score) * 0.5 ** len(kinds)

    raw_half_life = metadata.get("decay_half_life_days")
    if isinstance(raw_half_life, bool) or not isinstance(raw_half_life, (int, float)):
        return score
    half_life = float(raw_half_life)
    if not math.isfinite(half_life) or half_life <= 0:
        return score

    created_at = parse_memory_created_at(metadata.get("created_at_utc"))
    if created_at is None:
        return score
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    age_days = (now - created_at).total_seconds() / 86400.0
    if age_days <= 0:
        return score
    return float(score * 0.5 ** (age_days / half_life))


def boost_memory_score(
    *,
    score: float,
    now: datetime,
    created_at: datetime | None,
    decay_days: float,
) -> float:
    """Apply the recency multiplier to a backend similarity score."""
    return score * memory_recency_factor(
        now=now,
        created_at=created_at,
        decay_days=decay_days,
    )
