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
        # Written so zero evidence leaves the score bit-exact: the naive
        # ``1 - (1 - c) * 0.5**n`` rounds 0.2 to 0.19999999999999996, which
        # would fail an equal ``min_trust``.
        remaining_distrust = 0.5 ** len(kinds)
        score = (1.0 - remaining_distrust) + score * remaining_distrust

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


def _real_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def trust_metadata_from_args(args: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the optional trust fields of a ``memory_save`` call.

    Returns only the fields that were given, normalized for storage.
    Raises ``ValueError`` with a caller-facing message on invalid input.
    """
    trust: dict[str, Any] = {}
    if (raw := args.get("confidence")) is not None:
        confidence = _real_number(raw)
        if confidence is None or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be a number between 0 and 1")
        trust["confidence"] = confidence
    if (raw := args.get("decay_half_life_days")) is not None:
        half_life = _real_number(raw)
        if half_life is None or not half_life > 0:
            raise ValueError("decay_half_life_days must be a positive number")
        trust["decay_half_life_days"] = half_life
    if (raw := args.get("verification")) is not None:
        if not isinstance(raw, list) or any(
            not isinstance(entry, str) or entry not in VERIFICATION_EVIDENCE for entry in raw
        ):
            raise ValueError(
                f"verification must be a list of: {', '.join(sorted(VERIFICATION_EVIDENCE))}"
            )
        trust["verification"] = sorted(set(raw))
    return trust


def parse_min_trust(value: object) -> float | None:
    """Validate a ``memory_search`` ``min_trust``; raises ``ValueError`` if invalid."""
    if value is None:
        return None
    min_trust = _real_number(value)
    if min_trust is None or not 0.0 <= min_trust <= 1.0:
        raise ValueError("min_trust must be a number between 0 and 1")
    return min_trust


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
