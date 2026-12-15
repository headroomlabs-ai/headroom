"""Tests for pure memory rank policy formulas."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from headroom.proxy.memory_rank_policy import (
    boost_memory_score,
    memory_recency_factor,
    memory_trust_score,
    parse_memory_created_at,
    parse_min_trust,
    trust_metadata_for_update,
    trust_metadata_from_args,
)

_UTC = timezone.utc


def test_parse_memory_created_at_accepts_zulu_iso_string() -> None:
    parsed = parse_memory_created_at("2026-05-19T12:00:00Z")
    assert parsed == datetime(2026, 5, 19, 12, 0, tzinfo=_UTC)


def test_parse_memory_created_at_normalizes_naive_datetime_to_utc() -> None:
    parsed = parse_memory_created_at(datetime(2026, 5, 19, 12, 0))
    assert parsed == datetime(2026, 5, 19, 12, 0, tzinfo=_UTC)


def test_parse_memory_created_at_invalid_values_are_neutral() -> None:
    assert parse_memory_created_at("not-a-date") is None
    assert parse_memory_created_at(123) is None
    assert parse_memory_created_at(None) is None


def test_memory_recency_factor_uses_exponential_decay() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    created_at = now - timedelta(days=30)
    factor = memory_recency_factor(now=now, created_at=created_at, decay_days=30.0)
    assert math.isclose(factor, math.exp(-1), rel_tol=1e-12)


def test_memory_recency_factor_treats_missing_and_future_dates_as_neutral() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    future = now + timedelta(days=3)
    assert memory_recency_factor(now=now, created_at=None, decay_days=30.0) == 1.0
    assert memory_recency_factor(now=now, created_at=future, decay_days=30.0) == 1.0


def test_boost_memory_score_applies_recency_factor() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    created_at = now - timedelta(days=60)
    boosted = boost_memory_score(
        score=0.9,
        now=now,
        created_at=created_at,
        decay_days=30.0,
    )
    assert math.isclose(boosted, 0.9 * math.exp(-2), rel_tol=1e-12)


def test_memory_trust_score_requires_confidence() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    assert memory_trust_score(metadata={}, now=now) is None
    assert memory_trust_score(metadata={"verification": ["test_pass"]}, now=now) is None
    assert memory_trust_score(metadata={"confidence": "high"}, now=now) is None
    assert memory_trust_score(metadata={"confidence": None}, now=now) is None
    assert memory_trust_score(metadata={"confidence": True}, now=now) is None


def test_memory_trust_score_clamps_confidence() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    assert memory_trust_score(metadata={"confidence": -1.0}, now=now) == 0.0
    assert memory_trust_score(metadata={"confidence": 3.0}, now=now) == 1.0
    assert memory_trust_score(metadata={"confidence": 0.4}, now=now) == pytest.approx(0.4)


def test_memory_trust_score_verification_halves_remaining_distrust() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    one = memory_trust_score(metadata={"confidence": 0.5, "verification": ["test_pass"]}, now=now)
    two = memory_trust_score(
        metadata={"confidence": 0.5, "verification": ["test_pass", "human_review"]}, now=now
    )
    assert one == pytest.approx(0.75)
    assert two == pytest.approx(0.875)


@pytest.mark.parametrize("verification", [None, [], ["unknown"]])
def test_memory_trust_score_without_evidence_keeps_confidence_exact(
    verification: list[str] | None,
) -> None:
    # A min_trust equal to the saved confidence must still qualify, so the
    # no-evidence path cannot introduce float error (0.2 -> 0.19999999999999996).
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    metadata: dict[str, object] = {"confidence": 0.2}
    if verification is not None:
        metadata["verification"] = verification
    assert memory_trust_score(metadata=metadata, now=now) == 0.2


def test_trust_metadata_from_args_normalizes_given_fields() -> None:
    assert trust_metadata_from_args({"content": "x"}) == {}
    assert trust_metadata_from_args(
        {"confidence": 1, "decay_half_life_days": 7, "verification": ["test_pass", "test_pass"]}
    ) == {"confidence": 1.0, "decay_half_life_days": 7.0, "verification": ["test_pass"]}


@pytest.mark.parametrize(
    ("args", "field"),
    [
        ({"confidence": 1.5}, "confidence"),
        ({"confidence": True}, "confidence"),
        ({"confidence": "0.5"}, "confidence"),
        ({"confidence": float("nan")}, "confidence"),
        ({"confidence": float("inf")}, "confidence"),
        ({"confidence": 10**400}, "confidence"),
        ({"decay_half_life_days": 0}, "decay_half_life_days"),
        ({"decay_half_life_days": False}, "decay_half_life_days"),
        ({"decay_half_life_days": float("inf")}, "decay_half_life_days"),
        ({"decay_half_life_days": float("nan")}, "decay_half_life_days"),
        ({"decay_half_life_days": 10**400}, "decay_half_life_days"),
        ({"verification": "test_pass"}, "verification"),
        ({"verification": ["guess"]}, "verification"),
    ],
)
def test_trust_metadata_from_args_rejects_invalid_fields(
    args: dict[str, object], field: str
) -> None:
    with pytest.raises(ValueError, match=field):
        trust_metadata_from_args(args)


def test_parse_min_trust() -> None:
    assert parse_min_trust(None) is None
    assert parse_min_trust(0) == 0.0
    for bad in (-0.1, 1.1, True, "0.5"):
        with pytest.raises(ValueError, match="min_trust"):
            parse_min_trust(bad)


def test_memory_trust_score_ignores_duplicate_and_unknown_evidence() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    duplicated = memory_trust_score(
        metadata={"confidence": 0.5, "verification": ["test_pass", "test_pass", "rumor"]},
        now=now,
    )
    assert duplicated == pytest.approx(0.75)


def test_memory_trust_score_decays_by_half_life() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    metadata = {
        "confidence": 1.0,
        "decay_half_life_days": 10.0,
        "created_at_utc": (now - timedelta(days=10)).isoformat(),
    }
    assert memory_trust_score(metadata=metadata, now=now) == pytest.approx(0.5)

    metadata["created_at_utc"] = (now - timedelta(days=30)).isoformat()
    assert memory_trust_score(metadata=metadata, now=now) == pytest.approx(0.125)


def test_memory_trust_score_treats_missing_or_future_timestamps_as_neutral() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    base = {"confidence": 0.8, "decay_half_life_days": 5.0}
    assert memory_trust_score(metadata=base, now=now) == pytest.approx(0.8)
    assert memory_trust_score(
        metadata={**base, "created_at_utc": "not-a-date"}, now=now
    ) == pytest.approx(0.8)
    assert memory_trust_score(
        metadata={**base, "created_at_utc": (now + timedelta(days=2)).isoformat()}, now=now
    ) == pytest.approx(0.8)
    assert memory_trust_score(
        metadata={**base, "created_at_utc": datetime(2026, 5, 1)}, now=now
    ) == pytest.approx(0.8 * 0.5 ** (30 / 5))


def test_memory_trust_score_ignores_invalid_half_life() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    created = (now - timedelta(days=10)).isoformat()
    for half_life in (0, -5.0, "ten", None, True, float("inf"), 10**400):
        assert memory_trust_score(
            metadata={
                "confidence": 0.6,
                "decay_half_life_days": half_life,
                "created_at_utc": created,
            },
            now=now,
        ) == pytest.approx(0.6)


def test_memory_trust_score_does_not_raise_on_malformed_metadata() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    assert memory_trust_score(
        metadata={"confidence": 0.5, "verification": "test_pass"}, now=now
    ) == pytest.approx(0.5)
    assert (
        memory_trust_score(
            metadata={"confidence": [0.5], "verification": [1, "human_review"]}, now=now
        )
        is None
    )
    assert memory_trust_score(
        metadata={"confidence": 0.5, "verification": ["human_review", 7, None]}, now=now
    ) == pytest.approx(0.75)
    # A stored confidence too large for a float is unscored, not an exception.
    assert memory_trust_score(metadata={"confidence": 10**400}, now=now) is None


def test_trust_metadata_for_update_leaves_a_legacy_memory_unscored() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    assert trust_metadata_for_update(previous={"source_agent": "codex"}, args={}, now=now) == {}
    # A previous verification without a confidence is still an unscored memory.
    assert (
        trust_metadata_for_update(
            previous={"verification": ["test_pass"]}, args={"reason": "x"}, now=now
        )
        == {}
    )


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"decay_half_life_days": 7}, {"decay_half_life_days": 7.0}),
        ({"verification": []}, {"verification": []}),
        ({"verification": ["test_pass"]}, {"verification": ["test_pass"]}),
    ],
)
def test_trust_metadata_for_update_keeps_an_unscored_memory_unscored_without_confidence(
    args: dict[str, object], expected: dict[str, object]
) -> None:
    # No confidence before and none given: store the fields like memory_save
    # would, but never invent a confidence 0 that a positive min_trust would hide.
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    trust = trust_metadata_for_update(previous={"source_agent": "codex"}, args=args, now=now)
    assert trust == expected
    assert memory_trust_score(metadata=trust, now=now) is None


def test_trust_metadata_for_update_scores_an_unscored_memory_given_confidence() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    assert trust_metadata_for_update(previous={}, args={"confidence": 0.7}, now=now) == {
        "confidence": 0.7,
        "verification": [],
        "trust_asserted_at_utc": now.isoformat(),
    }


def test_trust_metadata_for_update_resets_an_inherited_trust() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    previous = {
        "confidence": 0.9,
        "verification": ["test_pass"],
        "decay_half_life_days": 10.0,
    }
    assert trust_metadata_for_update(previous=previous, args={}, now=now) == {
        "confidence": 0.0,
        "verification": [],
        "trust_asserted_at_utc": now.isoformat(),
    }


def test_trust_metadata_for_update_reconfirms_with_given_fields() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    args = {"confidence": 0.6, "verification": ["human_review"]}
    assert trust_metadata_for_update(previous={"confidence": 0.9}, args=args, now=now) == {
        "confidence": 0.6,
        "verification": ["human_review"],
        "trust_asserted_at_utc": now.isoformat(),
    }


def test_trust_metadata_for_update_only_includes_a_given_half_life() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    previous = {"confidence": 0.9, "decay_half_life_days": 10.0}
    without = trust_metadata_for_update(previous=previous, args={"confidence": 0.5}, now=now)
    assert "decay_half_life_days" not in without
    with_half_life = trust_metadata_for_update(
        previous=previous, args={"confidence": 0.5, "decay_half_life_days": 3}, now=now
    )
    assert with_half_life["decay_half_life_days"] == 3.0


@pytest.mark.parametrize(
    "args",
    [{"confidence": 1.5}, {"decay_half_life_days": 0}, {"verification": ["guess"]}],
)
def test_trust_metadata_for_update_rejects_invalid_args(args: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        trust_metadata_for_update(
            previous={"confidence": 0.5},
            args=args,
            now=datetime(2026, 5, 31, tzinfo=_UTC),
        )


def test_memory_trust_score_decays_from_the_trust_assertion() -> None:
    now = datetime(2026, 5, 31, tzinfo=_UTC)
    metadata = {
        "confidence": 1.0,
        "verification": ["test_pass"],
        "decay_half_life_days": 10.0,
        "created_at_utc": (now - timedelta(days=400)).isoformat(),
        "trust_asserted_at_utc": (now - timedelta(days=10)).isoformat(),
    }
    # Reconfirmed 10 days ago: one half-life, not the 40 the creation date implies.
    assert memory_trust_score(metadata=metadata, now=now) == pytest.approx(0.5)

    # An unparseable assertion timestamp falls back to the creation date.
    metadata["trust_asserted_at_utc"] = "not-a-date"
    assert memory_trust_score(metadata=metadata, now=now) == pytest.approx(0.5**40)


@pytest.mark.parametrize("confidence", [None, "high", True, float("nan")])
def test_update_of_a_memory_with_unusable_confidence_stays_unscored(confidence: object) -> None:
    # Search treats these as unscored, so an edit must not reset them to 0.
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    assert trust_metadata_for_update(previous={"confidence": confidence}, args={}, now=now) == {}


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 10**400])
def test_trust_metadata_from_args_rejects_non_finite_half_life(value: object) -> None:
    """A duration the ranker would ignore must never be accepted for storage."""
    with pytest.raises(ValueError, match="decay_half_life_days"):
        trust_metadata_from_args({"decay_half_life_days": value})
