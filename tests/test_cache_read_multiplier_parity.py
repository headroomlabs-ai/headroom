"""Python half of the cache-read multiplier parity check.

``tests/parity/fixtures/cache_read_multipliers/cases.json`` is the shared spec:
this file checks ``headroom.cache_economics`` against it and
``crates/headroom-core/src/compression_policy.rs`` checks the Rust mirror
against the same file, so a row changed on one side only fails one of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from headroom.cache_economics import _CLAUDE_CACHE_READ_MULTIPLIERS, cache_read_multiplier
from headroom.transforms.compression_policy import CACHE_READ_MULTIPLIER

FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "tests/parity/fixtures/cache_read_multipliers/cases.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["model"] or "<empty>")
def test_cases_match_fixture(case: dict) -> None:
    assert cache_read_multiplier(case["model"]) == pytest.approx(case["multiplier"])


def test_default_matches_fixture() -> None:
    assert cache_read_multiplier("gpt-5.5") == pytest.approx(FIXTURE["default"])
    assert CACHE_READ_MULTIPLIER == pytest.approx(FIXTURE["default"])


def test_table_rows_match_fixture() -> None:
    """Same rows in the same order, and every row exercised by a case."""
    assert [m for _, m in _CLAUDE_CACHE_READ_MULTIPLIERS] == pytest.approx(
        [row["multiplier"] for row in FIXTURE["rows"]]
    )
    for pattern, _ in _CLAUDE_CACHE_READ_MULTIPLIERS:
        assert any(pattern.search(c["model"].lower()) for c in FIXTURE["cases"]), pattern.pattern
