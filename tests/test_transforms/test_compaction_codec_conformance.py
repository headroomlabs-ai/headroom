"""Python side of the csv-schema codec conformance fixtures.

``tests/parity/fixtures/compaction_codec/cases.json`` records, for renders
from every producer and hand-written adversarial texts, what the Rust
decoder returns. The public Python decoder must return exactly the same,
``None`` included (``crates/headroom-core/tests/compaction_codec_conformance.rs``
holds Rust to the same file).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from headroom.transforms.compaction_codec import expand_compacted, same_json

CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).parents[1] / "parity/fixtures/compaction_codec/cases.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_python_decoder_matches_the_recorded_rust_answer(case: dict[str, Any]) -> None:
    decoded = expand_compacted(case["render"])
    if case["expected"] is None:
        assert decoded is None
    else:
        assert decoded is not None
        assert same_json(decoded, json.loads(case["expected"]))
    if case.get("lossless") and case["input"] is not None:
        assert decoded is not None
        assert same_json(decoded, json.loads(case["input"]))
