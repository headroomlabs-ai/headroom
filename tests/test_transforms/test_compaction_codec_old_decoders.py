"""Decoders released before the csv-schema grammar must not misread new renders.

An older ``expand_compacted`` treats an unknown column type as ``string``, so
a new ``table`` column would come back as its nested render text: a wrong
value. New renders that need the new grammar are written so the old decoder
returns ``None``; every other render decodes the same in both.

The old decoder is ``headroom/transforms/compaction_codec.py`` as of
``557de2dfb``, the last commit before the grammar, kept verbatim as a fixture
(``old_decoder_557de2dfb.py.txt``) so the test runs in shallow checkouts too.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

from headroom.transforms.smart_crusher import SmartCrusher

FIXTURES = Path(__file__).parents[1] / "parity/fixtures/compaction_codec"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
PRODUCERS = ("render/", "crusher/", "walker/", "factor_values/")


@pytest.fixture(scope="module")
def old_codec() -> types.ModuleType:
    source = (FIXTURES / "old_decoder_557de2dfb.py.txt").read_text(encoding="utf-8")
    module = types.ModuleType("old_compaction_codec")
    exec(compile(source, "old_compaction_codec.py", "exec"), module.__dict__)  # noqa: S102
    return module


def test_old_decoder_rejects_renders_with_table_columns(old_codec: Any) -> None:
    records = [{"id": i, "rec": [{"x": j, "y": f"v{j}"} for j in range(3)]} for i in range(30)]
    block = SmartCrusher().crush_array_json(json.dumps(records)).get("compacted") or ""
    assert block, "expected the table to compact"
    assert old_codec.expand_compacted(block) is None


@pytest.mark.parametrize(
    "case",
    # Renders a producer can ship: the new decoders read them as a value.
    [c for c in CASES if c["name"].startswith(PRODUCERS) and c["expected"] is not None],
    ids=lambda c: c["name"],
)
def test_old_decoder_never_misreads_a_new_render(old_codec: Any, case: dict[str, Any]) -> None:
    # The old decoder compares objects as maps, so `==` is its notion of equal.
    old = old_codec.expand_compacted(case["render"])
    assert old is None or old == json.loads(case["expected"])
