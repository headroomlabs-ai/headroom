"""Decoders released before the csv-schema grammar must not misread new renders.

An older ``expand_compacted`` treats an unknown column type as ``string``, so
a new ``table`` column would come back as its nested render text: a wrong
value. New renders that need the new grammar are written so the old decoder
returns ``None``; every other render decodes the same in both.

The old decoder is loaded from git history (``557de2dfb``, the last commit
before the grammar); the test skips when that commit is not available, e.g.
in a shallow clone.
"""

from __future__ import annotations

import json
import subprocess
import types
from pathlib import Path
from typing import Any

import pytest

from headroom.transforms.smart_crusher import SmartCrusher

OLD_COMMIT = "557de2dfb"
REPO = Path(__file__).parents[2]
CASES = json.loads(
    (REPO / "tests/parity/fixtures/compaction_codec/cases.json").read_text(encoding="utf-8")
)
PRODUCERS = ("render/", "crusher/", "walker/", "factor_values/")


@pytest.fixture(scope="module")
def old_codec() -> types.ModuleType:
    try:
        source = subprocess.run(
            ["git", "show", f"{OLD_COMMIT}:headroom/transforms/compaction_codec.py"],
            cwd=REPO,
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {OLD_COMMIT} is not in this checkout")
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
