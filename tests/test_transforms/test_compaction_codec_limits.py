"""Resource and agreement limits of the csv-schema decoder.

Each test pins a way untrusted text (``compress()`` agent mode decodes any
densified-looking string) could make the decoder slow, huge, or disagree
with the Rust decoder.
"""

from __future__ import annotations

import json
import time

from headroom.transforms.compaction_codec import expand_compacted, factor_values
from headroom.transforms.smart_crusher import SmartCrusher


def test_a_legend_line_of_equals_signs_is_linear() -> None:
    text = "[0]{a:string} __dict:1\n@" + "=" * 200_000 + "\n"
    start = time.perf_counter()
    assert expand_compacted(text) is None
    assert time.perf_counter() - start < 1.0


def test_no_legend_for_a_column_whose_name_holds_an_equals_sign() -> None:
    # A legend line splits at its first `=`, so such a column cannot have one.
    records = [{"a=b": f"src/long/path/m{i % 3}.py", "line": i} for i in range(40)]
    block = SmartCrusher().crush_array_json(json.dumps(records)).get("compacted") or ""
    assert block, "expected the table to compact"
    factored = factor_values(block)
    assert "@a=b=" not in factored
    assert expand_compacted(factored) == records
