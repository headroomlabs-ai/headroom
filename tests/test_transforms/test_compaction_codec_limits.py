"""Resource and agreement limits of the csv-schema decoder.

Each test pins a way untrusted text (``compress()`` agent mode decodes any
densified-looking string) could make the decoder slow, huge, or disagree
with the Rust decoder.
"""

from __future__ import annotations

import json
import time

from headroom.transforms.compaction_codec import (
    MAX_PATH_SEGMENTS,
    expand_compacted,
    factor_values,
)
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


SERDE_NUMBER = '{""$serde_json::private::Number"":""1""}'


def test_serde_private_keys_are_rejected() -> None:
    # serde_json (arbitrary_precision) reads these objects as a number or raw
    # value, Python as an object: the two decoders cannot agree on them.
    assert expand_compacted(f'[1]{{v:json}}\n"{SERDE_NUMBER}"\n') is None
    raw = '{""$serde_json::private::RawValue"":""[1]""}'
    assert expand_compacted(f'[1]{{v:json}}\n"{raw}"\n') is None
    escaped = SERDE_NUMBER.replace("$", "\\u0024")
    assert expand_compacted(f'[1]{{v:json}}\n"{escaped}"\n') is None


def test_input_with_serde_private_keys_is_not_labelled_lossless() -> None:
    # Parsing collapses such an object into a number, so a render of the
    # parsed value would "decode exactly" to something that is not the input.
    records = [{"id": i, "v": {"$serde_json::private::Number": "1"}} for i in range(40)]
    result = SmartCrusher().crush_array_json(json.dumps(records))
    assert not (result.get("strategy_info") or "").startswith("lossless:")


def test_decoded_output_is_bounded_by_the_text() -> None:
    # A long column name assigned on every row decodes to far more than the
    # text; past a fixed multiple of the text the decoder gives up.
    name = "k" * 20_000
    text = f"[5000]{{{name}:string}}\n" + "x\n" * 5000
    start = time.perf_counter()
    assert expand_compacted(text) is None
    assert time.perf_counter() - start < 2.0


def test_legacy_empty_path_segment_artifacts_still_decode() -> None:
    # Older SmartCrusher releases emitted ``:int`` / ``meta.:int``; the
    # decoder still reads them and charges every allocated object.
    assert expand_compacted("[40]{:int}\n" + "1\n" * 40) == [{"": 1}] * 40
    assert expand_compacted("[40]{meta.:int}\n" + "1\n" * 40) == [{"meta": {"": 1}}] * 40
    assert expand_compacted("[1]{a..b:string}\nx\n") == [{"a": {"": {"b": "x"}}}]


def test_deep_empty_segment_table_is_charged_per_allocated_object() -> None:
    # 40 short rows with 64 empty segments each still charge 5 * (1 + 64)
    # per cell, overflowing the 64x output budget.
    name = "." * (MAX_PATH_SEGMENTS - 1)
    text = f"[40]{{{name}:int}}\n" + "1\n" * 40
    assert expand_compacted(text) is None


def test_deep_path_cells_are_charged_per_allocated_object() -> None:
    # A 64-segment name is legal (see the parity fixtures) and each present
    # cell allocates 64 nested objects. Charging only path characters let
    # these 50 short rows stay under the 64x cap; charging the allocated
    # objects rejects the render. Mirrors the Rust decoder's test.
    name = ".".join(["a"] * MAX_PATH_SEGMENTS)
    text = f"[50]{{{name}:string}}\n" + '""\n' * 50
    assert expand_compacted(text) is None


def test_header_and_legend_lines_hold_no_cr() -> None:
    assert expand_compacted('[1]{p:string} __dict:1\n@p=["x"]\r\n0\n') is None
    assert expand_compacted("[1]{a\rb:int}\n1\n") is None


def test_the_size_limit_applies_to_a_wrapped_render_in_bytes(monkeypatch) -> None:
    # Like Rust, the wrapper itself must fit in MAX_TEXT_BYTES bytes, not
    # just its unwrapped render (or its character count).
    from headroom.transforms import compaction_codec

    render = "[2]{s:string}\n" + "é" * 50 + "\né\n"
    wrapped = json.dumps(render, ensure_ascii=False)
    inner_bytes = len(render.encode("utf-8"))
    assert len(wrapped) <= inner_bytes < len(wrapped.encode("utf-8"))
    monkeypatch.setattr(compaction_codec, "MAX_TEXT_BYTES", inner_bytes)
    assert expand_compacted(render) is not None
    assert expand_compacted(wrapped) is None
