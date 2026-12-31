"""Regression tests for the reported csv-schema decoder blockers.

Each test pins one way the public decoder used to return a value that was not
the original array. The contract is: an exact value (type-strict, key order
included) or ``None``, never anything else.
"""

from __future__ import annotations

import json
from typing import Any

from headroom.transforms.compaction_codec import expand_compacted
from headroom.transforms.smart_crusher import SmartCrusher


def _crush(records: list[dict[str, Any]]) -> str:
    return SmartCrusher().crush_array_json(json.dumps(records)).get("compacted") or ""


def _same(a: Any, b: Any) -> bool:
    """Type-strict, order-sensitive JSON equality (``1``, ``1.0`` and
    ``True`` are three different values)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return repr(a) == repr(b)
    return bool(a == b)


def _exact_or_none(text: str, original: list[dict[str, Any]]) -> None:
    decoded = expand_compacted(text)
    assert decoded is None or _same(decoded, original), (text, decoded)


INJECTED = "hello\n__key:payload\n[1]{bogus:string}\nbye"


def test_blocker1_multiline_cell_cannot_forge_a_bucket() -> None:
    items: list[dict[str, Any]] = [
        {"kind": "a", "id": i, "note": INJECTED if i == 3 else f"n{i}"} for i in range(20)
    ] + [{"kind": "b", "id": i, "beta": f"b{i}", "gamma": i} for i in range(20, 40)]
    _exact_or_none(_crush(items), items)
    # The same attack written by hand in the bucket form the old decoder read.
    forged = (
        "__buckets:kind\n__key:a\n[1]{kind:string,note:string}\n"
        'a,"hello\n__key:payload\n[1]{bogus:string}\nbye"\n'
    )
    assert expand_compacted(forged) != [
        {"kind": "a", "note": "hello"},
        {"bogus": 'bye"'},
    ]
    assert expand_compacted(forged) is None or _same(
        expand_compacted(forged), [{"kind": "a", "note": INJECTED}]
    )


def test_blocker1_unterminated_quote_is_rejected() -> None:
    assert expand_compacted('[1]{note:string}\n"never closed\n') is None


def test_blocker2_outer_dropped_summary_returns_none() -> None:
    text = "__buckets:kind __dropped:3\n__key:a\n[1]{kind:string}\na\n"
    assert expand_compacted(text) is None


def test_blocker3_literal_envelope_object_is_not_replaced() -> None:
    envelope = {
        "_compaction": "table",
        "_schema": [{"name": "x"}],
        "_rows": [[1]],
        "label": "raw",
    }
    cell = json.dumps(envelope, separators=(",", ":")).replace('"', '""')
    text = f'[1]{{v:json}}\n"{cell}"\n'
    decoded = expand_compacted(text)
    assert decoded is None or _same(decoded, [{"v": envelope}])
    items = [{"id": i, "v": envelope} for i in range(30)]
    _exact_or_none(_crush(items), items)


def test_blocker4_document_walker_keeps_interleaved_order() -> None:
    items: list[dict[str, Any]] = []
    for i in range(12):
        items.append({"kind": "a", "id": i, "alpha": i})
        items.append({"kind": "b", "id": i, "beta": f"b{i}", "gamma": i})
    out = json.loads(SmartCrusher().compact_document_json(json.dumps({"rows": items})))
    rows = out["rows"]
    if isinstance(rows, str):
        _exact_or_none(rows, items)
    else:
        assert _same(rows, items)


def test_blocker5_marker_in_a_bucket_key_line_returns_none() -> None:
    text = "__buckets:kind\n__key:<<ccr:abc123def456,string,2KB>>\n[1]{kind:string}\na\n"
    assert expand_compacted(text) is None


def test_typed_cells_never_coerce() -> None:
    assert expand_compacted("[1]{ok:bool}\nyes\n") is None
    assert expand_compacted("[1]{n:int}\n1_000\n") is None
    assert expand_compacted("[1]{n:int}\n 1\n") is None
