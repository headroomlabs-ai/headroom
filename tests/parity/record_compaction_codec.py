"""Record the csv-schema codec conformance fixtures.

One source of truth for both decoders: every case is ``(input, render,
expected)``, where ``expected`` is what the **Rust** decoder returns for
``render`` (JSON text with number tokens as serde_json holds them, or
``null``). ``crates/headroom-core/tests/compaction_codec_conformance.rs`` and
``tests/test_transforms/test_compaction_codec_conformance.py`` both decode
every ``render`` and must reproduce ``expected`` exactly, ``null`` included.

Cases come from every producer of csv-schema text, over synthetic adversarial
inputs (no real data):

- ``render``: the default compaction + formatter (``_core._compaction_render``)
- ``crusher``: ``SmartCrusher.crush_array_json`` with the savings gate off
- ``walker``: ``SmartCrusher.compact_document_json`` on ``{"v": <input>}``
- ``factor_values``: Python value factoring of the ``render`` output
- ``handwritten``: malformed and adversarial texts, including each reported
  decoder blocker
- ``legacy``: renders the pre-grammar code (557de2dfb) labelled lossless;
  each must now decode to the same value or to ``null``. Recorded once with
  ``--legacy-out`` under that checkout and replayed from ``legacy_inputs.json``.

Run from the repo root (after ``maturin develop``):

    python tests/parity/record_compaction_codec.py
    # once, with the old checkout first on the path:
    PYTHONPATH=<old-checkout> python tests/parity/record_compaction_codec.py \\
        --legacy-out tests/parity/fixtures/compaction_codec/legacy_inputs.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).parent / "fixtures" / "compaction_codec"

TRICKY_STRINGS = [
    "",
    "null",
    "true",
    "false",
    "007",
    "1.0",
    "1e3",
    "-0",
    "NaN",
    "[]",
    "{}",
    "[1,2]",
    '{"a":1}',
    '"q"',
    "a,b",
    'say "hi"',
    " lead",
    "trail ",
    " ",
    "\t",
    "cr\rhere",
    "lf\nhere",
    "crlf\r\nhere",
    "nul\x00here",
    "emoji 😀 ünïcödé",
    "x" * 3000,
    "hello\n__key:payload\n[1]{bogus:string}\nbye",
    "[1]{a:int}\n1\n",
    "__buckets:kind",
    '@k=["x"]',
]

TRICKY_KEYS = ["", ".", "a.b", ":", "a:int", ",", "{}", "[]", '"', "x\ny", "ü", "__key:", "@"]

# Raw JSON texts: number tokens Python's json would normalize.
RAW_INPUTS = {
    "number_tokens": '[{"n":1},{"n":1.0},{"n":1e3},{"n":1E3},{"n":-0},{"n":-0.0},'
    '{"n":9007199254740993},{"n":18446744073709551616},{"n":1e400},{"n":0.1e1},'
    '{"n":123456789012345678901234567890.5}]',
    "int_then_float": '[{"n":1},{"n":2},{"n":3.0}]',
    "bool_and_int": '[{"v":true},{"v":1},{"v":1.0},{"v":"1"},{"v":"true"}]',
    "key_order_consistent": '[{"zeta":1,"alpha":2,"mid":3},{"zeta":4,"alpha":5,"mid":6},'
    '{"zeta":7,"mid":9}]',
    "key_order_conflict": '[{"b":1,"a":2},{"a":3,"b":4},{"b":5,"a":6}]',
    "nested_key_order": '[{"m":{"y":1,"x":2},"id":1},{"m":{"y":3,"x":4},"id":2}]',
}


def _rows(n: int, f: Any) -> list[Any]:
    return [f(i) for i in range(n)]


def _mixed(i: int) -> dict[str, Any]:
    if i % 2 == 0:
        return {"kind": "a", "id": i, "alpha": i}
    return {"kind": "b", "id": i, "beta": f"b{i}", "gamma": i}


def _inputs() -> dict[str, str]:
    cases: dict[str, Any] = {
        "plain": _rows(6, lambda i: {"id": i, "name": f"n{i}", "ok": i % 2 == 0, "s": i / 4}),
        "tricky_strings_string_col": [{"id": i, "s": s} for i, s in enumerate(TRICKY_STRINGS)],
        "tricky_strings_json_col": [
            {"id": i, "v": s if i % 2 else [i]} for i, s in enumerate(TRICKY_STRINGS)
        ],
        "missing_null_empty_literal": [
            {"id": 0},
            {"id": 1, "x": None},
            {"id": 2, "x": ""},
            {"id": 3, "x": "null"},
            {"id": 4, "x": "v"},
        ],
        "containers_in_cells": [
            {"id": 0, "v": []},
            {"id": 1, "v": {}},
            {"id": 2, "v": [[1, [2]], {"a": [None]}]},
            {"id": 3, "v": {"_compaction": "table", "_rows": [[1]]}},
            {"id": 4, "v": [{"_compaction": "x"}]},
        ],
        # Brackets, quotes, commas and line breaks inside a bare JSON cell.
        "tricky_strings_in_containers": [
            {"id": i, "v": [s, {s: s}], "w": {"k]": [s]}, "end": i}
            for i, s in enumerate(TRICKY_STRINGS)
        ],
        "envelope_literal": _rows(
            4,
            lambda i: {
                "id": i,
                "v": {
                    "_compaction": "table",
                    "_schema": [{"name": "x"}],
                    "_rows": [[1]],
                    "label": "raw",
                },
            },
        ),
        "tricky_keys": [dict.fromkeys(TRICKY_KEYS, i) for i in range(3)],
        "dotted_key": _rows(4, lambda i: {"id": i, "a.b": i}),
        "flatten": _rows(5, lambda i: {"id": i, "meta": {"owner": f"o{i}", "n": i}}),
        "heterogeneous_rows": [
            {"a": 1},
            {"b": "x", "c": [1]},
            {"a": None, "d": {"e": 1}},
            {},
        ],
        "all_empty_objects": [{}, {}, {}],
        "single_row": [{"id": 1, "v": "only"}],
        "empty": [],
        "interleaved_buckets": _rows(12, _mixed),
        "grouped_buckets": sorted(_rows(12, _mixed), key=lambda r: r["kind"]),
        "buckets_single_row_bucket": [_mixed(i) for i in range(10)] + [{"kind": "c", "id": 99}],
        "bucket_multiline_injection": [
            dict(_mixed(i), note="hello\n__key:payload\n[1]{bogus:string}\nbye")
            if i == 2
            else _mixed(i)
            for i in range(12)
        ],
        "nested_tables": _rows(
            5, lambda n: {"n": n, "rec": _rows(3, lambda i: {"id": i, "v": f"{n}.{i}"})}
        ),
        "nested_buckets": _rows(4, lambda n: {"n": n, "rec": _rows(12, _mixed)}),
        "nested_mixed_column": [
            {"id": 0, "rec": [{"x": 1}, {"x": 2}]},
            {"id": 1, "rec": [{"x": 3}]},
            {"id": 2, "rec": None},
        ],
        "deep_tables": _deep(5),
        "stringified_json": _rows(
            3, lambda i: {"id": i, "payload": json.dumps([{"x": i}, {"x": 2}])}
        ),
        "removal_marker_in_data": _rows(3, lambda i: {"id": i, "s": f"<<ccr:abc{i},string,1B>>"}),
        "dropped_marker_in_data": _rows(3, lambda i: {"id": i, "s": f"x__dropped:{i}"}),
        "repeated_paths": _rows(
            30, lambda i: {"path": f"src/m{i % 3}.py", "line": i, "t": f"x{i}"}
        ),
    }
    out = {name: json.dumps(v, ensure_ascii=False) for name, v in cases.items()}
    out.update(RAW_INPUTS)
    return out


def _deep(levels: int) -> list[Any]:
    v: list[Any] = [{"leaf": 1}, {"leaf": 2}]
    for _ in range(levels):
        v = [{"inner": v}, {"inner": v}]
    return v


HANDWRITTEN = {
    "blocker1_forged_bucket_legacy": "__buckets:kind\n__key:a\n[1]{kind:string,note:string}\n"
    'a,"hello\n__key:payload\n[1]{bogus:string}\nbye"\n',
    "blocker1_forged_bucket_ordered": "__buckets:kind\n__order:0,1\n__key:a\n"
    '[1]{kind:string,note:string}\na,"hello\n__key:payload\n[1]{bogus:string}\nbye"\n',
    "blocker1_multiline_cell_ok": '[1]{kind:string,note:string}\na,"hello\n__key:payload\nbye"\n',
    "blocker1_unterminated_quote": '[1]{note:string}\n"never closed\n',
    "blocker2_outer_dropped": "__buckets:kind __dropped:3\n__key:a\n[1]{kind:string}\na\n",
    "blocker2_table_dropped": "[1]{a:int} __dropped:4\n1\n",
    "blocker3_envelope_in_json_cell": "[1]{v:json}\n"
    '"{""_compaction"":""table"",""_schema"":[{""name"":""x""}],""_rows"":[[1]],""label"":""raw""}"\n',
    "blocker3_envelope_one_level_down": '[1]{v:json}\n"[{""_compaction"":""table""}]"\n',
    "blocker4_legacy_buckets_no_order": "__buckets:kind\n__key:a\n[2]{kind:string,id:int}\n"
    "a,0\na,2\n__key:b\n[2]{kind:string,id:int}\nb,1\nb,3\n",
    "blocker4_ordered_buckets": "__buckets:kind\n__order:0,1,0,1\n__key:a\n"
    "[2]{kind:string,id:int}\na,0\na,2\n__key:b\n[2]{kind:string,id:int}\nb,1\nb,3\n",
    "blocker5_marker_in_key_line": "__buckets:kind\n__order:0\n__key:<<ccr:abc123def456,string,2KB>>\n"
    "[1]{kind:string}\na\n",
    "marker_in_quoted_cell": '[1]{s:string}\n"<<ccr:abc,string,1B>>"\n',
    "retrieve_more_marker": "[1]{s:string}\nRetrieve more: hash=abc\n",
    "crlf_rows": "[2]{a:string}\nx\r\ny\r\n",
    "crlf_inside_quotes": '[1]{a:string}\n"x\r\ny"\n',
    "trailing_blank_line": "[1]{a:string}\nx\n\n",
    "missing_final_lf": "[1]{a:string}\nx",
    "leading_space": " [1]{a:string}\nx\n",
    "too_few_rows": "[2]{a:string}\nx\n",
    "too_many_cells": "[1]{a:string}\nx,y\n",
    "too_few_cells": "[1]{a:string,b:string}\nx\n",
    "zero_columns": "[2]{}\n\n\n",
    "zero_rows": "[0]{a:int}\n",
    "bare_quote_inside": '[1]{a:string}\na"b\n',
    "bool_yes": "[1]{a:bool}\nyes\n",
    "bool_quoted": '[1]{a:bool}\n"true"\n',
    "int_underscore": "[1]{a:int}\n1_000\n",
    "int_plus": "[1]{a:int}\n+1\n",
    "int_leading_zero": "[1]{a:int}\n01\n",
    "int_space": "[1]{a:int}\n 1\n",
    "int_unicode_digit": "[1]{a:int}\n\u0661\n",
    "int_quoted": '[1]{a:int}\n"1"\n',
    "float_in_int_col": "[1]{a:int}\n1.5\n",
    "number_641_digits": "[1]{a:int}\n" + "1" * 641 + "\n",
    "number_640_digits": "[1]{a:int}\n" + "1" * 640 + "\n",
    "json_long_number": '[1]{a:json}\n"[' + "1" * 641 + ']"\n',
    "json_bare_unmarked": '[1]{a:json,b:int}\n["x","y"],2\n',
    "json_bare_list": '[1+]{a:json,b:int}\n["x,]\\"","y"],2\n',
    "json_bare_object_last": '[1+]{b:int,a:json}\n2,{"k":{"n":[1,2]}}\n',
    "json_bare_envelope": '[1+]{v:json}\n{"_compaction":"table"}\n',
    "json_bare_unclosed": "[1+]{a:json,b:int}\n[1,2\n",
    "json_bare_unterminated_string": '[1+]{a:json}\n["x]\n',
    "json_bare_line_break": '[1+]{a:json}\n["x\ny"]\n',
    "json_bare_cr": '[1+]{a:json}\n["x\ry"]\n',
    "json_bare_wrong_bracket": "[1+]{a:json}\n[1}\n",
    "json_bare_text_after": "[1+]{a:json}\n[1]x\n",
    "json_bare_in_string_column": '[1+]{a:string}\n["x"]\n',
    "json_nan": "[1]{a:json}\nNaN\n",
    "json_lone_surrogate": '[1]{a:json}\n"""\\ud800"""\n',
    "json_surrogate_pair": '[1]{a:json}\n"""\\ud83d\\ude00"""\n',
    "json_depth_127": '[1]{a:json}\n"' + "[" * 127 + "]" * 127 + '"\n',
    "json_depth_128": '[1]{a:json}\n"' + "[" * 128 + "]" * 128 + '"\n',
    "json_duplicate_keys": '[1]{a:json}\n"{""k"":1,""k"":2}"\n',
    "json_bare_text": "[1]{a:json}\nhello world\n",
    "null_col": "[2]{a:null?}\nnull\n\n",
    "null_col_value": "[1]{a:null}\nx\n",
    "unknown_type": "[1]{a:wat}\nx\n",
    "decl_without_type": "[1]{a}\nx\n",
    "row_count_leading_zero": "[01]{a:int}\n1\n",
    "duplicate_column": "[1]{a:int,a:int}\n1,2\n",
    "path_conflict": "[1]{a:int,a.b:int}\n1,2\n",
    "path_conflict_reverse": "[1]{a.b:int,a:int}\n1,2\n",
    "path_65_segments": "[1]{" + ".".join(["a"] * 65) + ":int}\n1\n",
    "path_64_segments": "[1]{" + ".".join(["a"] * 64) + ":int}\n1\n",
    "path_empty_segment": "[1]{a..b:string}\nx\n",
    "path_empty_column": "[40]{:int}\n" + "1\n" * 40,
    "path_empty_trailing_segment": "[40]{meta.:int}\n" + "1\n" * 40,
    "path_empty_segments_deep_bounded": "[40]{" + "." * 63 + ":int}\n" + "1\n" * 40,
    "path_64_segments_charge": "[50]{" + ".".join(["a"] * 64) + ":string}\n" + '""\n' * 50,
    "path_64_segments_legend_charge": "[80]{"
    + ".".join(["a"] * 64)
    + ":string} __dict:1\n@"
    + ".".join(["a"] * 64)
    + '=[""]\n'
    + "0\n" * 80,
    "brace_in_name": "[1]{a}b:int}\n1\n",
    "dict_ok": '[3]{p:string?} __dict:1\n@p=["x","y,z"]\n0\n1\nnull\n',
    "dict_quoted_literal": '[2]{p:string} __dict:1\n@p=["x"]\n0\n"7"\n',
    "dict_negative": '[1]{p:string} __dict:1\n@p=["x"]\n-1\n',
    "dict_out_of_range": '[1]{p:string} __dict:1\n@p=["x"]\n1\n',
    "dict_non_string_legend": "[1]{p:string} __dict:1\n@p=[1]\n0\n",
    "dict_wrong_column": '[1]{p:string} __dict:1\n@q=["x"]\n0\n',
    "dict_int_column": '[1]{p:int} __dict:1\n@p=["x"]\n0\n',
    "dict_zero": "[1]{p:string} __dict:0\nx\n",
    "dict_twice": '[1]{p:string} __dict:2\n@p=["x"]\n@p=["y"]\n0\n',
    "dict_ambiguous_names": '[1]{a:string,a=b:string} __dict:1\n@a=b=["x"]\n0,1\n',
    "table_cell": '[1+]{t:table}\n"[2]{x:int}\n1\n2\n"\n',
    "table_cell_unmarked": '[1]{t:table}\n"[2]{x:int}\n1\n2\n"\n',
    "mark_without_table": "[1+]{x:int}\n1\n",
    "json_string_wrapped": json.dumps("[1]{x:int}\n7\n"),
    # A json cell's number is measured as serde_json writes it (`e1` -> `e+1`).
    "json_number_unsigned_exponent_641": '[1]{v:json}\n"[0.' + "1" * 636 + 'e1]"\n',
    "json_number_unsigned_exponent_640": '[1]{v:json}\n"[0.' + "1" * 635 + 'e1]"\n',
    "legend_line_cr": '[1]{p:string} __dict:1\n@p=["x"]\r\n0\n',
    "header_name_cr": "[1]{a\rb:int}\n1\n",
    "json_string_wrapped_twice": json.dumps(json.dumps("[1]{x:int}\n7\n")),
    "json_string_wrapped_escaped_marker": '"[1]{x:string}\\n\\u003c<ccr:abc>>\\n"',
    "table_cell_bare": "[1+]{t:table}\nx\n",
    "table_cell_trailing": '[1+]{t:table}\n"[1]{x:int}\n1\nextra"\n',
    "table_cell_depth_4": '[1+]{t:table}\n"[1+]{t:table}\n""[1+]{t:table}\n""""[1+]{t:table}\n'
    '""""""""[1]{x:int}\n1\n""""""""\n""""\n""\n"\n',
    "table_cell_depth_3": '[1+]{t:table}\n"[1+]{t:table}\n""[1+]{t:table}\n""""[1]{x:int}\n1\n""""\n""\n"\n',
    "order_unused_bucket": "__buckets:k\n__order:1\n__key:a\n[1]{k:string}\na\n__key:b\n[1]{k:string}\nb\n",
    "order_count_mismatch": "__buckets:k\n__order:0*2\n__key:a\n[1]{k:string}\na\n",
    "order_zero_count": "__buckets:k\n__order:0*0\n__key:a\n[0]{k:string}\n",
    "order_huge": "__buckets:k\n__order:0*999999999999\n__key:a\n[1]{k:string}\na\n",
    "order_huge_index": "__buckets:k\n__order:999999999999999999\n__key:a\n[1]{k:string}\na\n",
    "order_index_past_rows": "__buckets:k\n__order:0,5\n__key:a\n[1]{k:string}\na\n",
    "json_long_number_invalid": '[1]{a:json}\n"[' + "1" * 641 + ',"\n',
    "json_long_number_too_deep": '[1]{a:json}\n"' + "[" * 130 + "1" * 641 + "]" * 130 + '"\n',
    "json_long_number_surrogate": '[1]{a:json}\n"[""\\ud800"",' + "1" * 641 + ']"\n',
    "dict_long_number_invalid_legend": "[1]{p:string} __dict:1\n@p=[" + "1" * 641 + ",\n0\n",
    "duplicate_column_zero_rows": "[0]{a:string,a:string}\n",
    "ccr_cell_across_lines": "[1]{s:string}\n<<ccr:ab,x,y\nfoo>>\n",
    "order_runs": "__buckets:k\n__order:0*2,1,0\n__key:a\n[3]{k:string,i:int}\na,0\na,1\na,3\n"
    "__key:b\n[1]{k:string,i:int}\nb,2\n",
    "quoted_discriminator": '__buckets:"a,b"\n__order:0\n__key:"x\ny"\n[1]{k:string}\nv\n',
    "buckets_trailing": "__buckets:k\n__order:0\n__key:a\n[1]{k:string}\na\nextra\n",
    # A repeated key's earlier value is checked too: serde_json reads it.
    "json_overwritten_private_key": '[1]{v:json}\n"{""a"":{""\\u0024serde_json::private::Number""'
    ':""1""},""a"":2}"\n',
    "json_overwritten_long_number": '[1]{v:json}\n"{""a"":' + "1" * 641 + ',""a"":2}"\n',
    "json_overwritten_surrogate": '[1]{v:json}\n"{""a"":""\\ud800"",""a"":2}"\n',
    "json_overwritten_too_deep": '[1]{v:json}\n"{""a"":' + "[" * 127 + "]" * 127 + ',""a"":2}"\n',
}


def _tiled(text: str, times: int = 8) -> str:
    """The input array repeated ``times`` times, so it clears the crusher's
    small-array passthrough (number tokens stay as written)."""
    inner = text.strip()[1:-1].strip()
    return "[" + ",".join([inner] * times) + "]" if inner else text


def _crusher() -> Any:
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    # Savings gate off and a tiny row budget, so small arrays reach the
    # compaction stage instead of passing through.
    return SmartCrusher(SmartCrusherConfig(lossless_min_savings_ratio=0.0, max_items_after_crush=3))


def _produce(inputs: dict[str, str]) -> list[dict[str, Any]]:
    from headroom import _core
    from headroom.transforms.compaction_codec import factor_values

    crusher = _crusher()
    out = []
    for name, text in inputs.items():
        render, exact = _core._compaction_render(text)
        out.append({"name": f"render/{name}", "input": text, "render": render, "lossless": exact})
        factored = factor_values(render)
        if factored != render:
            out.append(
                {
                    "name": f"factor_values/{name}",
                    "input": text,
                    "render": factored,
                    "lossless": None,
                }
            )
        crushed = crusher.crush_array_json(_tiled(text))
        if crushed.get("compacted"):
            out.append(
                {
                    "name": f"crusher/{name}",
                    "input": _tiled(text),
                    "render": crushed["compacted"],
                    "lossless": crushed["strategy_info"].startswith("lossless:"),
                }
            )
        walked = json.loads(crusher.compact_document_json('{"v":' + text + "}"))["v"]
        if isinstance(walked, str):
            out.append(
                {"name": f"walker/{name}", "input": None, "render": walked, "lossless": None}
            )
    for name, render in HANDWRITTEN.items():
        out.append(
            {"name": f"handwritten/{name}", "input": None, "render": render, "lossless": None}
        )
    return out


def _with_expected(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from headroom import _core

    for case in cases:
        case["expected"] = _core._compaction_decode(case["render"])
    return cases


def _record_legacy(path: Path) -> None:
    """Under the old checkout: the renders it labelled lossless."""
    crusher = _crusher()
    out = []
    for name, text in _inputs().items():
        crushed = crusher.crush_array_json(_tiled(text))
        if crushed.get("compacted") and crushed["strategy_info"].startswith("lossless:"):
            out.append(
                {"name": f"legacy/{name}", "input": _tiled(text), "render": crushed["compacted"]}
            )
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--legacy-out", type=Path, help="record legacy renders here and stop")
    args = parser.parse_args()
    if args.legacy_out:
        _record_legacy(args.legacy_out)
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = _with_expected(_produce(_inputs()))
    legacy_inputs = OUT_DIR / "legacy_inputs.json"
    if legacy_inputs.exists():
        legacy = json.loads(legacy_inputs.read_text(encoding="utf-8"))
        for case in legacy:
            case["lossless"] = None
        cases += _with_expected(legacy)
    (OUT_DIR / "cases.json").write_text(
        json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("wrote %d cases to %s", len(cases), OUT_DIR / "cases.json")


if __name__ == "__main__":
    main()
