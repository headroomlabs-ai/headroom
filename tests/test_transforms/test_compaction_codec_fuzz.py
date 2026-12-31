"""Differential fuzzing: the public Python decoder against the Rust decoder.

For generated arrays rendered by the native compactor, and for random edits
of those renders, ``expand_compacted`` must give exactly the Rust decoder's
answer (``_core._compaction_decode``), ``None`` included, must never raise,
and must never return a value for text holding a removal marker.

Example counts: ``HEADROOM_CODEC_FUZZ_EXAMPLES`` (default 200 per test).
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from headroom.transforms.compaction_codec import (  # noqa: E402
    REMOVAL_MARKERS,
    expand_compacted,
    same_json,
)

_core = pytest.importorskip("headroom._core")

EXAMPLES = int(os.environ.get("HEADROOM_CODEC_FUZZ_EXAMPLES", "200"))
FUZZ = settings(
    max_examples=EXAMPLES,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

TRICKY = [
    "",
    "null",
    "true",
    "007",
    "1.0",
    "1e3",
    "-0",
    "NaN",
    "[]",
    "{}",
    '{"a":1}',
    '"q"',
    "a,b",
    'say "hi"',
    " pad ",
    "\t",
    "\r",
    "\n",
    "\r\n",
    "nul\x00",
    "😀",
    "__key:x",
    "[1]{a:int}",
    "<<ccr:abc,string,1B>>",
    "x__dropped:1",
]
KEYS = ["id", "kind", "v", "zeta", "alpha", "", "a.b", ":", ",", '"', "x\ny", "@", "a=b"]
NUMBER_TOKENS = ["0", "-0", "1.0", "-0.0", "1e3", "1E-5", "9007199254740993", "1e400"]

scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**70), max_value=2**70),
    st.floats(allow_nan=False, allow_infinity=False),
    st.sampled_from(TRICKY),
    st.text(alphabet=st.sampled_from(list(',"\n\r\t :{}[]0.-a😀')), max_size=10),
)
values = st.recursive(
    scalars,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3),
        st.dictionaries(st.sampled_from(["a", "b", "c"]), inner, max_size=3),
        st.lists(st.dictionaries(st.sampled_from(["x", "y"]), inner, min_size=1), max_size=4),
    ),
    max_leaves=12,
)


@st.composite
def arrays(draw: Any) -> str:
    """JSON text of an array of objects sharing one key order, with a
    ``kind`` discriminator so buckets appear."""
    keys = draw(st.lists(st.sampled_from(KEYS), unique=True, min_size=1, max_size=6))
    rows = []
    for _ in range(draw(st.integers(min_value=0, max_value=12))):
        row: dict[str, Any] = {}
        for k in keys:
            if k == "kind":
                row[k] = draw(st.sampled_from(["a", "b", "c"]))
            elif draw(st.booleans()):
                row[k] = draw(values)
        rows.append(row)
    text = json.dumps(rows, ensure_ascii=False)
    # Splice in number tokens Python's json would normalize.
    for token in draw(st.lists(st.sampled_from(NUMBER_TOKENS), max_size=3)):
        text = text.replace("null", token, 1)
    return text


EDIT_ALPHABET = [
    ",",
    '"',
    "\n",
    "\r",
    "[",
    "]",
    "{",
    "}",
    ":",
    ".",
    "0",
    "9",
    "?",
    "*",
    "@",
    "=",
    "__order:",
    "__key:",
    "__buckets:",
    "<<ccr:",
    "__dropped:",
    "null",
    "true",
    "table",
    " ",
]


@st.composite
def edited(draw: Any, text: str) -> str:
    chars = list(text)
    for _ in range(draw(st.integers(min_value=1, max_value=5))):
        at = draw(st.integers(min_value=0, max_value=len(chars)))
        op = draw(st.sampled_from(["insert", "delete", "replace", "truncate"]))
        piece = list(draw(st.sampled_from(EDIT_ALPHABET)))
        if op == "insert":
            chars[at:at] = piece
        elif op == "delete":
            del chars[at : at + 1]
        elif op == "replace":
            chars[at : at + 1] = piece
        else:
            del chars[at:]
    return "".join(chars)


def _agree(text: str) -> Any:
    rust = _core._compaction_decode(text)
    python = expand_compacted(text)
    if rust is None:
        assert python is None, text
    else:
        assert python is not None, text
        assert same_json(python, json.loads(rust)), text
    if any(m in text for m in REMOVAL_MARKERS):
        assert python is None, text
    return python


@FUZZ
@given(arrays())
def test_python_and_rust_agree_on_native_renders(items_text: str) -> None:
    render, exact = _core._compaction_render(items_text)
    decoded = _agree(render)
    if exact:
        assert decoded is not None
        assert same_json(decoded, json.loads(items_text))


@FUZZ
@given(st.data())
def test_python_and_rust_agree_on_edited_renders(data: Any) -> None:
    render, _ = _core._compaction_render(data.draw(arrays()))
    _agree(data.draw(edited(render)))


@FUZZ
@given(
    st.text(
        alphabet=st.sampled_from(list('[]{}0123456789:,"\n\r.?*@=_abkostrdeijnlu ')), max_size=60
    )
)
def test_python_and_rust_agree_on_arbitrary_text(text: str) -> None:
    _agree(text)
