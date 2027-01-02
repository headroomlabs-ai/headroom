import json

import pytest

from headroom.tokenizers import get_tokenizer
from headroom.transforms.compression_units import CompressionUnit, compress_unit_with_router
from headroom.transforms.content_router import ContentRouter
from headroom.transforms.exec_envelope import unwrap_exec_envelope

DIFF = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,60 +1,60 @@\n" + "\n".join(
    f'-    print("old {n}")\n+    print("new {n}")' for n in range(60)
)
FIELDS = {"chunk_id": "a1", "wall_time_seconds": 0.01, "exit_code": 1}


def _sent(text: str) -> str:
    unit = CompressionUnit(
        text=text,
        provider="openai",
        endpoint="responses",
        role="tool",
        item_type="custom_tool_call_output",
    )
    return compress_unit_with_router(
        unit, router=ContentRouter(), tokenizer=get_tokenizer("gpt-4o")
    ).compressed


def test_the_model_gets_the_output_and_not_a_pointer_to_it():
    envelope = json.dumps({**FIELDS, "output": DIFF})

    sent = _sent(envelope)

    fields, _, output = sent.partition("\noutput:\n")
    assert json.loads(fields) == FIELDS
    assert output == _sent(DIFF)
    assert 'print("new 59")' in output and "<<ccr:" not in output
    assert len(sent) < len(envelope)


@pytest.mark.parametrize(
    "text",
    [
        DIFF,
        json.dumps({"chunk_id": 3, "output": DIFF}),
        json.dumps({**FIELDS, "output": DIFF, "rows": []}),
        json.dumps({**FIELDS, "output": [DIFF]}),
        json.dumps({**FIELDS, "output": DIFF})[:-9],
        json.dumps([{**FIELDS, "output": DIFF}]),
    ],
    ids=["plain", "someone else's", "more fields", "list", "cut", "array"],
)
def test_other_text_is_not_an_envelope(text):
    assert unwrap_exec_envelope(text) is None
