import json

import pytest

from headroom.tokenizers import get_tokenizer
from headroom.transforms.content_router import ContentRouter

ROWS = [{"id": i, "name": f"svc-{i}", "up": i % 2 == 0, "ms": i * 7} for i in range(60)]


@pytest.mark.parametrize(
    "output",
    [
        json.dumps(ROWS, indent=2) + "% \n",
        f"users: {json.dumps(ROWS[:30])}\njobs: {json.dumps(ROWS[30:])}",
        "\n".join(f"12:00:0{n} got {json.dumps(ROWS[n * 20 : n * 20 + 20])}" for n in range(3)),
    ],
    ids=["text after it", "two labelled lists", "in log lines"],
)
def test_json_inside_other_text_reaches_the_model_as_a_table(output):
    """The exact table used to be thrown away as if it had lost rows."""
    call = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "./status"}}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": output}
    messages = [
        {"role": "user", "content": "check"},
        {"role": "assistant", "content": [call]},
        {"role": "user", "content": [result]},
    ]

    sent = ContentRouter().apply(messages, get_tokenizer("gpt-4o"))
    text = sent.messages[-1]["content"][0]["content"]

    assert len(text) < 0.7 * len(output)
    for row in ROWS:
        assert f"{row['id']},{row['name']},{json.dumps(row['up'])},{row['ms']}" in text
