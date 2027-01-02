import pytest

from headroom.tokenizers import get_tokenizer
from headroom.transforms.content_router import ContentRouter

OUTPUT = "".join(
    f"/srv/application/modules/component_{i:02d}/handlers/request_processor.py: ok {i}\n"
    for i in range(40)
)


def _turn(n: int) -> list[dict]:
    call = {"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {"command": "./check.sh"}}
    result = {"type": "tool_result", "tool_use_id": f"t{n}", "content": OUTPUT}
    return [{"role": "assistant", "content": [call]}, {"role": "user", "content": [result]}]


@pytest.mark.parametrize("names", ["0", "1"])
def test_a_repeated_output_folds_onto_a_copy_sent_with_short_names(monkeypatch, names):
    monkeypatch.setenv("HEADROOM_DEDUPE", "1")
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", names)
    router, tokenizer = ContentRouter(), get_tokenizer("gpt-4o")

    sent = router.apply([{"role": "user", "content": "check"}, *_turn(1)], tokenizer).messages
    again = router.apply([*sent, *_turn(2)], tokenizer, frozen_message_count=len(sent)).messages

    assert again[: len(sent)] == sent
    assert ("§1 = " in sent[-1]["content"][0]["content"]) == (names == "1")
    assert len(again[-1]["content"][0]["content"]) < 200
