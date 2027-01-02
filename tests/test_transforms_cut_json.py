import json
import re

import pytest

from headroom.transforms.content_router import ContentRouter
from headroom.transforms.cut_json import minify_cut_json, table_cut_json

NOTICE = "\n\n... [120 characters truncated] ...\n\n"
TREE = {
    f"package-{i}": {
        "version": f"{i}.0.1",
        "note": 'two  spaces, a \\ and a "quote"',
        "tags": ["a b", None, True, -1.5e3],
        "empty": [{}, []],
    }
    for i in range(40)
}


def cut(value, keep=1500) -> str:
    text = json.dumps(value, indent=2)
    return text[:keep] + NOTICE + text[-keep:]


def values(text: str) -> list[str]:
    """Every JSON token in order; spacing between them is all that may change."""
    return re.findall(r'"(?:[^"\\\\\n]|\\\\.)*"|[^\s"]+|"', text)


def test_only_the_spacing_between_values_goes():
    text = cut(TREE)
    with pytest.raises(ValueError):
        json.loads(text)
    smaller = minify_cut_json(text)
    assert len(smaller) < 0.8 * len(text)
    assert "".join(values(smaller)) == "".join(values(text))
    assert "two  spaces" in smaller
    assert "... [120 characters truncated] ..." in smaller.split("\n")


@pytest.mark.parametrize(
    "text",
    [
        "[build-system]\n" + 'requires  = ["maturin"]\n' * 40,  # TOML
        "[INFO]  Compiling  module\n" * 40,
        "{\n" + "  const a  = 1;\n" * 40,
        "NAMES = [\n" + '    "a  name",\n' * 40 + "]",  # a list in a source file
        "{\n" + "  key: value\n" * 40,  # YAML-like
        json.dumps(TREE, indent=2),  # whole JSON, which other compressors handle better
    ],
)
def test_other_text_is_left_alone(text):
    assert minify_cut_json(text) is None


@pytest.mark.parametrize(
    "header",
    ["", "Warning: truncated output (original token count: 36853)\nTotal output lines: 12502\n\n"],
    ids=["bare", "codex"],
)
def test_the_router_shrinks_a_cut_result(header):
    text = header + cut(TREE, keep=6000)
    result = ContentRouter().compress(text)
    assert len(result.compressed) < 0.8 * len(text)
    assert "".join(values(result.compressed)) == "".join(values(text))


ROWS = [{"id": i, "name": f"package-{i}", "size": i * 1000, "yanked": i == 7} for i in range(40)]


def test_whole_rows_around_a_cut_become_a_table():
    text = json.dumps({"total": 40, "items": ROWS})
    cut = text[:1500] + "…900 tokens truncated…" + text[-900:]

    folded = table_cut_json(cut)

    assert len(folded) < 0.7 * len(cut)
    before, _, after = folded.partition("…900 tokens truncated…")
    assert before.startswith('{"total": 40, "items": [\n') and after.endswith("]}")
    for row in ROWS:
        if json.dumps(row) in cut:
            assert f"{row['id']},{row['name']},{row['size']},{json.dumps(row['yanked'])}" in folded


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(ROWS),
        "{" * 5000,
        "function f() { return {a: 1}, {b: 2}; }" * 50,
        json.dumps(ROWS[:3])[:-1],
        f"<p>\n<script>{json.dumps(ROWS)}</script>",
    ],
    ids=["whole", "brackets", "code", "few rows", "page"],
)
def test_no_table_without_enough_rows_around_a_cut(text):
    assert table_cut_json(text) is None


@pytest.mark.parametrize("indent", [None, 2])
def test_cut_json_is_folded_on_its_way_through_the_router(indent):
    cut = json.dumps({"items": ROWS * 5}, indent=indent)[:-400]

    result = ContentRouter().compress(cut)

    assert result.strategy_chain == ["lossless_cut_json"]
    assert len(result.compressed) < 0.75 * len(cut)


def test_numbers_on_lines_of_their_own_stay_apart():
    text = '{\n"ids": [\n' + "\n".join(map(str, range(100, 130)))
    assert re.findall(r"\d+", minify_cut_json(text) or text) == re.findall(r"\d+", text)


@pytest.mark.parametrize("fold", [minify_cut_json, table_cut_json])
def test_a_whole_file_behind_an_agent_header_keeps_its_bytes(fold):
    text = "Chunk ID: 1\nWall time: 0.1s\nOutput:\n" + json.dumps({"a": ROWS}, indent=2)
    assert fold(text) is None


def test_json_rows_in_a_document_keep_their_bytes():
    fence = ",\n".join(json.dumps(row) for row in ROWS[:8])
    assert table_cut_json(f"# Notes\n\n[Docs](x)\n\n```js\n[\n{fence}\n]\n```\n") is None


@pytest.mark.parametrize("fold", [minify_cut_json, table_cut_json])
@pytest.mark.parametrize(
    "text",
    [
        '{\n  // build settings\n  "rows": ' + json.dumps(ROWS, indent=2) + "\n}",
        "# Notes\n\n```json\n" + json.dumps(ROWS, indent=2)[:-2] + ",\n  ...\n]\n```\n",
    ],
    ids=["comments", "fence"],
)
def test_a_file_someone_wrote_keeps_its_bytes(fold, text):
    assert fold(text) is None
