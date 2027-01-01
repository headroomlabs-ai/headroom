"""Short names for long repeats: exact, whole words only, never on text the agent edits."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

from headroom.proxy.handlers.openai import OpenAIHandlerMixin
from headroom.tokenizer import Tokenizer
from headroom.tokenizers import get_tokenizer
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig
from headroom.transforms.repeat_names import name_repeats, spell_out

DIRECTORY = "/srv/acme/services/billing_reconciliation_engine/adapters"
COUNTS = "\n".join(f"{i * 37} {DIRECTORY}/{name}.py" for i, name in enumerate("abcdefghijkl", 1))


def test_a_repeated_directory_is_named_once() -> None:
    named = name_repeats(COUNTS)
    assert named.startswith(f"§1 = {DIRECTORY}\n37 §1/a.py\n")
    assert named.count(DIRECTORY) == 1
    assert spell_out(named) == COUNTS


def test_exact_on_random_text() -> None:
    rng = random.Random(3)
    pool = [
        DIRECTORY,
        "compute_ledger_delta(amount, rate)",
        "x",
        "_",
        " ",
        "/",
        "1",
        "\n",
        "\r\n",
        "é",
    ]
    changed = 0
    for _ in range(400):
        text = "".join(rng.choices(pool, k=rng.randrange(5, 120)))
        named = name_repeats(text)
        changed += named != text
        assert named == text or spell_out(named) == text
    assert changed > 100


def test_a_name_never_replaces_part_of_a_word() -> None:
    text = "\n".join(f"{DIRECTORY}_{i} and {DIRECTORY}" for i in range(12))
    named = name_repeats(text)
    assert "§1_" not in named and spell_out(named) == text


@pytest.mark.parametrize("text", [f"§1 is a section\n{COUNTS}", "short", "a b c\n" * 200])
def test_left_alone(text: str) -> None:
    assert name_repeats(text) == text


class _Words:
    def count_text(self, text: str) -> int:
        return len(text) // 4


def _anthropic(name: str, command: str) -> str:
    call = {"type": "tool_use", "id": "t1", "name": name, "input": {"command": command}}
    output = {"type": "tool_result", "tool_use_id": "t1", "content": COUNTS}
    return _applied(
        [{"role": "assistant", "content": [call]}, {"role": "user", "content": [output]}]
    )


def _chat(name: str, command: str) -> str:
    function = {"name": name, "arguments": json.dumps({"command": command})}
    call = {"id": "t1", "type": "function", "function": function}
    output = {"role": "tool", "tool_call_id": "t1", "content": COUNTS}
    return _applied([{"role": "assistant", "content": None, "tool_calls": [call]}, output])


def _applied(turn: list[dict]) -> str:
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    model = "claude-sonnet-4-5"
    tokenizer = Tokenizer(get_tokenizer(model), model)
    return str(router.apply([{"role": "user", "content": "count"}, *turn], tokenizer).messages)


def _responses(name: str, command: str, *more: dict) -> str:
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    handler = OpenAIHandlerMixin()
    handler.openai_pipeline = SimpleNamespace(transforms=[router])
    handler.openai_provider = SimpleNamespace(get_token_counter=lambda _model: _Words())
    arguments = json.dumps({"command": command})
    items = [
        {"type": "function_call", "call_id": "t1", "name": name, "arguments": arguments},
        {"type": "function_call_output", "call_id": "t1", "output": COUNTS},
        *more,
    ]
    payload, *_ = handler._compress_openai_responses_live_text_units_with_router(
        {"input": items}, model="gpt-5", request_id="r"
    )
    return str(payload["input"])


@pytest.mark.parametrize("wire", [_anthropic, _chat, _responses])
@pytest.mark.parametrize(
    ("enabled", "tool", "command", "named"),
    [
        ("1", "shell", "wc -l services/*", True),
        ("0", "shell", "wc -l services/*", False),
        ("1", "shell", "cat notes.txt", False),
        ("1", "read", "", False),
    ],
    ids=["shell", "off", "shell-file-read", "read-tool"],
)
def test_only_output_the_agent_does_not_edit(
    monkeypatch, wire, enabled, tool, command, named
) -> None:
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", enabled)
    assert ("§1" in wire(tool, command)) is named


def test_dedup_never_links_lines_that_only_look_alike_once_named(monkeypatch) -> None:
    """`§1/a.py` is another file in each output, so dedup has to run on the full paths."""
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", "1")
    monkeypatch.setenv("HEADROOM_DEDUPE", "1")
    other = COUNTS.replace("adapters", "importers")
    sent = _responses(
        "shell",
        "wc -l adapters/*",
        {"type": "function_call", "call_id": "t2", "name": "shell", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "t2", "output": other},
    )
    assert "same as" not in sent
    assert (
        sent.count(DIRECTORY) == 1 and sent.count(DIRECTORY.replace("adapters", "importers")) == 1
    )
