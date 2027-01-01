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


def _anthropic(name: str, command: str, *options: dict) -> str:
    call = {"type": "tool_use", "id": "t1", "name": name, "input": {"command": command}}
    output = {"type": "tool_result", "tool_use_id": "t1", "content": COUNTS}
    turn = [{"role": "assistant", "content": [call]}, {"role": "user", "content": [output]}]
    return _applied(turn, *options)


def _chat(name: str, command: str, *options: dict) -> str:
    function = {"name": name, "arguments": json.dumps({"command": command})}
    call = {"id": "t1", "type": "function", "function": function}
    output = {"role": "tool", "tool_call_id": "t1", "content": COUNTS}
    turn = [{"role": "assistant", "content": None, "tool_calls": [call]}, output]
    return _applied(turn, *options)


def _applied(turn: list[dict], config: dict | None = None, kwargs: dict | None = None) -> str:
    router = ContentRouter(ContentRouterConfig(enable_kompress=False, **(config or {})))
    model = "claude-sonnet-4-5"
    tokenizer = Tokenizer(get_tokenizer(model), model)
    messages = [{"role": "user", "content": "count"}, *turn]
    return str(router.apply(messages, tokenizer, **(kwargs or {})).messages)


def _responses(name: str, command: str, *more: dict, exclude: set[str] | None = None) -> str:
    config = ContentRouterConfig(enable_kompress=False, exclude_tools=exclude)
    router = ContentRouter(config)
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


def test_json_stays_parseable(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", "1")
    rows = json.dumps([{"file": f"{DIRECTORY}/{name}.py"} for name in "abcdefghijkl"], indent=1)
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    assert router.named_repeats(rows, _Words()) is None
    assert router.named_repeats(json.dumps(f"{DIRECTORY}/ " * 24), _Words()) is None
    assert router.named_repeats(COUNTS, _Words()) is not None


def test_an_output_sent_without_its_call_is_left_alone(monkeypatch) -> None:
    """With previous_response_id the call is not in the request, so it may be a file read."""
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", "1")
    orphan = COUNTS.replace("adapters", "importers")
    sent = _responses(
        "shell", "ls", {"type": "function_call_output", "call_id": "old", "output": orphan}
    )
    assert sent.count(DIRECTORY.replace("adapters", "importers")) == 12


@pytest.mark.parametrize("wire", [_anthropic, _chat])
@pytest.mark.parametrize(
    ("config", "kwargs"),
    [({"exclude_tools": {"deploy"}}, {}), ({}, {"protect": [2]})],
    ids=["excluded-by-config", "protected-by-hook"],
)
def test_operator_protections_hold(monkeypatch, wire, config, kwargs) -> None:
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", "1")
    assert "§1" in wire("deploy", "ls")
    assert "§1" not in wire("deploy", "ls", config, kwargs)


@pytest.mark.parametrize(
    ("call", "excluded", "copies"),
    [
        ("apply_patch", None, 1),
        ("apply_patch", {"apply_patch"}, 12),
        ("local_shell", None, 1),
        ("local_shell", {"local_shell"}, 12),
    ],
)
def test_native_calls_are_named_unless_excluded(monkeypatch, call, excluded, copies) -> None:
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", "1")
    other = COUNTS.replace("adapters", "importers")
    sent = _responses(
        "shell",
        "cat notes.txt",
        {"type": f"{call}_call", "call_id": "p1"},
        {"type": f"{call}_call_output", "call_id": "p1", "output": other},
        exclude=excluded,
    )
    assert sent.count(DIRECTORY.replace("adapters", "importers")) == copies


def test_a_configured_exclusion_holds_on_responses(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", "1")
    assert "§1" in _responses("deploy", "ls")
    assert "§1" not in _responses("deploy", "ls", exclude={"deploy"})


@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("call_id", [[], {}, "", None])
def test_a_malformed_call_id_does_not_stop_the_others(monkeypatch, enabled, call_id) -> None:
    """Raising here would make a large request fail, even with naming off."""
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", enabled)
    sent = _responses(
        "shell",
        "ls",
        {"type": "function_call", "call_id": call_id, "name": "shell", "arguments": "{}"},
        {"type": "function_call_output", "call_id": call_id, "output": COUNTS + "\nend"},
    )
    assert ("§1" in sent) is (enabled == "1")
    assert sent.count(DIRECTORY) >= 12
