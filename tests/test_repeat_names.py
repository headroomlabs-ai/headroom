"""Short names for long repeats: exact, whole words only, never on text the agent edits."""

from __future__ import annotations

import random

import pytest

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


@pytest.mark.parametrize(
    ("enabled", "tool", "command", "named"),
    [
        ("1", "Bash", "wc -l services/*", True),
        ("0", "Bash", "wc -l services/*", False),
        ("1", "Bash", "cat notes.txt", False),
        ("1", "Read", "", False),
    ],
    ids=["shell", "off", "shell-file-read", "read-tool"],
)
def test_router_names_only_output_the_agent_does_not_edit(
    monkeypatch: pytest.MonkeyPatch, enabled: str, tool: str, command: str, named: bool
) -> None:
    monkeypatch.setenv("HEADROOM_NAME_REPEATS", enabled)
    messages = [
        {"role": "user", "content": "count lines"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": tool, "input": {"command": command}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": COUNTS}],
        },
    ]
    model = "claude-sonnet-4-5"
    router = ContentRouter(ContentRouterConfig(enable_kompress=False))
    result = router.apply(messages, Tokenizer(get_tokenizer(model), model))
    assert ("router:name_repeats" in result.transforms_applied) is named
    assert ("§1" in str(result.messages)) is named
