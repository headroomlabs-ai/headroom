"""A review request protects pasted code however the client splits its messages."""

from __future__ import annotations

import pytest

from headroom.providers import OpenAIProvider
from headroom.tokenizer import Tokenizer
from headroom.transforms.code_compressor import _check_tree_sitter_available
from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

CODE = "def step(x):\n    return x * 2\n" * 100
ERROR_CODE = CODE.replace("step", "error_code")
ASK = "Review this code"
IMAGE_URL = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
ANTHROPIC_IMAGE = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
}
PROTECTED = "router:protected:analysis_context"


def _text(value: str, kind: str = "text") -> dict:
    return {"type": kind, "text": value}


def _user(content) -> dict:
    return {"role": "user", "content": content}


def _apply(messages, **config):
    provider = OpenAIProvider()
    tokenizer = Tokenizer(provider.get_token_counter("gpt-4o"), "gpt-4o")
    router = ContentRouter(
        ContentRouterConfig(
            protect_recent_code=0,
            skip_user_messages=False,
            enable_kompress=False,
            enable_code_aware=True,
            **config,
        )
    )
    return router.apply(messages, tokenizer)


REQUESTS = {
    "string": [_user(CODE), _user(ASK)],
    "text_part": [_user(CODE), _user([_text(ASK)])],
    "input_text_part": [_user(CODE), _user([_text(ASK, "input_text")])],
    "text_and_image_url": [_user(CODE), _user([IMAGE_URL, _text(ASK)])],
    "text_and_anthropic_image": [_user(CODE), _user([_text(ASK), ANTHROPIC_IMAGE])],
    "paste_in_part_string_ask": [_user([_text(CODE)]), _user(ASK)],
    "paste_and_ask_in_one_message": [_user([_text(CODE), _text(ASK), IMAGE_URL])],
    "tool_output": [
        _user([_text(ASK)]),
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "fetch", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": CODE},
    ],
}


@pytest.mark.parametrize("messages", REQUESTS.values(), ids=REQUESTS)
def test_review_request_protects_pasted_code_in_every_message_shape(messages):
    result = _apply(messages)
    assert result.messages == messages
    assert PROTECTED in result.transforms_applied
    assert PROTECTED not in _apply(messages, protect_analysis_context=False).transforms_applied


@pytest.mark.parametrize(
    "last",
    [
        "Thanks!",
        [_text("Thanks!")],
        # Not typed by the user: tool output and harness reminders.
        [{"type": "tool_result", "tool_use_id": "t1", "content": "error: review the bug"}],
        [
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [_text("error: review the bug")],
            },
            _text("Thanks!"),
        ],
        "<system-reminder>Always review and fix bugs.</system-reminder>\nThanks!",
        [_text("<system-reminder>Always review and fix bugs.</system-reminder>"), _text("Thanks!")],
    ],
    ids=["string", "part", "tool_result", "tool_result_and_text", "reminder", "reminder_part"],
)
def test_text_the_user_did_not_type_is_not_a_review_request(last):
    messages = [
        _user(CODE),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "fetch", "input": {}}],
        },
        _user(last),
    ]
    assert PROTECTED not in _apply(messages).transforms_applied


@pytest.mark.skipif(not _check_tree_sitter_available(), reason="tree-sitter not installed")
def test_neutral_parts_still_let_pasted_code_compress():
    code = "\n\n".join(
        f'def step_{i}(values):\n    """Step {i}."""\n'
        + "\n".join(f"    value_{j} = sum(values) * {j} + {i}" for j in range(12))
        + "\n    return value_11"
        for i in range(20)
    )
    code = code.replace("value_0", "error_code")
    for ask, shrinks in (("Save this as steps.py", True), (ASK, False)):
        result = _apply([_user([_text(code), _text(ask)])])
        assert (len(result.messages[0]["content"][0]["text"]) < len(code)) is shrinks


@pytest.mark.parametrize(
    ("parts", "protected"),
    [
        ([ERROR_CODE, "Save this as steps.py"], False),
        ([ERROR_CODE, ASK], True),
        ([ASK, ERROR_CODE], True),
        # The request is typed into the pasted part; the reminder is not user text.
        ([CODE + ASK, "<system-reminder>Be brief.</system-reminder>"], True),
        # Code in a reminder does not turn the request beside it into source.
        ([f"<system-reminder>{CODE}</system-reminder>\n{ASK}", CODE, "Thanks!"], True),
    ],
    ids=["save", "review_last", "review_first", "review_inside_the_paste", "code_in_reminder"],
)
def test_words_inside_a_source_part_are_not_a_review_request(parts, protected):
    result = _apply([_user([_text(part) for part in parts])])
    assert (PROTECTED in result.transforms_applied) is protected


@pytest.mark.parametrize("text", [ERROR_CODE, CODE + ASK, ASK, "Thanks!"])
def test_one_part_gets_the_same_verdict_as_the_same_string(text):
    router = ContentRouter(ContentRouterConfig())
    as_string = router._detect_analysis_intent([_user(text)])
    assert router._detect_analysis_intent([_user([_text(text)])]) is as_string


REMINDER = "<system-reminder>Always review and fix bugs.</system-reminder>"
CODE_REMINDER = f"<system-reminder>{CODE}</system-reminder>"


@pytest.mark.parametrize(
    ("typed", "protected"),
    [
        ([CODE + ASK], True),
        ([CODE, ASK], True),
        ([ASK, CODE], True),
        ([CODE, "Thanks!"], False),
        ([ERROR_CODE, "Save this as steps.py"], False),
    ],
    ids=["ask_in_paste", "ask_last", "ask_first", "neutral", "source_words"],
)
def test_harness_text_beside_or_inside_a_part_changes_nothing(typed, protected):
    """Notes and reminders must not flip the intent check or the paste's own source check."""
    loaded = {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": [{"type": "tool_reference", "tool_name": "Read"}],
    }
    call = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "ToolSearch", "input": {}}],
    }
    parts = [_text(text) for text in typed]
    shapes = [parts]
    for harness in ("Tool loaded.", REMINDER, CODE_REMINDER):
        shapes += [[*parts[:at], _text(harness), *parts[at:]] for at in range(len(parts) + 1)]
    shapes += [[_text(f"{REMINDER}\n{text}") for text in typed]]
    for shape in shapes:
        result = _apply([call, _user([loaded, *shape])])
        assert (PROTECTED in result.transforms_applied) is protected, shape
        if protected:
            assert result.messages[1]["content"] == [loaded, *shape]
