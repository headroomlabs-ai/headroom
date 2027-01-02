"""functionResponse compression on the Cloud Code Assist (Antigravity) path."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import pytest

from headroom.proxy.handlers import gemini as gemini_mod
from headroom.proxy.handlers.gemini import GeminiHandlerMixin

BIG = "line of file content\n" * 200  # > _FUNCTION_RESPONSE_MIN_CHARS
SMALL = "ok"


class _FakePipeline:
    def __init__(self, transform: Any) -> None:
        self.transform = transform
        self.seen: list[dict] = []

    def apply(self, messages: list[dict], **kwargs: Any) -> SimpleNamespace:
        self.seen = copy.deepcopy(messages)
        out = []
        for m in messages:
            if m.get("role") == "tool":
                m = {**m, "content": self.transform(m["content"])}
            out.append(m)
        return SimpleNamespace(messages=out, transforms_applied=["fake_crush"])


class _Tok:
    @staticmethod
    def count_text(text: str) -> int:
        return len(text)


def _handler(transform: Any) -> GeminiHandlerMixin:
    h = GeminiHandlerMixin()
    h.openai_pipeline = _FakePipeline(transform)  # type: ignore[attr-defined]
    h.config = SimpleNamespace()  # type: ignore[attr-defined]
    return h


def _agy_contents() -> list[dict]:
    return [
        {"role": "user", "parts": [{"text": "read the changelog"}]},
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {"id": "call_1", "name": "read_file", "args": {"Path": "C.md"}},
                    "thoughtSignature": "sig-abc",
                }
            ],
        },
        {
            "role": "model",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call_1",
                        "name": "read_file",
                        "response": {"output": BIG, "status": SMALL},
                    }
                }
            ],
        },
    ]


@pytest.fixture(autouse=True)
def _no_pipeline_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gemini_mod, "proxy_pipeline_kwargs", lambda config: {})


def test_large_function_response_is_compressed_without_touching_other_parts() -> None:
    contents = _agy_contents()
    original = copy.deepcopy(contents)
    h = _handler(lambda s: s[:100])

    before, after, transforms, replacements = h._compress_function_responses(
        contents, "gemini-4-neon-low", 1_000_000, "read the changelog", _Tok()
    )

    # Nothing mutated until the caller applies the replacements.
    assert contents == original
    assert before == len(BIG) and after == 100
    assert transforms == ["fake_crush"]
    assert len(replacements) == 1
    response, key, value = replacements[0]
    assert key == "output" and value == BIG[:100]
    assert response is contents[2]["parts"][0]["functionResponse"]["response"]

    response[key] = value
    assert contents[2]["parts"][0]["functionResponse"]["response"] == {
        "output": BIG[:100],
        "status": SMALL,
    }
    # functionCall and its thoughtSignature round-trip unchanged.
    assert contents[1] == original[1]


def test_pipeline_sees_tool_call_paired_with_tool_result() -> None:
    contents = _agy_contents()
    h = _handler(lambda s: s)
    h._compress_function_responses(contents, "m", 1_000_000, "q", _Tok())
    seen = h.openai_pipeline.seen  # type: ignore[attr-defined]
    tool_idx = next(i for i, m in enumerate(seen) if m["role"] == "tool")
    call = seen[tool_idx - 1]
    assert call["role"] == "assistant"
    assert call["tool_calls"][0]["id"] == seen[tool_idx]["tool_call_id"]
    assert call["tool_calls"][0]["function"]["name"] == "read_file"
    assert '"Path": "C.md"' in call["tool_calls"][0]["function"]["arguments"]
    assert seen[0] == {"role": "user", "content": "read the changelog"}


def test_unchanged_or_inflated_output_is_not_replaced() -> None:
    contents = _agy_contents()
    for transform in (lambda s: s, lambda s: s + "padding"):
        before, after, transforms, replacements = _handler(transform)._compress_function_responses(
            contents, "m", 1_000_000, "q", _Tok()
        )
        assert replacements == [] and transforms == []
        assert before == after == len(BIG)


def test_small_or_non_string_responses_skip_the_pipeline() -> None:
    contents = [
        {"role": "user", "parts": [{"text": "hi"}]},
        {
            "role": "model",
            "parts": [{"functionResponse": {"name": "x", "response": {"output": SMALL, "n": 5}}}],
        },
    ]
    h = _handler(lambda s: "")
    assert h._compress_function_responses(contents, "m", 1, "q", _Tok()) == (0, 0, [], [])
    assert h.openai_pipeline.seen == []  # type: ignore[attr-defined]
