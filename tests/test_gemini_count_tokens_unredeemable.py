"""Gemini countTokens previews the cut generateContent would forward."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from headroom.proxy.handlers.gemini import GeminiHandlerMixin

_MARKER = "[300 lines compressed. Retrieve more: hash=abcdef0123456789abcdef01]"
_LOG = "\n".join(f"batch {i} ok token=T{i:04d}" for i in range(300))
_CONTENTS = [
    {"role": "user", "parts": [{"text": "what failed?"}]},
    {"role": "model", "parts": [{"text": _LOG}]},
    {"role": "user", "parts": [{"text": "and why?"}]},
]


class _Tokenizer:
    def count_messages(self, messages):  # noqa: ANN001, ANN201
        return len(json.dumps(messages))


class _Pipeline:
    def apply(self, *, messages, **_kwargs):  # noqa: ANN001, ANN201
        cut = [{**m, "content": _MARKER} if m.get("content") == _LOG else m for m in messages]
        return SimpleNamespace(messages=cut, transforms_applied=["router:log"])


class _Handler(GeminiHandlerMixin):
    GEMINI_API_URL = "https://gemini.example"

    def __init__(self) -> None:
        from headroom.cache.prefix_tracker import SessionTrackerStore

        self.memory_handler = None
        self.rate_limiter = None
        self.usage_reporter = None
        # generateContent adds headroom_retrieve only when a handler answers it.
        self.ccr_response_handler = SimpleNamespace(
            config=SimpleNamespace(enabled=True, max_retrieval_rounds=3)
        )
        self.session_tracker_store = SessionTrackerStore()
        self.config = SimpleNamespace(
            optimize=True,
            ccr_inject_tool=True,
            anthropic_pre_upstream_memory_context_timeout_seconds=0.1,
        )
        self.openai_pipeline = _Pipeline()
        self.openai_provider = SimpleNamespace(get_context_limit=lambda _m: 1_000_000)
        self.sent: dict = {}

    async def _next_request_id(self) -> str:
        return "req-1"

    async def _run_compression_in_executor(self, fn, *, timeout):  # noqa: ANN001, ANN202
        return fn()

    async def _count_tokens_offloaded(self, model, messages):  # noqa: ANN001, ANN201
        return _Tokenizer(), _Tokenizer().count_messages(messages)

    async def _retry_request(self, method, url, headers, body):  # noqa: ANN001, ANN201
        self.sent = body
        content = b'{"totalTokens": 40}'
        return SimpleNamespace(
            status_code=200,
            content=content,
            headers={"content-type": "application/json"},
            json=lambda: json.loads(content),
        )

    async def _record_request_outcome(self, outcome) -> None:  # noqa: ANN001
        pass


async def _counted_contents(monkeypatch: pytest.MonkeyPatch, tool_config: dict | None) -> list:
    body: dict = {
        "contents": json.loads(json.dumps(_CONTENTS)),
        "tools": [{"functionDeclarations": [{"name": "shell"}]}],
    }
    if tool_config is not None:
        body["toolConfig"] = {"functionCallingConfig": tool_config}

    async def payload(request):  # noqa: ANN001, ANN201
        return body

    monkeypatch.setattr("headroom.proxy.helpers._read_request_json", payload)
    request = SimpleNamespace(
        headers={},
        query_params={},
        url=SimpleNamespace(path="/v1beta/models/gemini-pro:countTokens", query=""),
        scope={"type": "http", "method": "POST"},
    )
    handler = _Handler()
    response = await handler.handle_gemini_count_tokens(request, "gemini-pro")
    assert response.status_code == 200
    return handler.sent["contents"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_config",
    [{"mode": "NONE"}, {"mode": "ANY", "allowedFunctionNames": ["shell"]}],
)
async def test_count_tokens_counts_the_whole_text_when_retrieval_cannot_be_called(
    monkeypatch: pytest.MonkeyPatch, tool_config: dict
) -> None:
    # generateContent restores the cut here, so the count must not preview it.
    assert await _counted_contents(monkeypatch, tool_config) == _CONTENTS


@pytest.mark.asyncio
async def test_count_tokens_keeps_the_cut_buffered_generation_can_redeem(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Buffered generateContent adds headroom_retrieve, so the cut stays.
    assert _MARKER in json.dumps(await _counted_contents(monkeypatch, None))
