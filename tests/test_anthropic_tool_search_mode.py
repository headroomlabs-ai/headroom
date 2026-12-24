"""``/v1/messages`` names WHO deferred tool schemas in ``tool_search_mode``.

"headroom" when core deferred, "client" when the client already sends the
search shape (core stands down and books nothing), "none" when nothing was
deferrable. A stand-down must not look like the feature being off in /stats.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
import respx

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.loopback_guard import require_loopback  # noqa: E402
from headroom.proxy.savings_attribution import from_tags  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402
from headroom.proxy.turn_hooks import clear_turn_hooks  # noqa: E402

SEARCH_TOOL = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}


def _mcp(n: int) -> list[dict[str, Any]]:
    return [
        {"name": f"mcp__srv__tool_{i}", "description": "Look up.", "input_schema": {}}
        for i in range(n)
    ]


def _tags(monkeypatch: pytest.MonkeyPatch, tools: list[dict[str, Any]]) -> dict[str, Any]:
    clear_turn_hooks()
    app = create_app(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
        )
    )
    app.dependency_overrides[require_loopback] = lambda: None
    outcomes: list[Any] = []

    async def _spy(_self, outcome, *a, **kw):  # noqa: ANN001, ANN002, ANN003, ANN202
        outcomes.append(outcome)

    monkeypatch.setattr(type(app.state.proxy), "_record_request_outcome", _spy, raising=True)
    reply = {
        "id": "a",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 1},
    }
    with respx.mock:
        respx.post("https://api.anthropic.com/v1/messages").mock(
            return_value=httpx.Response(200, json=reply)
        )
        with TestClient(app) as client:
            result = client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": tools,
                },
                headers={"x-api-key": "sk-ant-test", "anthropic-version": "2023-06-01"},
            )
    assert result.status_code == 200, result.text
    return outcomes[-1].tags


@pytest.mark.parametrize(
    ("tools", "mode"),
    [
        (_mcp(14), "headroom"),
        ([SEARCH_TOOL, *_mcp(14)], "client"),
        (_mcp(3), "none"),
    ],
)
def test_tool_search_mode_names_who_deferred(monkeypatch, tools, mode) -> None:
    tags = _tags(monkeypatch, tools)
    assert tags.get("tool_search_mode") == mode
    booked = [e for e in from_tags(tags) if e["source"] == "tool_search"]
    if mode == "headroom":
        assert tags["tool_search_deferred_tools"] == 14 and booked
    else:
        assert "tool_search_deferred_tokens" not in tags and not booked
