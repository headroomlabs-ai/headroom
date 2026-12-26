"""End-to-end turn-hook wiring on the OpenAI chat-completions direct path.

Proves the two seams added to ``handle_openai_chat`` for the direct
(no-backend) buffered path:

* ``on_request`` fires before the upstream send — a hook can shrink the
  outbound ``tools``, and the net tool-schema token delta is recorded as a
  saving (surfaced via the ``x-headroom-transforms`` header / tags).
* ``on_response`` fires after the send with a working ``call_model`` — a hook
  can detect a tool the model asked to load, re-drive the model, and have the
  proxy return the *final* response transparently.

Uses a fake hook (mimicking the tool-router extension's shrink + reload) and a
mocked ``_retry_request`` so no network / real provider is needed. Also pins the
no-op property: with no hook registered the path is unchanged.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402
from headroom.proxy.turn_hooks import clear_turn_hooks, register_turn_hook  # noqa: E402

_SEARCH_TOOL = "search_tools"


@pytest.fixture(autouse=True)
def _clean_hooks():
    clear_turn_hooks()
    yield
    clear_turn_hooks()


def _big_tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} does a thing " + ("x " * 40),
            "parameters": {
                "type": "object",
                "properties": {"arg": {"type": "string", "description": "y " * 60}},
            },
        },
    }


def _tools(n: int = 13) -> list[dict]:
    return [_big_tool(f"tool_{i}") for i in range(n)]


def _search_call_response() -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": _SEARCH_TOOL,
                                "arguments": '{"query":"do a thing"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }


def _retrieve_call_response() -> dict:
    return {
        "id": "chatcmpl-retrieve",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_retrieve",
                            "type": "function",
                            "function": {
                                "name": "headroom_retrieve",
                                "arguments": '{"hash":"abc123"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 110, "completion_tokens": 7, "total_tokens": 117},
    }


def _final_response() -> dict:
    return {
        "id": "chatcmpl-2",
        "object": "chat.completion",
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "all done"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 5, "total_tokens": 125},
    }


class _FakeRouterHook:
    """Mimics the tool-router extension: shrink on request, reload on response."""

    name = "fake_router"

    def __init__(self):
        self.on_request_calls = 0
        self.on_response_calls = 0

    def on_request(self, ctx):
        self.on_request_calls += 1
        # Shrink: drop all but the first tool + inject a search_tools stub.
        if isinstance(ctx.tools, list) and len(ctx.tools) > 2:
            ctx.tools = [ctx.tools[0], {"type": "function", "function": {"name": _SEARCH_TOOL}}]

    async def on_response(self, ctx, response, call_model):
        self.on_response_calls += 1
        tcs = (response.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
        if any(tc.get("function", {}).get("name") == _SEARCH_TOOL for tc in tcs):
            return await call_model(ctx.messages + [{"role": "user", "content": "resolved"}])
        return None


def _config() -> ProxyConfig:
    # No backend -> the "Direct OpenAI API (no backend configured)" path.
    return ProxyConfig(optimize=False, cache_enabled=False, rate_limit_enabled=False)


def _post(client: TestClient, body: dict):
    return client.post(
        "/v1/chat/completions",
        json=body,
        headers={"Authorization": "Bearer test-key"},
    )


def test_direct_path_shrinks_then_reloads_and_returns_final():
    hook = _FakeRouterHook()
    register_turn_hook(hook)

    seen_bodies: list[dict] = []

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        # capture the exact outbound body per upstream call
        import copy

        seen_bodies.append(copy.deepcopy(body))
        payload = _search_call_response() if len(seen_bodies) == 1 else _final_response()
        return httpx.Response(200, json=payload, headers={"content-type": "application/json"})

    app = create_app(_config())
    with TestClient(app) as client:
        client.app.state.proxy._retry_request = fake_retry
        resp = _post(
            client,
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _tools(13),
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    # reload happened: two upstream calls, final answer returned to the client
    assert len(seen_bodies) == 2
    assert resp.json()["choices"][0]["message"]["content"] == "all done"
    assert hook.on_request_calls == 1
    assert hook.on_response_calls >= 1
    # shrink happened on the FIRST outbound body: 13 tools -> 2 (kept + search stub)
    first_tools = seen_bodies[0].get("tools")
    assert first_tools is not None and len(first_tools) == 2
    # the saving is surfaced as a transform
    transforms = resp.headers.get("x-headroom-transforms", "")
    assert "turn_hook" in transforms, transforms


def test_saving_is_recorded_per_turn_and_aggregated_in_stats():
    """The deferred-tool-schema saving is recorded on EVERY turn (each request
    logs its own tag), and the dashboard's /stats sums them across turns."""
    register_turn_hook(_FakeRouterHook())

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        # no search_tools call -> no reload; just shrink + record per turn
        return httpx.Response(
            200, json=_final_response(), headers={"content-type": "application/json"}
        )

    app = create_app(_config())
    with TestClient(app) as client:
        client.app.state.proxy._retry_request = fake_retry
        for _ in range(3):  # three turns, same big tool belt each time
            r = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )
            assert r.status_code == 200, r.text

        # Every turn logged its own tool-schema saving.
        logs = client.app.state.proxy.logger.get_recent(10)
        saved_per_turn = [
            int((lg.get("tags") or {}).get("turn_hook_tools_saved_tokens", 0) or 0) for lg in logs
        ]
        assert sum(1 for s in saved_per_turn if s > 0) == 3, saved_per_turn

        # /stats aggregates the per-turn savings into the tool_search layer.
        stats = client.get("/stats").json()
        ts = stats["savings"]["by_layer"]["tool_search"]
        assert ts["requests"] == 3, ts
        assert ts["tokens"] == sum(saved_per_turn) > 0, (ts, saved_per_turn)


def test_in_place_shrink_hook_is_counted():
    """The contract allows on_request to mutate ctx.tools IN PLACE (not just
    replace it). The saving must still be recorded even though the tools object
    identity is unchanged — regression for identity-gated savings accounting."""

    class InPlaceShrink:
        name = "inplace"

        def on_request(self, ctx):
            if isinstance(ctx.tools, list) and len(ctx.tools) > 2:
                # mutate the SAME list object (no reassignment)
                ctx.tools[:] = [
                    ctx.tools[0],
                    {"type": "function", "function": {"name": _SEARCH_TOOL}},
                ]

    register_turn_hook(InPlaceShrink())

    seen: list[dict] = []

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        import copy

        seen.append(copy.deepcopy(body))
        return httpx.Response(
            200, json=_final_response(), headers={"content-type": "application/json"}
        )

    app = create_app(_config())
    with TestClient(app) as client:
        client.app.state.proxy._retry_request = fake_retry
        resp = _post(
            client,
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _tools(13),
                "stream": False,
            },
        )
        assert resp.status_code == 200, resp.text
        # outbound request was shrunk in place (13 -> 2), same list object
        assert len(seen[0]["tools"]) == 2
        # ...and the saving is recorded despite the in-place mutation
        assert "turn_hook" in resp.headers.get("x-headroom-transforms", "")
        ts = client.get("/stats").json()["savings"]["by_layer"]["tool_search"]
        assert ts["tokens"] > 0 and ts["requests"] >= 1, ts


def test_in_place_message_fold_is_counted():
    """A hook may fold MESSAGE content in place (e.g. lossless-guard collapsing a
    tool_result), which lands after the pipeline's token accounting. The saving
    must be re-counted regardless of object identity, else `headroom perf` shows
    0 for it — regression for identity-gated message-token accounting."""

    class MessageFold:
        name = "msgfold"

        def on_request(self, ctx):
            # Fold a big message's content IN PLACE (mutate the dict, no reassign
            # of ctx.messages), so the list object identity is unchanged.
            for m in ctx.messages:
                if isinstance(m.get("content"), str) and len(m["content"]) > 200:
                    m["content"] = "FOLDED"

    register_turn_hook(MessageFold())

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        return httpx.Response(
            200, json=_final_response(), headers={"content-type": "application/json"}
        )

    app = create_app(_config())
    with TestClient(app) as client:
        client.app.state.proxy._retry_request = fake_retry
        resp = _post(
            client,
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "pad " * 500}],  # big, foldable
                "stream": False,
            },
        )
        assert resp.status_code == 200, resp.text
        # the message fold is attributed even though ctx.messages identity is unchanged
        assert "turn_hook" in resp.headers.get("x-headroom-transforms", "")
        # ...and the request's recorded token saving reflects it (was 0 pre-fix)
        logs = client.app.state.proxy.logger.get_recent(5)
        assert any(int(lg.get("tokens_saved", 0) or 0) > 0 for lg in logs), logs


def test_cost_recorded_once_not_twice_nonstreaming():
    """Regression: the OpenAI chat non-streaming direct path recorded cost TWICE —
    an explicit `cost_tracker.record_tokens` plus the outcome funnel's own call —
    doubling spend, request count, and budget consumption. It must fire once."""

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        return httpx.Response(
            200, json=_final_response(), headers={"content-type": "application/json"}
        )

    app = create_app(_config())
    with TestClient(app) as client:
        client.app.state.proxy._retry_request = fake_retry
        ct = client.app.state.proxy.cost_tracker
        calls = {"n": 0}
        _orig = ct.record_tokens

        def _counting(*a, **k):
            calls["n"] += 1
            return _orig(*a, **k)

        ct.record_tokens = _counting
        resp = _post(
            client,
            {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "stream": False},
        )
        assert resp.status_code == 200, resp.text
        assert calls["n"] == 1, f"cost recorded {calls['n']}x — double-count regression"


def test_backend_path_runs_response_hooks_without_ccr():
    """Custom-backend buffered path: response hooks run even when the reply
    carries no CCR retrieval call, so a search_tools call is resolved by the
    hook instead of reaching the client unanswered (#5318)."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    hook = _FakeRouterHook()
    register_turn_hook(hook)

    seen_bodies: list[dict] = []

    async def fake_send(body, headers):
        import copy

        seen_bodies.append(copy.deepcopy(body))
        payload = _search_call_response() if len(seen_bodies) == 1 else _final_response()
        return BackendResponse(
            body=payload,
            status_code=200,
            headers={"content-type": "application/json"},
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            resp = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )

    assert resp.status_code == 200, resp.text
    assert len(seen_bodies) == 2
    assert resp.json()["choices"][0]["message"]["content"] == "all done"
    assert hook.on_request_calls == 1
    assert hook.on_response_calls >= 1


def test_backend_path_runs_response_hooks_once_after_ccr(ccr_marker):
    """A backend turn that hits CCR resolution is hooked exactly once, on the
    CCR-resolved response — not inside the CCR branch and again outside it."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    hook = _FakeRouterHook()
    register_turn_hook(hook)

    seen_bodies: list[dict] = []

    async def fake_send(body, headers):
        import copy

        seen_bodies.append(copy.deepcopy(body))
        return BackendResponse(
            body=_final_response(),
            status_code=200,
            headers={"content-type": "application/json"},
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            proxy = client.app.state.proxy
            recording_handler = MagicMock()
            # Initial reply carries a retrieval call; the hook-resolved
            # final answer does not, so CCR handling runs exactly once.
            recording_handler.has_ccr_tool_calls = MagicMock(side_effect=[True, False])
            recording_handler.handle_response = AsyncMock(return_value=_search_call_response())
            proxy.ccr_response_handler = recording_handler
            resp = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": ccr_marker[0]}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )

    assert resp.status_code == 200, resp.text
    recording_handler.handle_response.assert_awaited_once()
    assert hook.on_response_calls == 1
    # Initial backend call + the hook's re-drive resolving search_tools.
    assert len(seen_bodies) == 2
    assert resp.json()["choices"][0]["message"]["content"] == "all done"


@pytest.mark.parametrize("copy_reply", ["identity", "rewrite", "deepcopy"])
def test_backend_path_resolves_retrieval_after_hook_redrive(copy_reply, ccr_marker):
    """A hook re-drive that asks for CCR retrieval is resolved server-side,
    using the hook's continuation messages, instead of returning the
    internal headroom_retrieve call to the client."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    class Hook(_FakeRouterHook):
        async def on_response(self, ctx, response, call_model):
            self.on_response_calls += 1
            ctx.messages.append({"role": "user", "content": "resolved"})
            ctx.tools.append(_big_tool("restored"))
            first = await call_model(ctx.messages)
            ctx.messages[-1]["content"] = "another call"
            ctx.tools[-1]["function"]["name"] = "another"
            await call_model(ctx.messages)
            if copy_reply == "deepcopy":
                from copy import deepcopy

                return deepcopy(first)
            return {**first, "id": None, "usage": {}} if copy_reply == "rewrite" else first

    hook = Hook()
    register_turn_hook(hook)

    seen_bodies: list[dict] = []
    payloads = [
        _search_call_response(),
        _retrieve_call_response(),
        _final_response(),
        _final_response(),
    ]
    if copy_reply == "deepcopy":
        payloads[2] = {**payloads[1], "usage": {"prompt_tokens": 200}}

    async def fake_send(body, headers):
        import copy

        seen_bodies.append(copy.deepcopy(body))
        return BackendResponse(
            body=payloads[len(seen_bodies) - 1],
            status_code=200,
            headers={"content-type": "application/json"},
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    def has_retrieve(response, provider):
        tcs = (response.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
        return any(tc.get("function", {}).get("name") == "headroom_retrieve" for tc in tcs)

    async def handle_retrieve(
        response, messages, tools, api_call_fn, provider="openai", history=None
    ):
        return await api_call_fn(
            messages
            + [
                {"role": "assistant", "content": None, "tool_calls": []},
                {"role": "tool", "tool_call_id": "call_retrieve", "content": "full content"},
            ],
            tools,
        )

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            handler = MagicMock()
            handler.has_ccr_tool_calls = MagicMock(side_effect=has_retrieve)
            handler.handle_response = AsyncMock(side_effect=handle_retrieve)
            client.app.state.proxy.ccr_response_handler = handler
            resp = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": ccr_marker[0]}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )

    assert resp.status_code == 200, resp.text
    assert len(seen_bodies) == 4
    assert resp.json()["choices"][0]["message"]["content"] == "all done"
    assert hook.on_response_calls == 1
    handler.handle_response.assert_awaited_once()
    # The CCR continuation continues the hook's re-drive turn, not the
    # original request: it carries the hook's resolved message and the
    # retrieval tool result.
    history = seen_bodies[3]["messages"]
    assert {"role": "user", "content": "resolved"} in history
    assert {"role": "user", "content": "another call"} not in history
    assert seen_bodies[3]["tools"][-1]["function"]["name"] == "restored"
    assert any(m.get("tool_call_id") == "call_retrieve" for m in history)


def test_backend_path_hook_redrive_usage_is_accounted():
    """Both billed calls of a hook re-drive land in the request outcome:
    the initial search reply (100 in / 10 out) and the final answer
    (120 in / 5 out), not only the final body."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    register_turn_hook(_FakeRouterHook())

    calls = {"n": 0}

    async def fake_send(body, headers):
        calls["n"] += 1
        if calls["n"] == 1:
            payload = _search_call_response()
            # Translating-backend cache dialect: top-level Anthropic spellings.
            payload["usage"]["cache_read_input_tokens"] = 30
            payload["usage"]["prompt_tokens_details"] = {"cached_tokens": 90}
            payload["usage"]["cache_creation_input_tokens"] = 10
        else:
            payload = _final_response()
            payload["usage"]["prompt_tokens_details"] = {"cached_tokens": 40}
        return BackendResponse(
            body=payload,
            status_code=200,
            headers={"content-type": "application/json"},
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            resp = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )
            assert resp.status_code == 200, resp.text
            logs = client.app.state.proxy.logger.get_recent(5)

    assert calls["n"] == 2
    assert any(
        int(lg.get("provider_input_tokens", 0) or 0) == 220
        and int(lg.get("output_tokens", 0) or 0) == 15
        and int(lg.get("cache_read_tokens", 0) or 0) == 70
        and int(lg.get("uncached_input_tokens", 0) or 0) == 140
        for lg in logs
    ), logs


def test_backend_path_short_calls_are_not_priced_as_one_long_context_call():
    """Two sub-threshold calls summing over 200k keep base-tier pricing.

    The provider tiers each billed call separately, so summing the initial
    110k call and the 112k hook re-drive into one 222k outcome must not
    price either at the long-context card or exhaust the budget early.
    Aggregate token counts and the single client request stay intact.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    import litellm

    from headroom.backends.base import BackendResponse
    from headroom.pricing.litellm_pricing import resolve_litellm_model
    from tests._pricing_models import anthropic_pricing_model

    model = anthropic_pricing_model(
        "input_cost_per_token_above_200k_tokens",
        "output_cost_per_token_above_200k_tokens",
        "cache_creation_input_token_cost",
    )
    register_turn_hook(_FakeRouterHook())

    payloads = [_search_call_response(), _final_response()]
    payloads[0]["usage"] = {"prompt_tokens": 110_000, "completion_tokens": 1_000}
    payloads[1]["usage"] = {"prompt_tokens": 112_000, "completion_tokens": 1_000}
    calls = {"n": 0}

    async def fake_send(body, headers):
        calls["n"] += 1
        return BackendResponse(
            body=payloads[calls["n"] - 1],
            status_code=200,
            headers={"content-type": "application/json"},
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            ct = client.app.state.proxy.cost_tracker
            # Neither call reports a cache write, so neither earns a write
            # premium: the final call's inferred write is uncached input.
            expected_spend = ct.estimate_cost(
                model=model, input_tokens=110_000, output_tokens=1_000
            ) + ct.estimate_cost(model=model, input_tokens=112_000, output_tokens=1_000)
            ct.budget_limit_usd = expected_spend * 1.05
            resp = _post(
                client,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )
            assert resp.status_code == 200, resp.text
            stats = ct.stats()
            allowed, _remaining = ct.check_budget()
            logs = client.app.state.proxy.logger.get_recent(5)

    assert calls["n"] == 2
    assert any(int(lg.get("provider_input_tokens", 0) or 0) == 222_000 for lg in logs), logs
    assert stats["per_model"][model]["requests"] == 1
    assert stats["budget_basis"]["total_usd"] == pytest.approx(expected_spend, rel=1e-9)
    info = litellm.model_cost.get(resolve_litellm_model(model), {})
    assert stats["output_cost_usd"] == pytest.approx(2_000 * info["output_cost_per_token"])
    assert stats["cost_with_headroom_usd"] == pytest.approx(222_000 * info["input_cost_per_token"])
    assert allowed, "per-call spend fits the budget; aggregate long-tier pricing would not"


def test_backend_path_single_call_inferred_write_keeps_uncached_spend():
    """A lone backend call with no reported cache write still books its
    uncached input to the budget, without a write premium."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse
    from tests._pricing_models import anthropic_pricing_model

    model = anthropic_pricing_model("cache_creation_input_token_cost")
    payload = _final_response()
    payload["usage"] = {
        "prompt_tokens": 100_000,
        "completion_tokens": 100,
        "prompt_tokens_details": {"cached_tokens": 10_000},
    }

    async def fake_send(body, headers):
        return BackendResponse(
            body=payload, status_code=200, headers={"content-type": "application/json"}
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            ct = client.app.state.proxy.cost_tracker
            expected = ct.estimate_cost(
                model=model,
                input_tokens=100_000,
                output_tokens=100,
                cache_read_tokens=10_000,
            )
            resp = _post(
                client,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                },
            )
            assert resp.status_code == 200, resp.text
            stats = ct.stats()

    assert stats["budget_basis"]["total_usd"] == pytest.approx(expected, rel=1e-9)


def test_backend_path_resolves_retrieval_after_ccr_and_hook_redrive(ccr_marker):
    """CCR runs again when a hook re-drive asks for retrieval after an
    initial CCR resolution already produced the hook's search call."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    hook = _FakeRouterHook()
    register_turn_hook(hook)

    payloads = [
        _retrieve_call_response(),
        _search_call_response(),
        _retrieve_call_response(),
        _final_response(),
    ]
    seen_bodies: list[dict] = []

    async def fake_send(body, headers):
        import copy

        seen_bodies.append(copy.deepcopy(body))
        return BackendResponse(
            body=payloads[len(seen_bodies) - 1],
            status_code=200,
            headers={"content-type": "application/json"},
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    def has_retrieve(response, provider):
        tcs = (response.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
        return any(tc.get("function", {}).get("name") == "headroom_retrieve" for tc in tcs)

    async def handle_retrieve(
        response, messages, tools, api_call_fn, provider="openai", history=None
    ):
        return await api_call_fn(
            messages
            + [{"role": "tool", "tool_call_id": "call_retrieve", "content": "full content"}],
            tools,
        )

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            handler = MagicMock()
            handler.has_ccr_tool_calls = MagicMock(side_effect=has_retrieve)
            handler.handle_response = AsyncMock(side_effect=handle_retrieve)
            client.app.state.proxy.ccr_response_handler = handler
            resp = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": ccr_marker[0]}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )

    assert resp.status_code == 200, resp.text
    assert len(seen_bodies) == 4
    assert resp.json()["choices"][0]["message"]["content"] == "all done"
    assert hook.on_response_calls == 1
    assert handler.handle_response.await_count == 2
    # The second CCR pass continues the hook's re-drive turn.
    assert {"role": "user", "content": "resolved"} in seen_bodies[3]["messages"]
    assert any(m.get("tool_call_id") == "call_retrieve" for m in seen_bodies[3]["messages"])


def test_backend_path_hook_redrive_failure_keeps_original_response():
    """A failed hook re-drive (429 from the backend) must not replace the
    successful response with the error body under a 200 status."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    hook = _FakeRouterHook()
    register_turn_hook(hook)

    calls = {"n": 0}

    async def fake_send(body, headers):
        calls["n"] += 1
        if calls["n"] == 1:
            return BackendResponse(
                body=_search_call_response(),
                status_code=200,
                headers={"content-type": "application/json"},
            )
        return BackendResponse(
            body={
                "error": {"message": "rate limited"},
                "usage": {"prompt_tokens": 120_000, "completion_tokens": 500},
            },
            status_code=429,
            headers={"content-type": "application/json"},
            error="rate limited",
        )

    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(side_effect=fake_send)

    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        backend="anyllm",
        anyllm_provider="openai",
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            capture = app.state.proxy._record_request_outcome = AsyncMock()
            resp = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": _tools(13),
                    "stream": False,
                },
            )

    assert resp.status_code == 200, resp.text
    capture.assert_awaited_once()
    outcome = capture.await_args.args[0]
    assert outcome.provider_input_tokens == 120_100
    assert outcome.output_tokens == 510
    assert calls["n"] == 2
    assert hook.on_response_calls == 1
    # Original response survives; the 429 error body is not forwarded as 200.
    message = resp.json()["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["name"] == _SEARCH_TOOL


def test_direct_path_noop_when_no_hook_registered():
    # No hook registered -> byte-identical passthrough, single upstream call.
    calls = {"n": 0}

    async def fake_retry(method, url, headers, body, *args, **kwargs):
        calls["n"] += 1
        return httpx.Response(
            200, json=_final_response(), headers={"content-type": "application/json"}
        )

    app = create_app(_config())
    with TestClient(app) as client:
        client.app.state.proxy._retry_request = fake_retry
        resp = _post(
            client,
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": _tools(13),
                "stream": False,
            },
        )

    assert resp.status_code == 200, resp.text
    assert calls["n"] == 1  # no reload
    assert resp.json()["choices"][0]["message"]["content"] == "all done"
    assert "turn_hook" not in resp.headers.get("x-headroom-transforms", "")


@pytest.mark.parametrize("mode", ["rewrite", "rewrite_redrive", "failed_redrive"])
def test_direct_hook_reply_and_billed_usage_are_independent(mode):
    from copy import deepcopy
    from unittest.mock import AsyncMock

    class Hook:
        async def on_response(self, ctx, response, call_model):
            if mode == "failed_redrive":
                return await call_model(ctx.messages)
            if mode == "rewrite_redrive":
                response = await call_model(ctx.messages)
            rewritten = deepcopy(response)
            rewritten["choices"][0]["message"]["content"] = "rewritten"
            rewritten["usage"]["prompt_tokens"] = 999
            return rewritten

    register_turn_hook(Hook())
    second = (
        httpx.Response(
            503,
            json={
                "error": {"message": "unavailable"},
                "usage": {"prompt_tokens": 120, "completion_tokens": 5},
            },
        )
        if mode == "failed_redrive"
        else httpx.Response(200, json=_final_response())
    )
    app = create_app(_config())
    with TestClient(app) as client:
        proxy = app.state.proxy
        proxy._retry_request = AsyncMock(
            side_effect=[httpx.Response(200, json=_final_response()), second]
        )
        capture = proxy._record_request_outcome = AsyncMock()
        response = _post(
            client, {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
        )

    assert response.status_code == 200
    expected = "all done" if mode == "failed_redrive" else "rewritten"
    assert response.json()["choices"][0]["message"]["content"] == expected
    capture.assert_awaited_once()
    outcome = capture.await_args.args[0]
    assert outcome.provider_input_tokens == (120 if mode == "rewrite" else 240)
    assert outcome.output_tokens == (5 if mode == "rewrite" else 10)


@pytest.mark.parametrize("backend", [False, True])
@pytest.mark.parametrize("inject", [False, True])
def test_client_owned_retrieval_reaches_chat_client(backend, inject, ccr_marker):
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    config = _config()
    config.ccr_inject_tool = inject
    payload = _retrieve_call_response()
    mock_backend = MagicMock(name="backend")
    mock_backend.name = "anyllm-openai"
    mock_backend.send_openai_message = AsyncMock(
        return_value=BackendResponse(body=payload, status_code=200)
    )
    if backend:
        config.backend = "anyllm"
        config.anyllm_provider = "openai"
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            proxy = app.state.proxy
            assert proxy.ccr_response_handler is not None
            proxy._retry_request = AsyncMock(return_value=httpx.Response(200, json=payload))
            response = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": ccr_marker[0]}],
                    "tools": [_big_tool("headroom_retrieve")],
                },
            )

    assert response.status_code == 200, response.text
    assert response.json()["choices"] == payload["choices"]
    upstream = mock_backend.send_openai_message if backend else proxy._retry_request
    assert upstream.await_count == 1


@pytest.mark.parametrize("status", [429, 503])
def test_backend_retrieval_failure_preserves_status_and_spend(status, ccr_marker):
    from unittest.mock import AsyncMock, MagicMock, patch

    from headroom.backends.base import BackendResponse

    config = _config()
    config.backend = "anyllm"
    config.anyllm_provider = "openai"
    mock_backend = MagicMock()
    mock_backend.name = "anyllm-openai"
    payload = _retrieve_call_response()
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = (
        f'{{"hash":"{ccr_marker[1]}"}}'
    )
    mock_backend.send_openai_message = AsyncMock(
        side_effect=[
            BackendResponse(body=payload, status_code=200),
            BackendResponse(
                body={"error": {"message": "private"}, "usage": {"prompt_tokens": 130}},
                status_code=status,
            ),
        ]
    )
    with patch("headroom.proxy.server.AnyLLMBackend", return_value=mock_backend):
        app = create_app(config)
        with TestClient(app) as client:
            capture = app.state.proxy._record_request_outcome = AsyncMock()
            response = _post(
                client,
                {
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": ccr_marker[0]}],
                    "tools": [_big_tool("lookup")],
                },
            )

    assert response.status_code == status, response.text
    assert "private" not in response.text
    assert mock_backend.send_openai_message.await_count == 2
    capture.assert_awaited_once()
    outcome = capture.await_args.args[0]
    assert outcome.status_code == status
    assert outcome.provider_input_tokens == 240


@pytest.mark.parametrize("initial_reports", [True, False])
def test_unreported_prompts_are_estimated_per_forwarded_call(initial_reports):
    import json
    from unittest.mock import AsyncMock

    class Hook:
        async def on_response(self, ctx, response, call_model):
            ctx.tools = [_big_tool("restored")]
            return await call_model([*ctx.messages, {"role": "user", "content": "more " * 2300}])

    register_turn_hook(Hook())
    first, second = _final_response(), _final_response()
    if initial_reports:
        first["usage"]["prompt_tokens"] = 2000
    else:
        del first["usage"]["prompt_tokens"]
    del second["usage"]["prompt_tokens"]
    expected = []
    app = create_app(_config())

    async def upstream(method, url, headers, body, **kwargs):
        tokenizer, _ = await proxy._count_tokens_offloaded(body["model"], body["messages"])
        expected.append(
            tokenizer.count_messages(body["messages"])
            + tokenizer.count_text(
                json.dumps(body["tools"], ensure_ascii=False, separators=(",", ":"))
            )
        )
        return httpx.Response(200, json=(first, second)[len(expected) - 1])

    with TestClient(app) as client:
        proxy = app.state.proxy
        proxy._retry_request = upstream
        capture = proxy._record_request_outcome = AsyncMock(wraps=proxy._record_request_outcome)
        response = _post(
            client,
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [_big_tool("initial")],
            },
        )
        budget = proxy.cost_tracker.period_cost_breakdown()
        price = proxy.cost_tracker.estimate_cost

    assert response.status_code == 200, response.text
    capture.assert_awaited_once()
    outcome = capture.await_args.args[0]
    if initial_reports:
        expected[0] = 2000
    assert outcome.provider_input_tokens == sum(expected)
    assert [call.input_tokens for call in outcome.billed_calls] == expected
    assert [call.input_estimated for call in outcome.billed_calls] == [not initial_reports, True]
    costs = [price(model="gpt-4o", input_tokens=count, output_tokens=5) for count in expected]
    assert budget["records"] == 1
    assert budget["measured_usd"] == pytest.approx(costs[0] if initial_reports else 0)
    assert budget["estimated_usd"] == pytest.approx(costs[1] if initial_reports else sum(costs))


@pytest.mark.parametrize("status", [429, 503])
def test_failed_retrieval_charges_the_real_budget(status, ccr_marker):
    import json
    from unittest.mock import AsyncMock

    marker, hash_key = ccr_marker
    payload = _retrieve_call_response()
    payload["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"hash": hash_key}
    )
    app = create_app(_config())
    with TestClient(app) as client:
        proxy = app.state.proxy
        proxy._retry_request = AsyncMock(
            side_effect=[
                httpx.Response(200, json=payload),
                httpx.Response(status, json={"usage": {"prompt_tokens": 130}}),
            ]
        )
        response = _post(
            client,
            {
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": marker}],
            },
        )
        assert response.status_code == 200, response.text
        assert proxy._retry_request.await_count == 2
        expected = proxy.cost_tracker.estimate_cost(
            model="gpt-4o", input_tokens=240, output_tokens=payload["usage"]["completion_tokens"]
        )
        budget = proxy.cost_tracker.period_cost_breakdown()
        assert budget["measured_usd"] == pytest.approx(expected)
        assert budget["records"] == 1
        proxy.cost_tracker.budget_limit_usd = expected * 0.99
        assert not proxy.cost_tracker.check_budget()[0]
        assert proxy.metrics.tokens_input_total == 240
        assert proxy.metrics.requests_total == 1
