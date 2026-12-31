"""Integration RBP for the SemanticCache key fix.

Drives the real ``/v1/messages`` handler path with the cache enabled and a mocked
upstream, proving end to end that a second request with the same messages but a
different ``system`` prompt is NOT served the first request's cached response
(no cross-request contamination), while a repeat of the first request IS served
from cache. This is the deterministic stand-in for a live real-upstream e2e
(no API credits, fully reproducible) and covers what the cache-key unit tests
cannot: that the handler actually threads the response-shaping fields into the
cache get/set calls.

Before the fix the cache key omitted ``system``, so request B collided with
request A: it returned A's response and the upstream was never called.
"""

from __future__ import annotations

import json

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app


def _make_cached_proxy_client() -> TestClient:
    config = ProxyConfig(
        optimize=False,
        cache_enabled=True,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    return TestClient(create_app(config))


def _body(system: str) -> dict:
    return {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "system": system,
        "messages": [{"role": "user", "content": "Say hi."}],
        "stream": False,
    }


def _text(response: httpx.Response) -> str:
    return response.json()["content"][0]["text"]


def test_different_system_not_served_from_cache() -> None:
    calls = {"n": 0}

    with _make_cached_proxy_client() as client:
        proxy = client.app.state.proxy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            calls["n"] += 1
            system = body.get("system")
            sys_text = system if isinstance(system, str) else json.dumps(system)
            text = "Bonjour" if "French" in sys_text else "Hello"
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}

        # A: French system -> upstream call 1, cached under the French key.
        a = client.post("/v1/messages", headers=headers, json=_body("Answer only in French."))
        assert a.status_code == 200
        assert _text(a) == "Bonjour"
        assert calls["n"] == 1

        # B: English system, SAME messages -> must reach the upstream again, not
        # be served A's cached French response. Before the fix this returned
        # "Bonjour" with calls["n"] still 1 (the bug).
        b = client.post("/v1/messages", headers=headers, json=_body("Answer only in English."))
        assert b.status_code == 200
        assert _text(b) == "Hello"
        assert calls["n"] == 2

        # A again: French system -> served from cache, upstream NOT called.
        a2 = client.post("/v1/messages", headers=headers, json=_body("Answer only in French."))
        assert a2.status_code == 200
        assert _text(a2) == "Bonjour"
        assert calls["n"] == 2


def _body_thinking(thinking: dict) -> dict:
    return {
        "model": "claude-haiku-4-5",
        "max_tokens": 64,
        "system": "You are helpful.",
        "messages": [{"role": "user", "content": "Say hi."}],
        "thinking": thinking,
        "stream": False,
    }


def test_different_thinking_not_served_from_cache() -> None:
    """Same system + messages, different ``thinking`` config -> B must reach the
    upstream, not be served A's cached response. ``thinking`` is the field the
    #1473 review called out as still missing from the Anthropic key."""
    calls = {"n": 0}

    with _make_cached_proxy_client() as client:
        proxy = client.app.state.proxy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"resp-{calls['n']}"}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        enabled = {"type": "enabled", "budget_tokens": 2048}
        disabled = {"type": "disabled"}

        # A: thinking enabled -> upstream call 1, cached under A's key.
        a = client.post("/v1/messages", headers=headers, json=_body_thinking(enabled))
        assert a.status_code == 200
        assert _text(a) == "resp-1"
        assert calls["n"] == 1

        # B: thinking disabled, SAME messages -> must reach the upstream again.
        b = client.post("/v1/messages", headers=headers, json=_body_thinking(disabled))
        assert b.status_code == 200
        assert _text(b) == "resp-2"
        assert calls["n"] == 2

        # A again -> served from cache, upstream NOT called.
        a2 = client.post("/v1/messages", headers=headers, json=_body_thinking(enabled))
        assert a2.status_code == 200
        assert _text(a2) == "resp-1"
        assert calls["n"] == 2


def test_different_custom_upstream_not_served_from_cache(monkeypatch) -> None:
    """The response producer is part of cache identity (#3346)."""
    calls: list[str] = []

    async def allow_example_upstream(_url: str) -> bool:
        return True

    monkeypatch.setattr(
        "headroom.providers.proxy_routes.is_safe_upstream_url_async",
        allow_example_upstream,
    )

    with _make_cached_proxy_client() as client:
        proxy = client.app.state.proxy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            calls.append(str(url))
            text = "gateway-A" if "gateway-a" in str(url) else "gateway-B"
            return httpx.Response(
                200,
                json={
                    "id": f"msg_{len(calls)}",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": text}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        body = _body("Answer with the gateway identity.")

        first = client.post(
            "/v1/messages",
            headers={**headers, "x-headroom-base-url": "https://gateway-a.example"},
            json=body,
        )
        second = client.post(
            "/v1/messages",
            headers={**headers, "x-headroom-base-url": "https://gateway-b.example"},
            json=body,
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert _text(first) == "gateway-A"
    assert _text(second) == "gateway-B"
    assert calls == [
        "https://gateway-a.example/v1/messages",
        "https://gateway-b.example/v1/messages",
    ]


def _json_schema(field: str) -> dict:
    return {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "properties": {field: {"type": "string"}},
            "required": [field],
            "additionalProperties": False,
        },
    }


# Output-shaping request fields the handler forwards upstream. Each pair is two
# values that ask for a different reply to the same messages.
_OUTPUT_SHAPING_CASES = {
    "output_format": (_json_schema("city"), _json_schema("country")),
    "mcp_servers": (
        [{"type": "url", "url": "https://tickets.example/mcp", "name": "tickets"}],
        [{"type": "url", "url": "https://billing.example/mcp", "name": "billing"}],
    ),
    "container": (
        {"skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]},
        {"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}]},
    ),
    "context_management": (
        {
            "edits": [
                {"type": "clear_tool_uses_20250919", "keep": {"type": "tool_uses", "value": 1}}
            ]
        },
        {
            "edits": [
                {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 1}}
            ]
        },
    ),
}


@pytest.mark.parametrize("field", list(_OUTPUT_SHAPING_CASES))
def test_different_output_shaping_field_not_served_from_cache(field: str) -> None:
    """Same system + messages, a different structured-output schema, MCP server
    set, skill container, or context-editing strategy -> B must reach the
    upstream with its own value, not be served A's cached reply. A request that
    omits the field is a third, separate entry, and a repeat of A still hits."""
    first_value, second_value = _OUTPUT_SHAPING_CASES[field]
    seen: list[object] = []

    with _make_cached_proxy_client() as client:
        proxy = client.app.state.proxy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            seen.append(body.get(field))
            return httpx.Response(
                200,
                json={
                    "id": f"msg_{len(seen)}",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"resp-{len(seen)}"}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}

        def body(value: object) -> dict:
            request = _body("You are helpful.")
            if value is not None:
                request[field] = value
            return request

        a = client.post("/v1/messages", headers=headers, json=body(first_value))
        b = client.post("/v1/messages", headers=headers, json=body(second_value))
        plain = client.post("/v1/messages", headers=headers, json=body(None))
        a2 = client.post("/v1/messages", headers=headers, json=body(first_value))
        plain2 = client.post("/v1/messages", headers=headers, json=body(None))

    responses = (a, b, plain, a2, plain2)
    assert [r.status_code for r in responses] == [200] * 5
    # Before the fix B and the field-less request were served "resp-1" and the
    # upstream saw only A's value.
    assert [_text(r) for r in responses] == ["resp-1", "resp-2", "resp-3", "resp-1", "resp-3"]
    assert seen == [first_value, second_value, None]


def _schema(*names: str) -> dict:
    """An object schema that lists its properties in ``names`` order."""
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": ["city", "country"],
        "additionalProperties": False,
    }


# The two Anthropic fields that carry a structured-output schema.
_SCHEMA_FIELDS = {
    "output_format": lambda names: {"type": "json_schema", "schema": _schema(*names)},
    "output_config": lambda names: {"format": {"type": "json_schema", "schema": _schema(*names)}},
}


@pytest.mark.parametrize("field", list(_SCHEMA_FIELDS))
def test_reordered_schema_properties_not_served_from_cache(field: str) -> None:
    """Structured outputs emit keys in the order the schema lists them, so a
    schema that only reorders its properties asks for a different reply. It
    must reach the upstream rather than replay the other order, and a repeat
    of either order still hits its own entry."""
    make = _SCHEMA_FIELDS[field]
    seen: list[list[str]] = []

    def property_order(value: dict) -> list[str]:
        schema = value["schema"] if "schema" in value else value["format"]["schema"]
        return list(schema["properties"])

    with _make_cached_proxy_client() as client:
        proxy = client.app.state.proxy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            seen.append(property_order(body[field]))
            return httpx.Response(
                200,
                json={
                    "id": f"msg_{len(seen)}",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"resp-{len(seen)}"}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}

        def body(names: tuple[str, ...]) -> dict:
            request = _body("You are helpful.")
            request[field] = make(names)
            return request

        city_first = ("city", "country")
        country_first = ("country", "city")
        responses = [
            client.post("/v1/messages", headers=headers, json=body(order))
            for order in (city_first, country_first, city_first, country_first)
        ]

    assert [r.status_code for r in responses] == [200] * 4
    # Before the fix the reordered schema was served "resp-1" and the upstream
    # only ever saw the first order.
    assert [_text(r) for r in responses] == ["resp-1", "resp-2", "resp-1", "resp-2"]
    assert seen == [list(city_first), list(country_first)]


def test_tool_defaults_of_different_json_types_not_served_from_cache() -> None:
    """A tool default that is an object and one that is a list of the same
    pairs are different requests: the second must reach the upstream, and a
    repeat of the first still hits its own entry."""
    seen: list[object] = []

    def tools(default: object) -> list[dict]:
        schema = {
            "type": "object",
            "properties": {"config": {"type": "object", "default": default}},
        }
        return [{"name": "lookup", "description": "Look up a value", "input_schema": schema}]

    with _make_cached_proxy_client() as client:
        proxy = client.app.state.proxy

        async def _fake_retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            seen.append(body["tools"][0]["input_schema"]["properties"]["config"]["default"])
            return httpx.Response(
                200,
                json={
                    "id": f"msg_{len(seen)}",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "text", "text": f"resp-{len(seen)}"}],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            )

        proxy._retry_request = _fake_retry
        headers = {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}

        def body(default: object) -> dict:
            request = _body("You are helpful.")
            request["tools"] = tools(default)
            return request

        as_object = {"properties": {"a": 1}}
        as_pairs = {"properties": [["a", 1]]}
        responses = [
            client.post("/v1/messages", headers=headers, json=body(default))
            for default in (as_object, as_pairs, as_object)
        ]

    assert [r.status_code for r in responses] == [200] * 3
    assert [_text(r) for r in responses] == ["resp-1", "resp-2", "resp-1"]
    assert seen == [as_object, as_pairs]
