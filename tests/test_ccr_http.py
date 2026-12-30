"""Gateway retrieval tests with the real compression pipeline."""

import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app
from tests.test_ccr_files import output

AUTH = {"x-headroom-proxy-token": "test-service-secret"}
ALICE = {**AUTH, "x-headroom-user-id": "alice"}
BOB = {**AUTH, "x-headroom-user-id": "bob"}


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "http")
    monkeypatch.setenv("HEADROOM_CCR_HTTP_BASE_URL", "https://gateway.example")
    monkeypatch.setenv("HEADROOM_CCR_HTTP_DIR", str(tmp_path / "private"))
    monkeypatch.setenv("HEADROOM_PROXY_TOKEN", AUTH["x-headroom-proxy-token"])
    monkeypatch.setenv("HEADROOM_COMPRESS_ALLOW_REMOTE", "1")
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    return tmp_path / "private"


def app():
    return create_app(
        ProxyConfig(
            optimize=True,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
        )
    )


def publish(client, headers, **kwargs):
    response = client.post(
        "/v1/compress",
        headers=headers,
        json={
            "model": "gpt-4o",
            "config": {"mode": "ccr", "protect_recent": 0, **kwargs},
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": output()}],
            "gateway": {},
        },
    )
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    text = body["messages"][-1]["content"]
    assert not body["ccr_hashes"] and "headroom_retrieve" not in response.text
    assert body["ccr_retrieval"] == "http"
    assert "test-service-secret" not in response.text
    match = re.search(r"GET https://gateway.example(/v1/ccr/[0-9a-f]{64}\.json)", text)
    assert match, text[-400:]
    return match[1]


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5"])
def test_gateway_authorization(gateway, ip):
    with TestClient(app(), client=(ip, 5000), base_url="http://127.0.0.1") as client:
        for headers, status in [
            ({}, 401),
            (AUTH, 403),
            ({**AUTH, "x-headroom-user-id": "a,b"}, 403),
        ]:
            assert client.post("/v1/compress", json={}, headers=headers).status_code == status
        url = publish(client, ALICE, session_id="same")
        res = client.get(url, headers=ALICE)
        assert res.content == output().encode()
        assert "no-store" in res.headers["cache-control"]
        assert client.get(url + "?offset=8&limit=13", headers=ALICE).content == res.content[8:21]
        assert client.get(url + "?offset=-1", headers=ALICE).status_code == 422
        assert client.get(url, headers=BOB).status_code == 404
        assert client.get(url, headers=AUTH).status_code == 403
        assert client.get(url, headers={"x-headroom-user-id": "alice"}).status_code == 401
        assert (
            client.get(url, headers=[*ALICE.items(), ("x-headroom-user-id", "bob")]).status_code
            == 403
        )
        other = publish(client, BOB, session_id="same")
        assert url != other
        assert client.get(other, headers=ALICE).status_code == 404
        assert client.get(other, headers=BOB).content == res.content
        assert len(list(gateway.glob(".ccr-session-*"))) == 2


def test_expiry_and_symlink(gateway: Path):
    with TestClient(app()) as client:
        url = publish(client, ALICE)
        (path,) = gateway.glob("*.json")
        os.utime(path, (1, 1))
        assert client.get(url, headers=ALICE).status_code == 404
        assert not path.exists()
        path.symlink_to(__file__)
        assert client.get(url, headers=ALICE).status_code == 404


def test_configuration(gateway, monkeypatch):
    monkeypatch.delenv("HEADROOM_PROXY_TOKEN")
    with pytest.raises(ValueError, match="HEADROOM_PROXY_TOKEN"):
        app()
    monkeypatch.setenv("HEADROOM_CCR_HTTP_BASE_URL", "https://evil.example/$(cmd)")
    with pytest.raises(ValueError, match="BASE_URL"):
        app()


async def test_litellm_callback(gateway, caplog):
    import logging
    from types import SimpleNamespace

    import httpx

    from headroom.integrations.litellm_callback import HeadroomCallback

    callback = HeadroomCallback(
        sidecar_url="http://127.0.0.1", sidecar_token=AUTH["x-headroom-proxy-token"]
    )
    transport = httpx.ASGITransport(app=app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        caplog.set_level(logging.INFO, logger=HeadroomCallback.__module__)
        callback._client = client
        data = {
            "model": "gpt-4o",
            "user": "bob",
            "messages": [
                {"role": "tool", "tool_call_id": "c1", "content": output()},
                {"role": "user", "content": "Please summarize"},
            ],
        }
        await callback.async_pre_call_hook(data=data, call_type="acompletion")
        assert data["messages"][0]["content"] == output()
        await callback.async_pre_call_hook(
            user_api_key_dict=SimpleNamespace(user_id="auth0|alice"),
            data=data,
            call_type="acompletion",
        )
        first_text = data["messages"][0]["content"]
        first_match = re.search(
            r"GET https://gateway.example(/v1/ccr/[0-9a-f]{64}\.json)", first_text
        )
        assert first_match
        owner = {**AUTH, "x-headroom-user-id": "auth0|alice"}
        assert (await client.get(first_match[1], headers=owner)).content == output().encode()
        # Second pass: the client replays its history, raw tool output included,
        # so the sidecar compresses and publishes it again. It must yield the
        # same hint, and the URL must still restore every byte.
        compressed_passes = sum("Headroom Sidecar" in r.message for r in caplog.records)
        replay = {**data, "messages": [{**data["messages"][0], "content": output()}]}
        replay["messages"].append(data["messages"][1])
        await callback.async_pre_call_hook(
            user_api_key_dict=SimpleNamespace(user_id="auth0|alice"),
            data=replay,
            call_type="acompletion",
        )
        assert sum("Headroom Sidecar" in r.message for r in caplog.records) == (
            compressed_passes + 1
        ), "the second pass did not compress"
        assert replay["messages"][0]["content"] == first_text
        assert (await client.get(first_match[1], headers=owner)).content == output().encode()
        log = next(record for record in caplog.records if "Headroom Sidecar" in record.message)
        _, before, after, saved, percent, _ = log.args
        assert saved == before - after
        assert percent == pytest.approx(saved / before * 100)
        text = data["messages"][0]["content"]
        match = re.search(r"GET https://gateway.example(/v1/ccr/[0-9a-f]{64}\.json)", text)
        assert match, text[-200:]
        owner = {**AUTH, "x-headroom-user-id": "auth0|alice"}
        assert (await client.get(match[1], headers=owner)).content == output().encode()
        assert (await client.get(match[1], headers=ALICE)).status_code == 404
        assert (await client.get(match[1], headers=BOB)).status_code == 404


async def test_litellm_callback_keeps_originals_without_http_retrieval(gateway, monkeypatch):
    # HTTP retrieval rolled back on the sidecar: its CCR previews carry legacy
    # hashes the LiteLLM agent cannot retrieve, so the callback must not use them.
    from types import SimpleNamespace

    import httpx

    from headroom.integrations.litellm_callback import HeadroomCallback

    monkeypatch.delenv("HEADROOM_CCR_RETRIEVAL")
    callback = HeadroomCallback(
        sidecar_url="http://127.0.0.1", sidecar_token=AUTH["x-headroom-proxy-token"]
    )
    transport = httpx.ASGITransport(app=app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        callback._client = client
        data = {
            "model": "gpt-4o",
            "messages": [{"role": "tool", "tool_call_id": "c1", "content": output()}],
        }
        await callback.async_pre_call_hook(
            user_api_key_dict=SimpleNamespace(user_id="auth0|alice"),
            data=data,
            call_type="acompletion",
        )
        assert data["messages"][0]["content"] == output()
        assert callback.total_tokens_saved == 0


async def test_litellm_callback_never_uses_a_legacy_function_result_marker(gateway):
    # The renderer rewrites role "tool" results only. A compressed legacy
    # role "function" result keeps its hash marker, so the sidecar must not
    # advertise HTTP retrieval and the callback must keep the original.
    from types import SimpleNamespace

    import httpx

    from headroom.integrations.litellm_callback import HeadroomCallback

    callback = HeadroomCallback(
        sidecar_url="http://127.0.0.1", sidecar_token=AUTH["x-headroom-proxy-token"]
    )
    transport = httpx.ASGITransport(app=app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        callback._client = client
        messages = [{"role": "function", "name": "run", "content": output()}]
        response = await client.post(
            "/v1/compress",
            headers=ALICE,
            json={
                "model": "gpt-4o",
                "config": {"mode": "ccr", "protect_recent": 0},
                "messages": messages,
                "gateway": {},
            },
        )
        body = response.json()
        assert body["tokens_saved"] > 0 and body["ccr_hashes"], body
        assert "ccr_retrieval" not in body

        data = {"model": "gpt-4o", "messages": [dict(m) for m in messages]}
        await callback.async_pre_call_hook(
            user_api_key_dict=SimpleNamespace(user_id="auth0|alice"),
            data=data,
            call_type="acompletion",
        )
        assert data["messages"][0]["content"] == output()


def _large_diff() -> str:
    hunks = []
    for f in range(40):
        body = "".join(f" ctx {f} {i}\n" for i in range(30))
        hunks.append(
            f"diff --git a/pkg/mod{f}.py b/pkg/mod{f}.py\n"
            f"--- a/pkg/mod{f}.py\n+++ b/pkg/mod{f}.py\n"
            f"@@ -1,32 +1,32 @@\n-old_value_{f} = 1\n+new_value_{f} = 2\n{body}"
        )
    return "".join(hunks)


async def test_litellm_callback_never_uses_a_diff_retrieval_reference(gateway):
    # The diff compressor emits its own "Retrieve full diff: hash=" reference,
    # which the file renderer does not turn into a gateway URL. The sidecar must
    # not advertise HTTP retrieval for it, and the callback must keep the original.
    from types import SimpleNamespace

    import httpx

    from headroom.integrations.litellm_callback import HeadroomCallback

    diff = _large_diff()
    callback = HeadroomCallback(
        sidecar_url="http://127.0.0.1", sidecar_token=AUTH["x-headroom-proxy-token"]
    )
    transport = httpx.ASGITransport(app=app())
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        callback._client = client
        messages = [{"role": "tool", "tool_call_id": "c1", "content": diff}]
        response = await client.post(
            "/v1/compress",
            headers=ALICE,
            json={
                "model": "gpt-4o",
                "config": {"mode": "ccr", "protect_recent": 0},
                "messages": messages,
                "gateway": {},
            },
        )
        body = response.json()
        compressed = body["messages"][0]["content"]
        assert "Retrieve full diff: hash=" in compressed, compressed[-300:]
        assert "ccr_retrieval" not in body

        data = {"model": "gpt-4o", "messages": [dict(m) for m in messages]}
        await callback.async_pre_call_hook(
            user_api_key_dict=SimpleNamespace(user_id="auth0|alice"),
            data=data,
            call_type="acompletion",
        )
        assert data["messages"][0]["content"] == diff


def test_prefix_replay_never_hands_one_user_another_users_link(gateway, monkeypatch):
    # The replay memo is keyed by tenant and credential, not by gateway user, so
    # it must never cache a tail carrying a link: Bob's earlier turn would reuse
    # Alice's link and his download would 404. (ReplayMemo.put skips any tail
    # with FILE_HINT_PREFIX, which the HTTP hint starts with.)
    import headroom.cache.prefix_replay as prefix_replay

    monkeypatch.setenv("HEADROOM_PREFIX_MODE", "replay")
    monkeypatch.setattr(prefix_replay, "_memo", None)
    first = [{"role": "tool", "tool_call_id": "c1", "content": output()}]
    later = [
        *first,
        {"role": "assistant", "content": "Read it."},
        {"role": "user", "content": "And next?"},
    ]
    with TestClient(app()) as client:
        for headers, messages in [(ALICE, first), (BOB, later)]:
            response = client.post(
                "/v1/compress",
                headers=headers,
                json={
                    "model": "gpt-4o",
                    "config": {"mode": "ccr", "protect_recent": 0},
                    "messages": messages,
                    "gateway": {},
                },
            )
            assert response.status_code == 200, response.text[:300]
        body = response.json()
        assert body["ccr_retrieval"] == "http"
        text = body["messages"][0]["content"]
        match = re.search(r"GET https://gateway.example(/v1/ccr/[0-9a-f]{64}\.json)", text)
        assert match, text[-400:]
        assert client.get(match[1], headers=BOB).content == output().encode()


def test_budget(gateway, monkeypatch):
    monkeypatch.setenv("HEADROOM_CCR_HTTP_MAX_BYTES", str(len(output().encode()) + 100))
    with TestClient(app()) as client:
        url = publish(client, ALICE)
        other = publish(client, BOB)
        assert client.get(url, headers=ALICE).status_code == 404
        assert client.get(other, headers=BOB).content == output().encode()


def test_usage_uses_authenticated_session_owner(gateway):
    with TestClient(app(), client=("127.0.0.1", 5000), base_url="http://127.0.0.1") as client:
        publish(client, ALICE, session_id="relay")
        body = {"session_id": "relay", "usage": {"cache_read_input_tokens": 100}}
        for headers, status in [({}, 401), (AUTH, 403), (BOB, 404), (ALICE, 200)]:
            assert client.post("/v1/usage", headers=headers, json=body).status_code == status


async def test_preview_and_publication_use_gateway_names(tmp_path: Path):
    # The hint must carry the handle a GET resolves, the manifest the disk key
    # that pins it, and a replayed turn must yield the same working URL.
    from types import SimpleNamespace

    from headroom.ccr_files import bind_file_session
    from headroom.ccr_http import GatewayRetrieval
    from tests.test_ccr_files import MARKER

    root = tmp_path / "private"
    files = GatewayRetrieval(
        root, Path("."), base_url="https://gateway.example", secret=b"s", max_bytes=62597
    )
    original = output()
    await bind_file_session(SimpleNamespace(file_retrieval=files), "chat-1")
    with files.bind_owner("alice-hash"):
        hints = [files.render(original, MARKER) for _ in range(2)]
    assert hints[0] == hints[1]
    match = re.search(r"GET https://gateway.example/v1/ccr/([0-9a-f]{64}\.json)", hints[0])
    assert match, hints[0]
    handle = match[1]
    assert files.read("alice-hash", handle, 0, None) == original.encode()
    assert files.read("bob-hash", handle, 0, None) is None
    (manifest,) = root.glob(".ccr-session-*")
    disk_key = files._filename("alice-hash", handle)
    assert manifest.read_text() == disk_key + "\n"
    assert [p.name for p in root.glob("*.json")] == [disk_key]


def _turn(shape, call_id, args, result):
    """One tool call and its result, as the client sends it in ``shape``."""
    if shape == "anthropic":
        return [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": call_id, "name": "sh", "input": args}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": call_id, "content": result}],
            },
        ]
    if shape == "chat":
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "sh", "arguments": json.dumps(args)},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call_id, "content": result},
        ]
    return [
        {"type": "function_call", "call_id": call_id, "name": "sh", "arguments": json.dumps(args)},
        {"type": "function_call_output", "call_id": call_id, "output": result},
    ]


def _results(shape, response):
    """The tool result texts in a /v1/compress response, in order."""
    body = response.json()
    if shape == "responses":
        items = body["body"]["input"]
        return [i["output"] for i in items if i.get("type") == "function_call_output"]
    if shape == "chat":
        return [m["content"] for m in body["messages"] if m["role"] == "tool"]
    return [
        b["content"]
        for m in body["messages"]
        if isinstance(m["content"], list)
        for b in m["content"]
        if b["type"] == "tool_result"
    ]


def _compress(client, shape, history, **config):
    key = "input" if shape == "responses" else "messages"
    response = client.post(
        "/v1/compress",
        headers=ALICE,
        json={
            "model": "claude-sonnet-4-5" if shape == "anthropic" else "gpt-4o",
            "config": {"mode": "ccr", "protect_recent": 0, **config},
            key: history,
            "gateway": {},
        },
    )
    assert response.status_code == 200, response.text[:300]
    return _results(shape, response)


URL = re.compile(r"https://gateway\.example(/v1/ccr/[0-9a-f]{64}\.(?:json|txt))")


def _log() -> str:
    """Plain lines, so a slice of it is as compressible as the whole."""
    lines = [
        f"2026-01-01T00:00:{i % 60:02d}Z INFO worker-{i % 5} processed batch {i} in {i % 900} ms"
        for i in range(1500)
    ]
    lines[700] = "2026-01-01T00:11:40Z ERROR worker-0 batch 700 failed: lease expired"
    return "\n".join(lines)


@pytest.mark.parametrize("prefix_mode", ["track", "replay"])
@pytest.mark.parametrize("session", [None, "s1"])
@pytest.mark.parametrize("part", ["whole", "slice"])
@pytest.mark.parametrize("shape", ["anthropic", "chat", "responses"])
def test_fetched_original_is_not_compressed_again(
    gateway, monkeypatch, shape, part, session, prefix_mode
):
    monkeypatch.setenv("HEADROOM_PREFIX_MODE", prefix_mode)
    config = {"session_id": session} if session else {}
    with TestClient(app()) as client:
        history = [{"role": "user", "content": "find the failing row"}]
        history += _turn(shape, "c1", {"cmd": "worker-log"}, _log())
        (hint,) = _compress(client, shape, history, **config)
        url = URL.search(hint)
        assert url, hint[-300:]

        # The agent follows the link with its own tool.
        query = "" if part == "whole" else f"?offset=200&limit={len(_log()) - 400}"
        fetched = client.get(url[1] + query, headers=ALICE).text
        command = {"cmd": f'curl -H "Authorization: $T" "{url[0]}{query}"'}
        history += _turn(shape, "c2", command, fetched)
        for turn in range(2):
            results = _compress(client, shape, history, **config)
            assert results == [hint, fetched], f"turn {turn}"
            history.append({"role": "assistant", "content": "looking"})
            history.append({"role": "user", "content": "continue"})


@pytest.mark.parametrize("shape", ["anthropic", "chat"])
def test_only_the_call_naming_this_gateway_is_exempt(gateway, shape):
    link = f"https://gateway.example/v1/ccr/{'a' * 64}.json"
    other = output().replace("healthy", "ready")
    with TestClient(app()) as client:
        history = []
        # Another host, a malformed handle, and a link only quoted by a result.
        for i, (args, result) in enumerate(
            [
                ({"url": link.replace("gateway.example", "evil.example")}, output()),
                ({"url": f"https://gateway.example/v1/ccr/{'a' * 63}.json"}, output()),
                ({"cmd": "cat notes"}, output().replace("healthy", link)),
                ({"url": link}, other),
            ]
        ):
            history += _turn(shape, f"c{i}", args, result)
        if shape == "chat":  # one assistant message with parallel calls
            calls = [m["tool_calls"][0] for m in history if m["role"] == "assistant"]
            history = [{"role": "assistant", "content": None, "tool_calls": calls}] + [
                m for m in history if m["role"] == "tool"
            ]
        *compressed, fetched = _compress(client, shape, history)
    assert fetched == other
    assert all(URL.search(text) and len(text) < len(other) for text in compressed)


def test_native_local_shell_fetch_is_not_compressed_again(gateway):
    with TestClient(app()) as client:
        history = _turn("responses", "c1", {"cmd": "worker-log"}, _log())
        (hint,) = _compress(client, "responses", history, session_id="s1")
        url = URL.search(hint)
        assert url, hint[-300:]
        call = {
            "type": "local_shell_call",
            "call_id": "c2",
            "action": {"type": "exec", "command": ["curl", url[0]]},
        }
        history += [call, {"type": "function_call_output", "call_id": "c2", "output": _log()}]
        assert _compress(client, "responses", history, session_id="s1") == [hint, _log()]
