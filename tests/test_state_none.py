"""HEADROOM_STATE=none: no prompt content outlives the request that carried it.

Two turns of one conversation go through the real Anthropic handler against a
stub upstream. Afterwards every per-session and process-wide store that keeps
content between requests is searched for a canary planted in the prompt. The
control runs the same turns under ``full`` and finds the canary, so the search
is known to reach the stores.
"""

from __future__ import annotations

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from headroom import paths
from headroom.exceptions import ConfigurationError
from headroom.proxy import tool_schema_compaction
from headroom.proxy.server import ProxyConfig, create_app

CANARY = "CANARY-7f3a91-do-not-retain"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("HEADROOM_WORKSPACE_DIR", str(tmp_path / "ws"))
    for name in (
        "HEADROOM_STATE",
        "HEADROOM_STATELESS",
        "HEADROOM_COMPRESS_SESSION_STORE",
        "HEADROOM_CODEX_WIRE_DEBUG",
        "HEADROOM_PROBE_RECORD_DIR",
        "HEADROOM_CCR_BACKEND",
        "HEADROOM_CCR_RETRIEVAL",
        "HEADROOM_LOG_PAYLOAD_PREVIEW",
    ):
        monkeypatch.delenv(name, raising=False)
    paths.set_process_stateless(False)
    tool_schema_compaction._compaction_cache.clear()
    yield
    paths.set_process_stateless(False)


def _config(log_requests: bool = False) -> ProxyConfig:
    return ProxyConfig(
        mode="token",
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=log_requests,
        ccr_inject_tool=False,
        image_optimize=False,
    )


def _turns() -> list[list[dict]]:
    log = "\n".join(
        f"2026-12-16 10:00:{i % 60:02d} INFO worker-{i % 4} processed batch {i} ok {CANARY}"
        for i in range(1500)
    )
    first = [
        {"role": "user", "content": f"Look at this. {CANARY}"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "cat log"}}
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": log}],
        },
    ]
    second = first + [
        {"role": "assistant", "content": "Read it."},
        {"role": "user", "content": f"And now? {CANARY}"},
    ]
    return [first, second]


_TOOL = {
    "name": "Bash",
    "description": f"Run a command. {CANARY}",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "the command", "title": "Cmd"}},
        "required": ["command"],
        "additionalProperties": False,
    },
}


def _drive_two_turns(config: ProxyConfig | None = None, sent: list | None = None):
    client = TestClient(create_app(config or _config()))
    with client:
        proxy = client.app.state.proxy

        async def upstream(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001, ANN003
            if sent is not None:
                sent.append(body["messages"])
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 50,
                        "output_tokens": 2,
                        "cache_read_input_tokens": 4000,
                        "cache_creation_input_tokens": 1000,
                    },
                },
            )

        proxy._retry_request = upstream
        for messages in _turns():
            response = client.post(
                "/v1/messages",
                headers={"x-api-key": "sk-test", "x-headroom-session-id": "s1"},
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 16,
                    "messages": messages,
                    "tools": [_TOOL],
                },
            )
            assert response.status_code == 200, response.text
            assert response.json()["content"][0]["text"] == "ok"
        return proxy


def _retained_content(proxy) -> str:
    store = proxy.session_tracker_store
    held = [
        [t._last_original_messages, t._last_forwarded_messages, t._turn_states]
        for t in store._trackers.values()
    ]
    held += [store._lineages, list(store._lineage_history.values())]
    held.append(list(proxy._compression_caches.values()))
    held.append(dict(tool_schema_compaction._compaction_cache))
    if proxy.cache is not None:
        held.append(proxy.cache._cache)
    for transform in proxy.anthropic_pipeline.transforms:
        cache = getattr(transform, "_cache", None)
        if cache is not None and hasattr(cache, "_results"):
            held.append(list(cache._results.values()))
    return repr(held)


def test_state_none_keeps_no_prompt_content_between_requests(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "none")
    proxy = _drive_two_turns()

    assert proxy.config.stateless is True
    assert proxy.cache is None
    assert proxy._compression_caches == {}
    assert CANARY not in _retained_content(proxy)
    # The Responses unit cache sits above the router; it must not keep units either.
    proxy._store_openai_responses_cached_unit("unit", CANARY)
    assert proxy._get_openai_responses_cached_unit("unit") is None


def test_state_none_resends_previous_turn_bytes(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "none")
    sent: list = []
    config = _config()
    config.mode = "cache"  # the CLI default
    config.ccr_inject_tool = True  # lossy cuts need the retrieval tool
    _drive_two_turns(config, sent=sent)

    first, second = sent
    assert first != _turns()[0]  # compressed
    assert second[: len(first)] == first


def test_state_none_compress_keeps_a_callers_pinned_prefix(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "none")
    client = TestClient(
        create_app(_config()), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    )
    pinned = _turns()[0]  # holds a log that compression would otherwise cut
    messages = pinned + [{"role": "user", "content": "next"}]
    with client:
        body = client.post(
            "/v1/compress",
            json={
                "model": "claude-sonnet-4-5",
                "messages": messages,
                "config": {"frozen_message_count": len(pinned)},
            },
        ).json()

    assert body["messages"][: len(pinned)] == pinned


def test_state_full_keeps_session_memory():
    proxy = _drive_two_turns()

    assert CANARY in _retained_content(proxy)


def test_state_none_refuses_the_shared_session_store(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "none")
    monkeypatch.setenv("HEADROOM_COMPRESS_SESSION_STORE", "redis://127.0.0.1:1/0")

    with pytest.raises(ConfigurationError, match="HEADROOM_COMPRESS_SESSION_STORE"):
        create_app(_config())


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("HEADROOM_CODEX_WIRE_DEBUG", "1"),
        ("HEADROOM_PROBE_RECORD_DIR", "/tmp/probe"),
        ("HEADROOM_CCR_BACKEND", "redis"),
        ("HEADROOM_CCR_RETRIEVAL", "file"),
        ("HEADROOM_LOG_PAYLOAD_PREVIEW", "1"),
    ],
)
@pytest.mark.parametrize("level", ["no_content", "none"])
def test_restricted_levels_refuse_settings_that_keep_content(monkeypatch, level, name, value):
    monkeypatch.setenv("HEADROOM_STATE", level)
    monkeypatch.setenv(name, value)

    with pytest.raises(ConfigurationError, match=name):
        create_app(_config())


def test_state_none_refuses_logging_messages(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "none")
    config = _config()
    config.log_full_messages = True

    with pytest.raises(ConfigurationError, match="HEADROOM_LOG_MESSAGES"):
        create_app(config)


@pytest.mark.parametrize("value", ["content_free", "partial"])
def test_unknown_state_level_is_rejected(monkeypatch, value):
    monkeypatch.setenv("HEADROOM_STATE", value)

    with pytest.raises(ConfigurationError, match="full, no_content, none"):
        create_app(_config())
    assert paths.retains_content() is False  # a typo fails closed


@pytest.mark.parametrize("level", ["no_content", "none"])
def test_run_server_refuses_state_conflict_before_forking_workers(monkeypatch, capsys, level):
    from headroom.proxy import server

    monkeypatch.setenv("HEADROOM_STATE", level)
    monkeypatch.setenv("HEADROOM_CODEX_WIRE_DEBUG", "1")
    forked = []
    monkeypatch.setattr(server, "_run_uvicorn", lambda *a, **k: forked.append(a))

    with pytest.raises(SystemExit) as exit_info:
        server.run_server(_config(), workers=2)

    assert exit_info.value.code == 2
    assert forked == []
    assert "HEADROOM_CODEX_WIRE_DEBUG" in capsys.readouterr().err


def test_state_no_content_keeps_session_memory_but_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("HEADROOM_STATE", "no_content")
    proxy = _drive_two_turns(_config(log_requests=True))

    # Cache stability kept: the session tracker still holds the transcript.
    assert CANARY in _retained_content(proxy)
    assert proxy.config.stateless is True
    assert proxy.cache is None
    assert CANARY not in repr(list(proxy.logger._logs))
    written = [p for p in (tmp_path / "ws").rglob("*") if p.is_file()]
    assert not any(CANARY.encode() in p.read_bytes() for p in written), written


def test_state_no_content_allows_background_compression(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "no_content")
    monkeypatch.setenv("HEADROOM_BACKGROUND_COMPRESSION", "1")

    create_app(_config())


@pytest.mark.parametrize("level", ["no_content", "none"])
def test_app_factory_writes_no_runtime_log(monkeypatch, tmp_path, level):
    monkeypatch.setenv("HEADROOM_STATE", level)

    with TestClient(create_app()):
        pass

    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


@pytest.mark.parametrize("level", ["no_content", "none"])
def test_restricted_levels_write_no_request_log_from_an_embedded_config(
    monkeypatch, tmp_path, level
):
    """A config built in code (or from JSON) keeps its log_file; the level still wins."""
    monkeypatch.setenv("HEADROOM_STATE", level)
    config = _config(log_requests=True)
    config.log_file = str(tmp_path / "requests.jsonl")

    proxy = _drive_two_turns(config)

    assert proxy.logger is not None and len(proxy.logger._logs) == 2
    assert not (tmp_path / "requests.jsonl").exists()


def test_state_none_usage_relay_answers_a_live_session(monkeypatch):
    monkeypatch.setenv("HEADROOM_STATE", "none")
    client = TestClient(
        create_app(_config()), base_url="http://127.0.0.1", client=("127.0.0.1", 12345)
    )
    with client:
        compressed = client.post(
            "/v1/compress",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": f"hello {CANARY}"}],
                "config": {"session_id": "conv-8f1c"},
            },
        )
        assert compressed.status_code == 200, compressed.text

        relayed = client.post(
            "/v1/usage",
            json={"session_id": "conv-8f1c", "usage": {"cache_read_input_tokens": 11800}},
        )

    assert relayed.status_code == 200, relayed.text
    assert relayed.json()["applied"] is False
    assert relayed.json()["reason"] == "prefix_replay"
