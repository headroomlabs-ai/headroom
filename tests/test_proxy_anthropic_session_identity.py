"""Session identity of Anthropic requests through the real /v1/messages handler."""

from __future__ import annotations

import httpx
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from headroom.proxy.server import ProxyConfig, create_app

_MAIN_PROMPT = {"type": "text", "text": "You are Claude Code. " * 40}


def _billing(extra: str = "") -> dict:
    """Claude Code's attribution block, as it sends it ahead of the system prompt."""
    return {
        "type": "text",
        "text": f"x-anthropic-billing-header: cc_version=2.1.334.a1b; cc_entrypoint=cli;{extra}",
    }


def _make_client() -> TestClient:
    config = ProxyConfig(
        optimize=False,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        ccr_inject_tool=False,
        ccr_handle_responses=False,
        ccr_context_tracking=False,
        image_optimize=False,
    )
    return TestClient(create_app(config))


async def _ok_upstream(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001, ANN003, ANN201
    return httpx.Response(
        200,
        json={
            "id": "msg_session_identity",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    )


def test_cron_attribution_keeps_the_conversation_on_one_session_and_tracker() -> None:
    """A Claude Code turn started by a scheduled task adds ``cc_workload=cron;`` to
    the attribution block. It is the same conversation: the turn before and after
    must resolve to the same session id and prefix tracker, or the cron turn
    starts a fresh lineage at frozen=0 and re-writes the prompt cache."""
    resolved: list[tuple[str, object]] = []
    with _make_client() as client:
        proxy = client.app.state.proxy
        store = proxy.session_tracker_store
        real_resolve = store.resolve_tracker

        def _spy(session_id, provider, **kwargs):  # noqa: ANN001, ANN003, ANN202
            tracker = real_resolve(session_id, provider, **kwargs)
            resolved.append((session_id, tracker))
            return tracker

        store.resolve_tracker = _spy

        proxy._retry_request = _ok_upstream

        history: list[dict] = []
        turns = [("", "turn 1"), (" cc_workload=cron;", "scheduled check"), ("", "turn 3")]
        for extra, prompt in turns:
            history.append({"role": "user", "content": prompt})
            response = client.post(
                "/v1/messages",
                headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "system": [_billing(extra), _MAIN_PROMPT],
                    "messages": history,
                },
            )
            assert response.status_code == 200
            history.append({"role": "assistant", "content": f"reply to {prompt}"})

    assert len(resolved) == 3
    session_ids = {session_id for session_id, _ in resolved}
    assert len(session_ids) == 1, "the cron turn got its own session id"
    trackers = {id(tracker) for _, tracker in resolved}
    assert len(trackers) == 1, "the cron turn got its own prefix tracker"


def test_different_system_prompts_still_get_different_sessions() -> None:
    """Dropping the attribution block must not merge different conversations."""
    with _make_client() as client:
        store = client.app.state.proxy.session_tracker_store
        session_ids = []
        real_resolve = store.resolve_tracker

        def _spy(session_id, provider, **kwargs):  # noqa: ANN001, ANN003, ANN202
            session_ids.append(session_id)
            return real_resolve(session_id, provider, **kwargs)

        store.resolve_tracker = _spy

        client.app.state.proxy._retry_request = _ok_upstream

        for prompt in ("You are a Python expert.", "You are a Rust expert."):
            response = client.post(
                "/v1/messages",
                headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "system": [_billing(), {"type": "text", "text": prompt}],
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert response.status_code == 200

    assert len(session_ids) == 2
    assert session_ids[0] != session_ids[1]
