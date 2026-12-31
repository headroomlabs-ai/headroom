"""Context mode: nothing kept for retrieval, dead references replaced, opt-in late copy."""

from __future__ import annotations

import gc
import hashlib
import json
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import StreamingResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402

from headroom.cache.compression_store import (  # noqa: E402
    CompressionEntry,
    get_compression_store,
    reset_compression_store,
)
from headroom.ccr import context_mode  # noqa: E402
from headroom.ccr.dead_ids import NOTICE, drop_dead_references  # noqa: E402
from headroom.ccr_files import mcp_retrieval_wanted  # noqa: E402
from headroom.exceptions import StorageError  # noqa: E402
from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig  # noqa: E402

ORIGINAL = "canary-7f3a line\n" * 300
KEY = hashlib.sha256(ORIGINAL.encode()).hexdigest()[:24]
DEAD = "0123456789abcdef01234567"
#: Requests whose cuts only a copy can give back.
NEEDS_COPY = [
    {"previous_response_id": "r"},
    {"tools": [{"name": "mcp__headroom__headroom_retrieve"}]},
]


def _marker(key: str) -> str:
    return f"[9 lines compressed to 1. Retrieve more: hash={key}]"


@pytest.fixture(autouse=True)
def _context_mode(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "context")
    reset_compression_store()
    context_mode.SAVED.clear()
    yield
    context_mode.SAVED.clear()
    reset_compression_store()


def _run(body: dict, reply: list[str] | None = None, store_text: str = ORIGINAL) -> dict:
    """One request that tries to cut ``store_text``, then streams ``reply``."""
    seen: dict = {}

    async def handler(request: Request):
        raw = await request.body()
        context_mode.note_request(raw, json.loads(raw))
        store = get_compression_store()
        try:
            seen["key"] = store.store(store_text, "short")
        except StorageError:
            seen["refused"] = True
        else:
            seen["retrieved"] = store.retrieve(seen["key"]).original_content
            context_mode.note_markers([seen["key"]])

        async def chunks():
            for piece in reply or ["ok"]:
                event = {"type": "content_block_delta", "delta": {"text": piece}}
                yield f"data: {json.dumps(event)}\n\n".encode()

        return StreamingResponse(chunks(), media_type="text/event-stream")

    app = Starlette(routes=[Route("/v1/messages", handler, methods=["POST"])])
    TestClient(context_mode.ContextMiddleware(app)).post("/v1/messages", json=body)
    return seen


def _request(**extra) -> dict:
    return {"messages": [{"role": "user", "content": ORIGINAL}], **extra}


def test_the_original_comes_from_the_request_and_nothing_is_kept() -> None:
    assert _run(_request(), reply=[KEY])["retrieved"] == ORIGINAL
    assert not get_compression_store().exists(KEY)
    gc.collect()
    held = [o for o in gc.get_objects() if type(o).__name__ == "CompressionEntry"]
    assert not [e for e in held if "canary-7f3a" in e.original_content]


def test_text_the_request_cannot_give_back_is_not_cut() -> None:
    assert _run(_request(), store_text="something the client never sent\n" * 40) == {
        "refused": True
    }


def test_server_side_history_is_not_cut_without_the_late_copy(monkeypatch) -> None:
    assert _run(_request(previous_response_id="resp_1")) == {"refused": True}

    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    _run(_request(previous_response_id="resp_1"))
    assert get_compression_store().retrieve(KEY).original_content == ORIGINAL


@pytest.mark.parametrize("extra", NEEDS_COPY)
def test_what_needs_a_copy_is_cut_only_when_all_copies_fit(monkeypatch, extra: dict) -> None:
    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    monkeypatch.setenv("HEADROOM_CCR_COPY_MAX_BYTES", "10")
    assert _run(_request(**extra)) == {"refused": True}

    monkeypatch.setenv("HEADROOM_CCR_COPY_MAX_BYTES", str(len(ORIGINAL) + 10))
    second = "another output\n" * 300
    body = {"messages": [{"role": "user", "content": t} for t in (ORIGINAL, second)], **extra}
    token = context_mode._state.set(context_mode.RequestState(path="/v1/responses"))
    try:
        context_mode.note_request(json.dumps(body).encode(), body)
        store = get_compression_store()
        store.store(ORIGINAL, "short")
        with pytest.raises(StorageError):
            store.store(second, "short")
    finally:
        context_mode._state.reset(token)
    assert context_mode.SAVED.keys() == [KEY]


@pytest.mark.parametrize("extra", NEEDS_COPY)
def test_a_cut_does_not_evict_a_copy_an_earlier_request_needs(monkeypatch, extra: dict) -> None:
    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    monkeypatch.setenv("HEADROOM_CCR_COPY_MAX_BYTES", str(len(ORIGINAL) + 10))
    _run(_request(previous_response_id="r1"))
    second = "another output\n" * 300
    later = {"messages": [{"role": "user", "content": second}], **extra}
    assert _run(later, store_text=second) == {"refused": True}
    assert get_compression_store().retrieve(KEY).original_content == ORIGINAL


@pytest.mark.parametrize("extra", NEEDS_COPY)
def test_a_copys_time_starts_when_the_turn_ends(monkeypatch, extra: dict) -> None:
    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    put, saves = context_mode.SAVED.put, []
    monkeypatch.setattr(
        context_mode.SAVED, "put", lambda key, *a, **kw: (saves.append(key), put(key, *a, **kw))[1]
    )
    _run(_request(**extra))
    assert saves == [KEY, KEY]  # before the cut, and after the reply


def test_late_copy_saves_an_id_the_model_wrote_across_two_chunks(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    _run(_request())
    assert context_mode.SAVED.keys() == []

    _run(_request(), reply=[f"see {KEY[:7]}", f"{KEY[7:]} later"])
    assert context_mode.SAVED.keys() == [KEY]

    monkeypatch.setenv("HEADROOM_STATE", "none")
    context_mode.SAVED.clear()
    _run(_request(), reply=[KEY])
    assert context_mode.SAVED.keys() == []


def test_late_copy_saves_a_cut_no_marker_scan_reported(monkeypatch) -> None:
    """The Responses handler injects its tool without scanning for markers."""
    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    monkeypatch.setattr(context_mode, "note_markers", lambda hashes: None)
    _run(_request(), reply=[f"see {KEY}"])
    assert context_mode.SAVED.keys() == [KEY]


def test_a_copy_that_does_not_fit_is_refused_and_protected_ones_stay(monkeypatch) -> None:
    def entry(text: str) -> CompressionEntry:
        return CompressionEntry(
            hash=text[:12],
            original_content=text,
            compressed_content="short",
            original_tokens=0,
            compressed_tokens=0,
            original_item_count=0,
            compressed_item_count=0,
            tool_name=None,
            tool_call_id=None,
            query_context=None,
            created_at=time.time(),
        )

    monkeypatch.setenv("HEADROOM_CCR_COPY_MAX_BYTES", "250")
    saved = context_mode.SavedCopy()
    assert not saved.put("big", entry("b" * 300))
    assert saved.put("one", entry("1" * 100)) and saved.put("two", entry("2" * 100))
    assert not saved.put("three", entry("3" * 100), protect={"one", "two"})
    assert saved.keys() == ["one", "two"]
    assert saved.put("three", entry("3" * 100), protect={"one"})
    assert saved.keys() == ["one", "three"]


def test_messages_the_caller_pinned_are_not_rewritten() -> None:
    dead = {"role": "user", "content": _marker(DEAD)}
    body = {"messages": [dict(dead), dict(dead)], "config": {"frozen_message_count": 1}}
    assert drop_dead_references(body) == 1
    assert [m["content"] for m in body["messages"]] == [_marker(DEAD), NOTICE]


def test_an_explicit_backend_setting_wins(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    assert not context_mode.context_mode()


def test_only_complete_unanswerable_references_are_replaced() -> None:
    summary = f"see {_marker(DEAD)} and <<ccr:0123456789ab 4_rows_offloaded>> at commit {DEAD}"
    docs = f"markers look like `{_marker(DEAD)}`"
    body = {"messages": [{"role": "user", "content": summary}, {"role": "user", "content": docs}]}

    assert drop_dead_references(body) == 1
    assert body["messages"][0]["content"] == f"see {NOTICE} and {NOTICE} at commit {DEAD}"
    assert body["messages"][1]["content"] == docs


def test_the_diff_compressors_hint_is_replaced_too() -> None:
    hint = f"[100 lines compressed to 10. Retrieve full diff: hash={DEAD}]"
    saved = [json.dumps({"out": f"+ new line\n{hint}", "footer": hint}), f"+ new line\n+{hint}"]
    texts = [hint, f"+ new line\n{hint}", f"Earlier diff: {hint} was fine", *saved]
    body = {"messages": [{"role": "user", "content": text} for text in texts]}
    assert drop_dead_references(body) == 3
    replaced = [text.replace(hint, NOTICE) for text in texts[:3]]
    assert [m["content"] for m in body["messages"]] == [*replaced, *saved]


def test_decisions_do_not_change_as_the_history_grows() -> None:
    messages = [
        {"role": "user", "content": _marker(KEY)},  # before its original: dead for good
        {"role": "user", "content": ORIGINAL},
        {"role": "assistant", "content": _marker(KEY)},
    ]
    seen: list = []
    for end in range(1, len(messages) + 1):
        body = {"messages": json.loads(json.dumps(messages[:end]))}
        drop_dead_references(body)
        assert body["messages"][: len(seen)] == seen
        seen = body["messages"]
    assert [m["content"] for m in seen] == [NOTICE, ORIGINAL, _marker(KEY)]
    server_side = {"previous_response_id": "r", "input": [{"content": _marker(DEAD)}]}
    assert drop_dead_references(server_side) == 0


def test_without_a_request_nothing_is_cut() -> None:
    with pytest.raises(StorageError):
        get_compression_store().store(ORIGINAL, "short")


def test_rows_are_not_dropped_without_a_request_to_read_them_back_from() -> None:
    """WebSocket traffic has no request state, so nothing it loses can be fetched."""
    rows = json.dumps([f"Record {i}: owner=account-{i}, some unique text" for i in range(200)])
    config = SmartCrusherConfig(max_items_after_crush=12)
    result = SmartCrusher(config, with_compaction=False).crush(rows)
    assert result.compressed == rows and not result.was_modified


def test_reused_results_and_own_tools_follow_the_same_rules(monkeypatch) -> None:
    live: list = []

    def probe(extra: dict) -> None:
        state = context_mode.RequestState()
        token = context_mode._state.set(state)
        body = _request(**extra)
        context_mode.note_request(json.dumps(body).encode(), body)
        live.append(context_mode.ContextBackend().live(KEY))
        context_mode._state.reset(token)

    probe({})
    probe({"previous_response_id": "resp_1"})
    probe({"tools": [{"name": "mcp__headroom__headroom_retrieve"}]})
    assert live == [True, False, False]


def test_signed_blocks_are_never_rewritten() -> None:
    blocks = [
        {"type": "thinking", "thinking": _marker(DEAD), "signature": "sig"},
        {"text": _marker(DEAD), "thoughtSignature": "sig"},
    ]
    body = {"messages": [{"role": "assistant", "content": json.loads(json.dumps(blocks))}]}

    assert drop_dead_references(body) == 0
    assert body["messages"][0]["content"] == blocks


@pytest.mark.parametrize(
    "path, extra, cut",
    [
        ("/v1/messages", {}, True),
        ("/v1/compress", {}, False),
        ("/v1/compress", {"gateway": {"turn_id": "t1"}, "config": {"mode": "ccr"}}, True),
    ],
)
def test_compression_only_calls_are_not_cut(path: str, extra: dict, cut: bool) -> None:
    token = context_mode._state.set(context_mode.RequestState(path=path))
    body = _request(**extra)
    context_mode.note_request(json.dumps(body).encode(), body)
    entry = get_compression_store()
    try:
        entry.store(ORIGINAL, "short")
        stored = True
    except StorageError:
        stored = False
    context_mode._state.reset(token)
    assert stored is cut


def test_a_bypassed_request_gets_no_state() -> None:
    seen: list = []

    async def handler(request: Request):
        seen.append(context_mode.current())
        return StreamingResponse(iter([b"ok"]))

    app = Starlette(routes=[Route("/v1/messages", handler, methods=["POST"])])
    TestClient(context_mode.ContextMiddleware(app)).post(
        "/v1/messages", json={}, headers={"x-headroom-bypass": "true"}
    )
    assert seen == [None]


def test_expired_copies_are_freed_without_being_read(monkeypatch) -> None:
    monkeypatch.setenv("HEADROOM_CCR_COPY", "late")
    _run(_request(), reply=[KEY])
    assert context_mode.SAVED.keys() == [KEY]

    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + context_mode.DEFAULT_COPY_TTL_SECONDS + 1)
    context_mode.SAVED.purge()
    assert context_mode.SAVED.keys() == []


@pytest.mark.parametrize("setting, kept", [("", True), ("context", False)])
def test_by_default_callers_that_cannot_read_the_request_keep_a_copy(
    monkeypatch, setting: str, kept: bool
) -> None:
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", setting)
    monkeypatch.setattr(context_mode, "_in_proxy", True)
    for body, path in [
        (_request(tools=[{"name": "mcp__headroom__headroom_retrieve"}]), "/v1/messages"),
        (_request(), "/v1/compress"),
        (_request(tools=[{"name": "headroom_retrieve"}]), "/v1/messages"),  # a plugin's own
    ]:
        context_mode.SAVED.clear()
        token = context_mode._state.set(context_mode.RequestState(path=path))
        context_mode.note_request(json.dumps(body).encode(), body)
        try:
            get_compression_store().store(ORIGINAL, "short")
        except StorageError:
            pass
        context_mode._state.reset(token)
        assert (context_mode.SAVED.keys() == [KEY]) is kept


@pytest.mark.parametrize("tool, cut", [("mcp__headroom__headroom_retrieve", False), ("", True)])
def test_a_caller_that_needs_a_copy_is_not_cut_when_it_does_not_fit(
    monkeypatch, tool: str, cut: bool
) -> None:
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "")
    monkeypatch.setenv("HEADROOM_CCR_COPY_MAX_BYTES", "100")
    monkeypatch.setattr(context_mode, "_in_proxy", True)
    seen = _run(_request(tools=[{"name": tool}]))
    assert ("refused" not in seen) is cut


def test_a_batch_is_not_cut_because_its_results_come_in_another_request() -> None:
    batch = {"requests": [{"custom_id": "a", "params": _request()}]}
    assert _run(batch) == {"refused": True}


def test_by_default_rows_dropped_without_a_request_are_copied(monkeypatch) -> None:
    """WebSocket traffic has no request state; its copy is all there is."""
    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "")
    monkeypatch.setattr(context_mode, "_in_proxy", True)
    rows = [f"Record {i}: owner=account-{i}, some unique text" for i in range(200)]
    config = SmartCrusherConfig(max_items_after_crush=12)
    result = SmartCrusher(config, with_compaction=False).crush(json.dumps(rows))
    key = result.compressed.split("<<ccr:")[1][:12]
    assert json.loads(get_compression_store().retrieve(key).original_content) == rows


def test_the_default_applies_to_proxy_processes_only(monkeypatch) -> None:
    monkeypatch.delenv("HEADROOM_CCR_RETRIEVAL", raising=False)
    monkeypatch.setattr(context_mode, "_in_proxy", False)
    assert context_mode.selected() and not context_mode.context_mode()
    assert not mcp_retrieval_wanted()

    monkeypatch.setenv("HEADROOM_CCR_RETRIEVAL", "store")
    monkeypatch.setattr(context_mode, "_in_proxy", True)
    assert not context_mode.context_mode() and mcp_retrieval_wanted()
