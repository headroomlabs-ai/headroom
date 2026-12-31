"""headroom_retrieve answers from the request's own history before the store.

Clients resend the uncompressed conversation every turn, so the original behind
a marker is in the request even when no stored copy survives: a restart, a TTL
expiry, another replica, or a deployment that retains nothing. Every test here
empties the store between compression and retrieval.
"""

from __future__ import annotations

import gc
import hashlib
import json
import re
import weakref
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from headroom.cache.backends import InMemoryBackend  # noqa: E402
from headroom.cache.compression_store import (  # noqa: E402
    get_compression_store,
    reset_compression_store,
)
from headroom.ccr.history_index import HistoryIndex  # noqa: E402
from headroom.ccr.response_handler import CCRResponseHandler  # noqa: E402
from headroom.proxy.server import ProxyConfig, create_app  # noqa: E402

LOGS = (
    "\n".join(
        f"2026-12-16T10:{i // 60:02d}:{i % 60:02d} INFO worker-{i % 7} processed job {i} "
        f"in {(i * 37) % 900}ms status=ok"
        for i in range(600)
    )
    + "\nERROR worker-3 failed job 9999: timeout"
)
MARKER = re.compile(r"(?:hash=|<<ccr:)([0-9a-f]{24})")


@pytest.fixture(autouse=True)
def _store():
    reset_compression_store()
    get_compression_store(backend=InMemoryBackend())
    yield
    reset_compression_store()


def _anthropic_history(*, with_logs: bool = True) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "why did job 9999 fail?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_1",
                    "content": LOGS if with_logs else "(output removed)",
                }
            ],
        },
        {"role": "assistant", "content": "Looking."},
        {"role": "user", "content": "show me the full log line for job 9999"},
    ]


def _anthropic_reply(content: list[dict[str, Any]], stop_reason: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def _anthropic_turns_with_an_emptied_store() -> tuple[Any, list[dict[str, Any]]]:
    """Two turns through the proxy; the store is emptied after each send."""
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        memory_enabled=False,
        image_optimize=False,
        ccr_inject_tool=True,
        ccr_handle_responses=True,
        ccr_context_tracking=False,
    )
    sent: list[dict[str, Any]] = []

    def upstream(body: dict[str, Any]) -> httpx.Response:
        # Nothing survives past compression: as after a restart, a TTL expiry
        # or with the continuation served by another replica.
        sent.append(body)
        get_compression_store().clear()
        if len(sent) == 1:
            return httpx.Response(
                200, json=_anthropic_reply([{"type": "text", "text": "ok"}], "end_turn")
            )
        if len(sent) == 2:
            hash_key = MARKER.search(json.dumps(body["messages"])).group(1)
            call = {
                "type": "tool_use",
                "id": "toolu_r",
                "name": "headroom_retrieve",
                "input": {"hash": hash_key},
            }
            return httpx.Response(200, json=_anthropic_reply([call], "tool_use"))
        return httpx.Response(
            200, json=_anthropic_reply([{"type": "text", "text": "found it"}], "end_turn")
        )

    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy

        async def _retry(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001
            return upstream(body)

        async def _post(url, *, content=None, headers=None, timeout=None):  # noqa: ANN001
            return upstream(json.loads(content))

        proxy._retry_request = _retry  # type: ignore[assignment]
        proxy.http_client.post = _post  # type: ignore[assignment]
        headers = {"x-api-key": "k", "anthropic-version": "2023-06-01"}
        base = {"model": "claude-sonnet-4-6", "max_tokens": 256}
        turn1 = client.post(
            "/v1/messages", json={**base, "messages": _anthropic_history()[:3]}, headers=headers
        )
        turn2 = client.post(
            "/v1/messages", json={**base, "messages": _anthropic_history()}, headers=headers
        )
    assert turn1.status_code == 200, turn1.text
    return turn2, sent


def test_proxy_serves_retrieval_from_history_after_the_store_is_emptied() -> None:
    turn2, sent = _anthropic_turns_with_an_emptied_store()

    assert turn2.status_code == 200, turn2.text
    assert turn2.json()["content"][0]["text"] == "found it"
    tool_result = sent[2]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "toolu_r"
    assert json.loads(tool_result["content"])["original_content"] == LOGS


def test_gemini_retrieval_finds_the_joined_text_of_two_parts() -> None:
    """Gemini joins a content's text parts with a newline before compressing.

    The raw body holds the parts apart, so the continuation must search the
    normalized messages too or the joined original reads as missing.
    """
    from types import SimpleNamespace

    first, second = LOGS[:5000], LOGS[5000:]
    joined = first + "\n" + second
    hash_key = hashlib.sha256(joined.encode()).hexdigest()[:24]
    config = ProxyConfig(
        optimize=True,
        cache_enabled=False,
        rate_limit_enabled=False,
        cost_tracking_enabled=False,
        log_requests=False,
        memory_enabled=False,
        image_optimize=False,
        ccr_inject_tool=True,
        ccr_handle_responses=True,
        ccr_context_tracking=False,
    )
    sent: list[dict[str, Any]] = []

    def _apply(**kwargs: Any) -> SimpleNamespace:
        messages = [
            {**m, "content": f"[logs compressed <<ccr:{hash_key}>>]"}
            if m.get("content") == joined
            else m
            for m in kwargs["messages"]
        ]
        return SimpleNamespace(
            messages=messages,
            transforms_applied=["fake:ccr"],
            timing={},
            tokens_before=1000,
            tokens_after=10,
            waste_signals=None,
        )

    def _provider(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            part = {"functionCall": {"name": "headroom_retrieve", "args": {"hash": hash_key}}}
        else:
            part = {"text": "found it"}
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"role": "model", "parts": [part]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2},
            },
        )

    body = {
        "contents": [
            {"role": "user", "parts": [{"text": first}, {"text": second}]},
            {"role": "model", "parts": [{"text": "Looking."}]},
            {"role": "user", "parts": [{"text": "show me the line for job 9999"}]},
        ]
    }
    with TestClient(create_app(config)) as client:
        proxy = client.app.state.proxy
        proxy.openai_pipeline.apply = _apply
        proxy.http_client = httpx.AsyncClient(transport=httpx.MockTransport(_provider))
        response = client.post("/v1beta/models/gemini-2.5-flash:generateContent?key=k", json=body)

    assert response.status_code == 200, response.text[:300]
    declared = [
        fn["name"] for tool in sent[0].get("tools", []) for fn in tool["functionDeclarations"]
    ]
    assert "headroom_retrieve" in declared
    replies = [
        part["functionResponse"]["response"]
        for content in sent[1]["contents"]
        for part in content["parts"]
        if "functionResponse" in part
    ]
    assert replies[0].get("original_content") == joined, replies[0]


def _retrieve(history: Any, hash_key: str) -> dict[str, Any]:
    call = {"type": "tool_use", "id": "t", "name": "headroom_retrieve", "input": {"hash": hash_key}}
    tool_result = CCRResponseHandler().serve_withheld_retrievals([call], history=history)[0]
    return json.loads(tool_result["content"])


def test_a_block_the_client_dropped_is_reported_as_no_longer_available() -> None:
    hash_key = get_compression_store().store(LOGS, "elided")
    get_compression_store().clear()

    result = _retrieve(_anthropic_history(with_logs=False), hash_key)

    assert "original_content" not in result
    assert "no longer available" in result["history"]


def test_the_store_still_answers_when_history_lacks_the_original() -> None:
    hash_key = get_compression_store().store(LOGS, "elided")

    result = _retrieve(_anthropic_history(with_logs=False), hash_key)

    assert result["original_content"] == LOGS


def test_a_marker_the_history_answers_counts_as_owned_without_the_store() -> None:
    from headroom.ccr.history_index import HistoryIndex
    from headroom.ccr.tool_injection import CCRToolInjector

    ours = get_compression_store().store(LOGS, "elided")
    get_compression_store().clear()
    foreign = "f" * 24
    injector = CCRToolInjector(provider="anthropic", inject_tool=False)
    injector.scan_for_markers(
        [{"role": "user", "content": f"<<ccr:{ours}>> and <<ccr:{foreign}>>"}]
    )

    kept = injector.verify_ownership(history=HistoryIndex(_anthropic_history()))

    assert kept == [ours]


class _NoStore:
    def exists(self, hash_key: str) -> bool:
        return False


def _ownership_with_failing_history(history: Any) -> list[str]:
    from headroom.ccr.tool_injection import CCRToolInjector

    injector = CCRToolInjector(provider="anthropic", inject_tool=False)
    injector.scan_for_markers([{"role": "user", "content": "<<ccr:0123456789abcdef01234567>>"}])
    return injector.verify_ownership(_NoStore(), history=history)


def test_a_fips_md5_refusal_reads_as_unavailable_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.ccr.history_index import HistoryIndex

    def refuse_md5(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("[digital envelope routines] unsupported")

    monkeypatch.setattr(hashlib, "md5", refuse_md5)

    assert _ownership_with_failing_history(HistoryIndex(["original tool output"])) == []


def test_sha256_markers_resolve_when_md5_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.ccr.history_index import HistoryIndex

    def refuse_md5(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("[digital envelope routines] unsupported")

    monkeypatch.setattr(hashlib, "md5", refuse_md5)
    hash_key = hashlib.sha256(LOGS.encode()).hexdigest()[:24]

    assert HistoryIndex(_anthropic_history()).get(hash_key) == LOGS


def test_history_retrieval_reports_no_item_count() -> None:
    hash_key = get_compression_store().store(LOGS, "elided")
    get_compression_store().clear()

    result = _retrieve(_anthropic_history(), hash_key)

    assert result["original_content"] == LOGS
    assert "original_item_count" not in result


def test_a_raising_history_index_reads_as_unavailable_history() -> None:
    from headroom.ccr.history_index import HistoryIndex

    class _BrokenIndex(HistoryIndex):
        def _entries(self) -> Any:
            raise RuntimeError("index failed")

    assert _ownership_with_failing_history(_BrokenIndex(["original tool output"])) == []


def test_history_finds_joined_text_blocks_and_skips_lone_surrogates() -> None:
    from headroom.ccr.history_index import HistoryIndex

    halves = [{"type": "text", "text": LOGS[:5000]}, {"type": "text", "text": LOGS[5000:]}]
    joined = LOGS[:5000] + "\n" + LOGS[5000:]
    hash_key = hashlib.sha256(joined.encode()).hexdigest()[:24]
    history = [
        {"role": "user", "content": [{"type": "tool_result", "content": "bad \ud800 tail"}]},
        {"role": "user", "content": [{"type": "tool_result", "content": halves}]},
    ]

    assert HistoryIndex(history).get(hash_key) == joined


def test_text_shaped_tool_arguments_do_not_stop_history_retrieval() -> None:
    # A later tool call whose arguments look like text blocks but are not.
    parts = [{"type": "text", "text": 123}, {"type": "text", "text": "x"}]
    call = {"type": "tool_use", "id": "toolu_2", "name": "app", "input": {"parts": parts}}
    history = [*_anthropic_history(), {"role": "assistant", "content": [call]}]
    hash_key = get_compression_store().store(LOGS, "elided")
    get_compression_store().clear()

    assert _retrieve(history, hash_key)["original_content"] == LOGS


def _router_sections(text: str, *, compress_tagged_content: bool) -> list[str]:
    """The sections ``ContentRouter._compress_mixed`` sends to a compressor."""
    from headroom.transforms.content_router import ContentRouter, ContentRouterConfig

    router = ContentRouter(ContentRouterConfig(compress_tagged_content=compress_tagged_content))
    seen: list[str] = []

    def record(content: str, *args: Any, **kwargs: Any) -> tuple[str, int, list[str], bool]:
        seen.append(content)
        digest = hashlib.sha256(content.encode()).hexdigest()[:24]
        return f"[compressed. Retrieve more: hash={digest}]", 5, [], True

    router._apply_strategy_to_content = record  # type: ignore[method-assign]
    router._compress_mixed(text, context="")
    return seen


@pytest.mark.parametrize("compress_tagged_content", [False, True])
def test_a_section_after_a_multiline_protected_tag_resolves_from_history(
    compress_tagged_content: bool,
) -> None:
    """A multiline reminder tag right before prose, then a fenced block.

    The router splits the text after replacing the tag block with a
    placeholder, so the prose section it hashes differs from any section of
    the raw text. History must select sections the same way.
    """
    from headroom.ccr.history_index import HistoryIndex

    prose = "\n".join(
        f"Step {i}: the deploy script copied the bundle and restarted worker {i % 4}."
        for i in range(60)
    )
    text = (
        "<system-reminder>\nKeep the tests green.\nNever push to main.\n</system-reminder>\n"
        + prose
        + "\n\n```python\nprint('hi')\n```\n"
    )
    sections = _router_sections(text, compress_tagged_content=compress_tagged_content)
    assert sections, "the router compressed no section"
    index = HistoryIndex([{"role": "user", "content": text}])
    for section in sections:
        digest = hashlib.sha256(section.encode()).hexdigest()[:24]
        assert index.get(digest) == section


def test_smartcrusher_row_markers_resolve_from_history() -> None:
    """A row-drop marker hashes the dropped array as Rust serde_json writes it.

    The client sent it indented, with \\u escapes and a non-ASCII character;
    the original is the compact form SmartCrusher would have stored.
    """
    from headroom.ccr.history_index import HistoryIndex
    from headroom.transforms.content_router import ContentRouter

    msg = "request completed — status ok, no warnings raised by the handler \\u00e9t\\u00e9"
    text = "[\n" + ",\n".join(f'  {{"id": {i}, "msg": "{msg}"}}' for i in range(200)) + "\n]"
    compressed = ContentRouter().compress(text).compressed
    marker = re.search(r"<<ccr:([0-9a-f]{12}) \d+_rows_offloaded>>", compressed)
    assert marker, compressed[:200]

    original = HistoryIndex([{"role": "tool", "content": text}]).get(marker.group(1))

    assert original == json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))


@pytest.mark.parametrize("number", ["{i}.0E-1", "1E400"])
def test_row_markers_resolve_with_numbers_as_serde_json_writes_them(number: str) -> None:
    """serde_json keeps a number's spelling but lowercases an exponent and
    signs it (``1E400`` -> ``1e+400``); the hash is over that form."""
    from headroom.ccr.history_index import HistoryIndex
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    rows = [f'{{"id": {i}, "status": "ok", "r": {number.format(i=i)}}}' for i in range(60)]
    text = "[" + ", ".join(rows) + "]"
    crusher = SmartCrusher(SmartCrusherConfig(lossless_min_savings_ratio=0.99))
    compressed = str(getattr(crusher.crush(text, "", 1.0), "compressed", ""))
    marker = re.search(r"<<ccr:([0-9a-f]{12}) \d+_rows_offloaded>>", compressed)
    if marker is None:
        pytest.skip(f"SmartCrusher kept every row for {number!r}")

    original = HistoryIndex({"content": text}).get(marker.group(1))

    assert original is not None
    assert json.loads(original) == json.loads(text)


def test_nested_arrays_with_a_shared_large_descendant_stay_bounded() -> None:
    """Each ancestor's text repeats its descendants; the index keeps none of it."""
    import tracemalloc

    from headroom.ccr import history_index
    from headroom.ccr.history_index import HistoryIndex

    big = json.dumps(["x" * 1000] * 1000)  # ~1 MB
    text = "[" * 60 + big + "]" * 60
    tracemalloc.start()
    index = HistoryIndex({"content": text})
    assert index.get("0" * 12) is None
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    limit = (history_index.MAX_SERIALIZED_FACTOR + 4) * len(text)
    assert peak < limit, f"peak {peak} bytes for a {len(text)}-char text"
    innermost = hashlib.sha256(json.dumps(json.loads(big), separators=(",", ":")).encode())
    assert index.get(innermost.hexdigest()[:12]) is not None


def test_history_lookup_runs_off_the_event_loop() -> None:
    """A store miss hashes the whole history; other requests must keep running."""
    import asyncio
    import threading

    handler = CCRResponseHandler()
    threads: list[str] = []
    real = handler._execute_retrieval

    def spy(call: Any, history: Any = None) -> Any:
        threads.append(threading.current_thread().name)
        return real(call, history)

    handler._execute_retrieval = spy  # type: ignore[method-assign]
    response = _anthropic_reply(
        [
            {
                "type": "tool_use",
                "id": "r1",
                "name": "headroom_retrieve",
                "input": {"hash": "0" * 24},
            }
        ],
        "tool_use",
    )

    async def done(messages: Any, tools: Any) -> dict[str, Any]:
        return _anthropic_reply([{"type": "text", "text": "ok"}], "end_turn")

    async def run() -> None:
        await handler.handle_response(response, [], None, done, "anthropic", history=[])

    asyncio.run(run())
    assert threads and threads[0] != threading.main_thread().name


def _rows_marker(text: str) -> str:
    from headroom.transforms.smart_crusher import SmartCrusher, SmartCrusherConfig

    crusher = SmartCrusher(SmartCrusherConfig(lossless_min_savings_ratio=0.99))
    compressed = str(getattr(crusher.crush(text, "", 1.0), "compressed", ""))
    marker = re.search(r"<<ccr:([0-9a-f]{12}) \d+_rows_offloaded>>", compressed)
    assert marker, compressed[-300:]
    return marker.group(1)


ROWS = [{"id": i, "status": "ok", "region": "us-west-2"} for i in range(60)]


def test_a_row_marker_after_large_unrelated_metadata_resolves_from_history() -> None:
    """Metadata objects beside a row array are walked, not serialized, so
    they cannot spend the budget the rows need."""
    from headroom.ccr.history_index import HistoryIndex

    meta = {"a": {"b": {"c": {"d": {"e": {"note": "n" * 8000}}}}}}
    text = json.dumps({"meta": meta, "rows": ROWS}, indent=2)
    hash_key = _rows_marker(text)

    original = HistoryIndex({"content": text}).get(hash_key)

    assert original is not None and json.loads(original) == ROWS


LIST_ROWS = [dict(row, labels=["prod", "west"]) for row in ROWS]


@pytest.mark.parametrize("rows", [ROWS, LIST_ROWS], ids=["scalar-fields", "list-fields"])
@pytest.mark.parametrize("deep_first", [True, False], ids=["deep-first", "rows-first"])
def test_an_independent_row_array_survives_a_sibling_past_the_budget(
    rows: list[dict[str, Any]], deep_first: bool
) -> None:
    """Deep nesting gives up its own array, not the rows next to it, in
    either sibling order, even when the rows hold arrays of their own."""
    from headroom.ccr.history_index import HistoryIndex

    deep = json.loads("[" * 40 + json.dumps(["x" * 200] * 200) + "]" * 40)
    doc = {"deep": deep, "rows": rows} if deep_first else {"rows": rows, "deep": deep}
    text = json.dumps(doc, indent=2)
    hash_key = _rows_marker(json.dumps({"rows": rows}, indent=2))

    original = HistoryIndex({"content": text}).get(hash_key)

    assert original is not None and json.loads(original) == rows


def test_ownership_is_membership_and_does_not_rebuild_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.ccr import history_index
    from headroom.ccr.history_index import HistoryIndex
    from headroom.ccr.tool_injection import CCRToolInjector

    text = json.dumps(ROWS, indent=2)
    hash_key = _rows_marker(text)

    def refuse(self: Any) -> str | None:
        raise AssertionError("ownership must not rebuild the row array")

    monkeypatch.setattr(history_index._ArrayRef, "resolve", refuse)
    injector = CCRToolInjector(provider="anthropic", inject_tool=False)
    injector.scan_for_markers(
        [{"role": "user", "content": f"<<ccr:{hash_key} 45_rows_offloaded>>"}]
    )

    assert injector.verify_ownership(_NoStore(), history=HistoryIndex({"content": text})) == [
        hash_key
    ]


def test_pre_forward_ownership_check_runs_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifying a marker the store misses indexes the request's history;
    the proxy must not do that on the event loop serving other requests."""
    import asyncio

    from headroom.ccr import history_index

    on_loop: list[bool] = []
    real = history_index._strings

    def spy(node: Any) -> Any:
        on_loop.append(asyncio._get_running_loop() is not None)
        return real(node)

    monkeypatch.setattr(history_index, "_strings", spy)

    turn2, _ = _anthropic_turns_with_an_emptied_store()

    assert turn2.status_code == 200, turn2.text
    assert on_loop and not any(on_loop), on_loop


@pytest.mark.parametrize(
    "wrap",
    [
        lambda blob: {"page": {"data": blob}},
        lambda blob: {"stdout": json.dumps([{"data": blob}])},
    ],
    ids=["in-object", "in-nested-json-string"],
)
def test_history_finds_an_offloaded_string(wrap: Any) -> None:
    blob = "A1b2" * 200
    history = [{"role": "user", "content": [{"type": "text", "text": json.dumps(wrap(blob))}]}]
    key = hashlib.sha256(blob.encode()).hexdigest()[:12]

    assert HistoryIndex(history).contains(key)
    assert HistoryIndex(history).get(key) == blob


def test_a_short_key_two_originals_share_answers_neither(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.ccr import history_index

    first, second = "a" * 300, "b" * 300
    texts = [json.dumps({"v": first}), json.dumps({"v": second})]
    monkeypatch.setattr(
        history_index,
        "_text_entries",
        lambda text: {"0" * 12: first if first in text else second},
    )
    monkeypatch.setattr(
        history_index, "_ids_of", lambda text: frozenset({history_index._keyed(b"0" * 12)})
    )

    assert history_index.HistoryIndex(texts).get("0" * 12) is None
    assert history_index.HistoryIndex(texts[:1]).get("0" * 12) == first


def test_a_later_request_hashes_only_new_text(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.ccr import history_index

    old = "an earlier tool result\n" * 50
    HistoryIndex([old]).contains("0" * 24)
    hashed: list[str] = []
    real = history_index._text_entries
    monkeypatch.setattr(
        history_index, "_text_entries", lambda text: hashed.append(text) or real(text)
    )

    index = HistoryIndex([old, "a new turn"])
    assert index.contains(hashlib.sha256(old.encode()).hexdigest()[:24])
    assert hashed == ["a new turn"]


class _Tracked(str):
    """A str that can be weak-referenced."""


def _held_strings(root: Any) -> Iterator[str]:
    """Every str reachable from ``root`` through containers."""
    stack, seen = [root], set()
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            yield item
        elif id(item) not in seen:
            seen.add(id(item))
            stack.extend(gc.get_referents(item))


@pytest.mark.parametrize("level", ["full", "no_content", "none"])
def test_nothing_of_the_request_outlives_it(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, level: str
) -> None:
    from headroom.ccr import history_index
    from headroom.transforms import mixed_content, tag_protector

    monkeypatch.setenv("HEADROOM_STATE", level)
    history_index._hash_cache.clear()
    canary = f"zq-canary-{level}"
    blob = canary * 40
    text = _Tracked(json.dumps({"rows": [blob, blob], "note": f"<x>{canary}</x>\n" * 5}))
    alive = weakref.ref(text)
    gc.disable()  # freed by reference counting alone, not by a later collection
    request.addfinalizer(gc.enable)
    index = HistoryIndex([text])
    key = hashlib.sha256(blob.encode()).hexdigest()[:12]
    assert index.get(key) == blob

    del index, text

    assert alive() is None
    for module in (history_index, mixed_content, tag_protector):
        state = [v for k, v in vars(module).items() if not k.startswith("__")]
        state = [v for v in state if isinstance(v, (str, dict, list, set, tuple))]
        assert not [s for s in _held_strings(state) if canary in s], module.__name__
    assert key.encode() not in {k for ids in history_index._hash_cache.values() for k in ids}
    assert bool(history_index._hash_cache) == (level != "none")


def test_row_arrays_do_not_keep_nested_json_strings_alive() -> None:
    from headroom.ccr import history_index

    inner = json.dumps(["S" * 600])
    list(history_index._json_arrays(json.dumps({"a": [inner]})))

    assert not [
        o
        for o in gc.get_objects()
        if type(o) is list and any("S" * 600 in x for x in o if type(x) is str)
    ]


def test_one_request_builds_each_texts_entries_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.ccr import history_index

    blobs = ["p" * 300, "q" * 300]
    text = json.dumps(blobs)
    index = HistoryIndex([text])
    assert index.contains(hashlib.sha256(blobs[0].encode()).hexdigest()[:12])
    built: list[str] = []
    real = history_index._text_entries
    monkeypatch.setattr(history_index, "_text_entries", lambda t: built.append(t) or real(t))

    for blob in blobs:
        assert index.get(hashlib.sha256(blob.encode()).hexdigest()[:12]) == blob

    assert built == [text]


def test_history_finds_a_blob_in_space_separated_json_objects() -> None:
    blob = "s" * 300
    text = f"{json.dumps({'snippet': blob})} {json.dumps({'snippet': 't' * 300})}"

    index = HistoryIndex([{"role": "user", "content": text}])

    assert index.get(hashlib.sha256(blob.encode()).hexdigest()[:12]) == blob


def test_json_nested_past_the_recursion_limit_reads_as_no_strings() -> None:
    deep = '{"a":' * 100_000 + "1" + "}" * 100_000

    assert HistoryIndex([deep, deep + " " + deep]).get("0" * 12) is None


def test_a_very_long_integer_does_not_hide_the_strings_beside_it() -> None:
    blob = "u" * 300
    digits = "9" * 5000
    index = HistoryIndex(['{"n": ' + digits + ', "data": "' + blob + '"}'])

    assert index.get(hashlib.sha256(blob.encode()).hexdigest()[:12]) == blob
    assert index.get(hashlib.sha256(digits.encode()).hexdigest()[:12]) is None


def test_an_entry_larger_than_the_cache_evicts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    from headroom.ccr import history_index

    history_index._hash_cache.clear()
    monkeypatch.setattr(history_index, "_hash_cache_size", 0)
    history_index._ids_of("small text")
    kept = list(history_index._hash_cache)
    monkeypatch.setattr(history_index, "_MAX_CACHED_HASHES", 4)

    history_index._ids_of(json.dumps([chr(97 + i) * 300 for i in range(10)]))

    assert list(history_index._hash_cache) == kept


def test_wide_text_beside_a_blob_does_not_count_as_escaped_json() -> None:
    """Escaped to ASCII, the second object alone would pass MAX_JSON_CHARS."""
    blob = "v" * 300
    wide = json.dumps({"page": "\u6f22" * 1_400_000}, ensure_ascii=False)
    text = json.dumps({"snippet": blob}) + " " + wide

    assert HistoryIndex([text]).get(hashlib.sha256(blob.encode()).hexdigest()[:12]) == blob
