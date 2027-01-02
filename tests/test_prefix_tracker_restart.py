"""A graceful proxy restart must not cost warm conversations their prompt cache.

Production, 2026-10-19: five graceful restarts in one day (app relaunches for
updates) each made the next request of every active Claude Code session read
only the ~25k-token tools + system prefix and re-write the rest, 247k-432k
tokens at a time, about a third of that day's cache writes. After a restart
the proxy has no ``PrefixCacheTracker`` for the conversation, so it compresses
the whole history afresh and the early messages come out as different bytes
than the prefix it forwarded before the restart.

``HEADROOM_PREFIX_STATE_FILE`` (opt-in) saves the tracker store on graceful
shutdown and restores it at startup, so the first request after a restart
replays the exact prefix the provider cached.
"""

from __future__ import annotations

import contextvars
import errno
import json
import os
import stat
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("fastapi")

import httpx
from fastapi.testclient import TestClient

from headroom import paths
from headroom.cache import prefix_tracker
from headroom.cache.compression_store import get_compression_store, reset_compression_store
from headroom.cache.prefix_tracker import PREFIX_STATE_FILE_ENV, SessionTrackerStore
from headroom.ccr.tool_injection import CCRToolInjector
from headroom.config import TransformResult
from headroom.proxy.server import ProxyConfig, create_app
from headroom.transforms.pipeline import TransformPipeline
from tests.test_anthropic_fork_lineage_cache import (
    _drive,
    _main,
    _PromptCache,
    _send,
    _strip,
    _summary_fork,
)


def _wire(messages: list[dict[str, Any]]) -> str:
    """The bytes the provider keys its prefix cache on (breakpoints excluded)."""
    return json.dumps(_strip(messages))


@pytest.mark.parametrize("length", [12, 16, 24, 32, 64])
@pytest.mark.parametrize("style", ["hash", "ccr"])
def test_restart_keeps_the_complete_explicit_ccr_hash(tmp_path, monkeypatch, length, style):
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    ccr = get_compression_store()
    key = "abcdef0123456789" * 4
    key = key[:length]
    ccr.store("original payload", "compressed", explicit_hash=key, ttl=900)
    # A truncated reference must not accidentally export a different original.
    if length > 24:
        ccr.store("unrelated prefix payload", "other", explicit_hash=key[:24], ttl=900)
    marker = f"[Retrieve original: hash={key}]" if style == "hash" else f"<<ccr:{key},base64,1KB>>"
    store = SessionTrackerStore()
    contextvars.Context().run(_send, store, [{"role": "user", "content": marker}])
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 1
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    reset_compression_store()

    assert SessionTrackerStore().load_state(path) == 1
    assert [record["hash"] for record in saved["ccr"]] == [key]
    entry = get_compression_store().retrieve(key)
    assert entry is not None
    assert entry.original_content == "original payload"
    reset_compression_store()


def _ccr_hashes(messages: list[dict[str, Any]]) -> set[str]:
    """Retrieval references the model sees, found the way the proxy finds them."""
    return set(CCRToolInjector().scan_for_markers(messages))


def _with_fake_kompress(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deterministic stand-in for the Kompress ML stage (off in this suite).

    A cold start forwards the fast pass, which skips Kompress, while warm
    turns compress their new messages with it. So after a restart without
    state, the cold fast pass re-emits every message Kompressed after the
    first turn in a different form, which re-writes the cache from there."""
    real_apply = TransformPipeline.apply

    def apply(self, messages, model, **kwargs):  # noqa: ANN001, ANN003, ANN202
        skip = kwargs.get("skip_kompress", False)
        frozen = kwargs.get("frozen_message_count", 0) or 0
        result = real_apply(self, messages, model, **kwargs)
        if skip:
            return result
        out = []
        for i, message in enumerate(result.messages):
            content = message.get("content")
            if i >= frozen and isinstance(content, list):
                blocks = []
                for block in content:
                    text = block.get("content") if isinstance(block, dict) else None
                    if block.get("type") == "tool_result" and isinstance(text, str):
                        if not text.endswith(" [kompressed]"):
                            block = {**block, "content": text[: len(text) // 2] + " [kompressed]"}
                    blocks.append(block)
                message = {**message, "content": blocks}
            out.append(message)
        result.messages = out
        return result

    monkeypatch.setattr(TransformPipeline, "apply", apply)


def _read_turn(i: int) -> list[dict[str, Any]]:
    tid = f"toolu_r{i:02d}"
    body = "\n".join(f"{n:5d}  line {n} of file {i}: some code here" for n in range(300))
    return [
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": tid, "name": "Read", "input": {"file_path": f"/f{i}.py"}}
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": body}]},
    ]


def _reads(turns: int) -> list[dict[str, Any]]:
    """One Read per turn; Claude Code's breakpoint rides the newest block."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "text", "text": "Review the change."}]}
    ]
    for i in range(turns):
        messages += _read_turn(i)
    messages[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return messages


# (history builder, turns before the restart, proxy config, fake Kompress)
_SCENARIOS = {
    # Turns 1-2, restart, turn 3: Kompressed messages come back fast-passed.
    "kompress": (_main, 2, {}, True),
    # Reads held while active then cached verbatim stay verbatim; a fresh
    # process with an empty CompressionCache freezes nothing and matures them.
    "read-maturation": (
        _reads,
        5,
        {
            "read_maturation": True,
            "read_maturation_quiesce_turns": 2,
            "read_maturation_min_size_bytes": 100,
        },
        False,
    ),
}


def _restart_between_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenario: str, **overrides: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, dict[str, str]]:
    """Some turns in one proxy, the next turn in a fresh one, one warm
    provider cache. Returns (last forwarded before, first forwarded after,
    its read hit, the original behind each retrieval reference forwarded
    before the restart)."""
    build, turns, config, kompress = _SCENARIOS[scenario]
    config = {**config, **overrides}
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    # As the desktop app runs it: a cold start forwards the fast pass.
    monkeypatch.setenv("HEADROOM_BACKGROUND_COMPRESSION", "1")
    monkeypatch.setenv("HEADROOM_BACKGROUND_COMPRESSION_MIN_TOKENS", "1")
    monkeypatch.chdir(tmp_path)
    if kompress:
        _with_fake_kompress(monkeypatch)
    cache = _PromptCache()
    reset_compression_store()
    before = _drive([build(n) for n in range(1, turns + 1)], cache, **config)
    store = get_compression_store()
    originals = {h: store.retrieve(h).original_content for h in _ccr_hashes(before[-1][0])}  # type: ignore[union-attr]
    reset_compression_store()  # nothing in process memory survives a restart
    (after,) = _drive([build(turns + 1)], cache, **config)
    return before[-1][0], after[0], after[1], originals


@pytest.mark.parametrize("scenario", list(_SCENARIOS))
def test_first_request_after_a_restart_replays_the_cached_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenario: str
) -> None:
    state = tmp_path / "prefix-state.json"
    monkeypatch.setenv(PREFIX_STATE_FILE_ENV, str(state))

    previous, current, hit, _ = _restart_between_turns(monkeypatch, tmp_path, scenario)

    assert _wire(current[: len(previous)]) == _wire(previous)
    assert hit >= len(previous) - 1, f"read only {hit + 1}/{len(previous)} cached messages"


def test_restored_retrieval_references_resolve_to_their_originals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review of #4299: matching bytes are not enough. With the in-process CCR
    backend a restart emptied the store, so a matured Read the restored
    tracker kept replaying pointed at a hash that no longer resolved."""
    monkeypatch.setenv(PREFIX_STATE_FILE_ENV, str(tmp_path / "prefix-state.json"))

    # Each Read matures as it arrives, before the provider caches it, so
    # references exist before the restart. A Read that quiesces later is
    # already cached by then and stays verbatim.
    previous, current, _, originals = _restart_between_turns(
        monkeypatch, tmp_path, "read-maturation", read_maturation_quiesce_turns=0
    )

    emitted = _ccr_hashes(current)
    assert emitted & originals.keys(), "no pre-restart reference was replayed"
    store = get_compression_store()
    for h in emitted:
        entry = store.retrieve(h)
        assert entry is not None, f"hash={h} does not resolve after the restart"
        if h in originals:
            assert entry.original_content == originals[h]


@pytest.mark.parametrize("scenario", list(_SCENARIOS))
def test_without_the_state_file_a_restart_rewrites_the_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, scenario: str
) -> None:
    """Default behavior is unchanged, and it is the bug the opt-in fixes, so
    the test above is not vacuous."""
    monkeypatch.delenv(PREFIX_STATE_FILE_ENV, raising=False)

    previous, current, hit, _ = _restart_between_turns(monkeypatch, tmp_path, scenario)

    assert _wire(current[: len(previous)]) != _wire(previous)
    assert hit < len(previous) - 1
    assert list(tmp_path.iterdir()) == [], "nothing may be written without the opt-in"


def _two_conversations() -> SessionTrackerStore:
    store = SessionTrackerStore()
    contextvars.Context().run(_send, store, _strip(_main(3)))
    contextvars.Context().run(_send, store, [{"role": "user", "content": "unrelated"}])
    return store


def test_restored_lineages_resume_and_new_ones_get_fresh_keys(tmp_path: Path) -> None:
    """Store level: a fork answered last still leaves the main turn resumable,
    and a new conversation never lands on a restored lineage's key."""
    store = _two_conversations()
    base = _strip(_main(3))
    contextvars.Context().run(_send, store, _strip(_summary_fork(3)))
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 2

    restored = SessionTrackerStore()
    assert restored.load_state(path) == 2
    main = contextvars.Context().run(
        restored.resolve_tracker, "sid", "anthropic", messages=_strip(_main(4))
    )
    new = contextvars.Context().run(
        restored.resolve_tracker, "sid", "anthropic", messages=[{"role": "user", "content": "new"}]
    )

    assert main.get_frozen_message_count() == len(base)
    assert main.get_last_original_messages() == base
    assert restored.active_sessions == 3
    assert new is not main and new.get_frozen_message_count() == 0


def test_expired_trackers_are_not_restored(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    _two_conversations().save_state(str(path))
    data = json.loads(path.read_text())
    data["trackers"][0]["meta"]["last_activity"] -= 3600  # past the 600s retention
    path.write_text(json.dumps(data))

    assert SessionTrackerStore().load_state(str(path)) == 1


def _bad_ref(path: Path) -> None:
    data = json.loads(path.read_text())
    data["trackers"][0]["meta"]["state"][3] = [-1]
    path.write_text(json.dumps(data))


def _bad_maturation(path: Path) -> None:
    data = json.loads(path.read_text())
    data["trackers"][-1]["meta"]["maturation"] = {"matured": [1]}
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda p: p.write_text('{"version": 1, "trackers": [{"meta"'),
        lambda p: p.write_text('{"version": 99, "trackers": []}'),
        lambda p: p.write_text("[1, 2]"),
        _bad_ref,
        _bad_maturation,
    ],
    ids=["truncated", "version", "shape", "bad-ref", "bad-maturation"],
)
def test_a_bad_state_file_starts_empty(tmp_path: Path, caplog, corrupt) -> None:  # noqa: ANN001
    path = tmp_path / "state.json"
    _two_conversations().save_state(str(path))
    corrupt(path)

    store = SessionTrackerStore()
    assert store.load_state(str(path)) == 0
    assert store.active_sessions == 0
    assert "ignoring prefix state" in caplog.text


def test_state_file_is_private_and_removed_once_loaded(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("stale")
    path.chmod(0o644)

    assert _two_conversations().save_state(str(path)) == 2
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert SessionTrackerStore().load_state(str(path)) == 2
    assert not path.exists()
    assert SessionTrackerStore().load_state(str(path)) == 0  # missing file: cold start


def test_save_keeps_the_newest_trackers_within_the_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = _two_conversations()
    newest = max(store._trackers.values(), key=lambda t: t._last_activity)
    monkeypatch.setattr(prefix_tracker, "_PREFIX_STATE_MAX_TRACKERS", 1)
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 1

    restored = SessionTrackerStore()
    restored.load_state(path)
    (kept,) = restored._trackers.values()
    assert kept.get_last_original_messages() == newest.get_last_original_messages()

    monkeypatch.setattr(prefix_tracker, "_PREFIX_STATE_MAX_BYTES", 10)
    assert store.save_state(path) == 0


def test_stateless_mode_writes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HEADROOM_STATELESS", "1")
    path = tmp_path / "state.json"
    assert _two_conversations().save_state(str(path)) == 0
    assert not path.exists()


def test_a_stateless_proxy_leaves_a_saved_snapshot_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Loading deletes the file, so a stateless start must not load it: the
    next normal start resumes those conversations."""
    path = tmp_path / "state.json"
    assert _two_conversations().save_state(str(path)) == 2
    saved = path.read_text()
    monkeypatch.setenv(PREFIX_STATE_FILE_ENV, str(path))
    with monkeypatch.context() as stateless_mp:
        stateless_mp.setattr(paths, "_PROCESS_STATELESS", paths._PROCESS_STATELESS)
        stateless_mp.setenv("HEADROOM_STATELESS", "1")
        _drive([])  # one stateless proxy start and graceful shutdown

    assert path.read_text() == saved
    assert SessionTrackerStore().load_state(str(path)) == 2


def test_a_failed_save_keeps_the_previous_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "state.json"
    assert _two_conversations().save_state(str(path)) == 2
    saved = path.read_text()

    def disk_full(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("headroom.fsutil.write_text", disk_full)
    assert _two_conversations().save_state(str(path)) == 0

    assert path.read_text() == saved


def test_saved_ccr_entries_resolve_after_a_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Store level, compressor markers in the replayed prefix: both hash
    formats resolve to the same original with the same expiry after the
    in-process CCR store is emptied, and an entry that expired does not."""
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    ccr = get_compression_store()
    rows = ccr.store(json.dumps(list(range(400))), "[0, 1]", ttl=900)
    blob = ccr.store("x" * 5000, "", ttl=900, explicit_hash="abcdef123456")
    gone = ccr.store("expired original", "", ttl=900)
    ccr._backend.get(gone).created_at -= 1000  # type: ignore[union-attr]
    expires = {h: ccr.get_entry_status(h)["expires_at"] for h in (rows, blob)}
    text = (
        f"[400 items compressed to 2. Retrieve more: hash={rows}] "
        f"<<ccr:{blob},base64,4.9KB>> [stale. Retrieve original: hash={gone}]"
    )
    store = SessionTrackerStore()
    contextvars.Context().run(_send, store, [{"role": "user", "content": text}])
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 1
    reset_compression_store()

    assert SessionTrackerStore().load_state(path) == 1

    ccr = get_compression_store()
    assert ccr.retrieve(rows).original_content == json.dumps(list(range(400)))  # type: ignore[union-attr]
    assert ccr.retrieve(blob).original_content == "x" * 5000  # type: ignore[union-attr]
    assert ccr.retrieve(gone) is None
    for h, at in expires.items():
        assert abs(ccr.get_entry_status(h)["expires_at"] - at) < 2
    reset_compression_store()


def _chat_turns(n: int) -> list[dict[str, Any]]:
    """An OpenAI chat agent: one big tool result, then ``n - 1`` follow-ups."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "run the build and show me the log"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "build log line OK\n" * 200},
    ]
    for i in range(1, n):
        messages += [
            {"role": "assistant", "content": f"answer {i}"},
            {"role": "user", "content": "and now?"},
        ]
    return messages


def _relevance_pipeline(**kwargs: Any) -> TransformResult:
    """Query-dependent compression, like SmartCrusher's relevance scoring: the
    same tool result compresses differently under a different user query."""
    frozen = kwargs.get("frozen_message_count") or 0
    query = next(m["content"] for m in reversed(kwargs["messages"]) if m["role"] == "user")
    messages = [
        {**m, "content": f"[log: kept lines relevant to {query!r}]"}
        if i >= frozen and m.get("role") == "tool"
        else m
        for i, m in enumerate(kwargs["messages"])
    ]
    return TransformResult(
        messages=messages, tokens_before=2000, tokens_after=40, transforms_applied=["relevance"]
    )


def _drive_openai_chat(requests: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    """Each history through the real OpenAI chat handler in token mode; one
    app per call, so a second call is a proxy restart."""
    app = create_app(
        ProxyConfig(
            optimize=True,
            mode="token",
            disable_kompress=True,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            log_requests=False,
        )
    )
    forwarded: list[list[dict[str, Any]]] = []
    with TestClient(app) as client:
        proxy = client.app.state.proxy
        proxy.openai_pipeline.apply = _relevance_pipeline

        async def _upstream(method, url, headers, body, stream=False, **kwargs):  # noqa: ANN001, ANN003
            forwarded.append(json.loads(json.dumps(body["messages"])))
            # Automatic prefix caching reports nothing cached on a
            # conversation's first request, so there is no confirmed floor.
            usage = {"prompt_tokens": 600, "completion_tokens": 3, "total_tokens": 603}
            usage["prompt_tokens_details"] = {"cached_tokens": 0}
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl_x",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                },
            )

        proxy._retry_request = _upstream
        for messages in requests:
            response = client.post(
                "/v1/chat/completions",
                headers={"authorization": "Bearer test-key"},
                json={"model": "gpt-4o-mini", "messages": messages},
            )
            assert response.status_code == 200, response.text[:300]
    return forwarded


def test_openai_token_mode_replays_its_prefix_after_a_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review of #4299: only the Anthropic handler seeded its CompressionCache
    from a restored tracker. The OpenAI token path froze nothing, recompressed
    the tool result under the new query, and with no provider-confirmed floor
    the overlay declined the larger previous form, so the prefix changed."""
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    monkeypatch.setenv(PREFIX_STATE_FILE_ENV, str(tmp_path / "prefix-state.json"))
    reset_compression_store()

    (previous,) = _drive_openai_chat([_chat_turns(1)])
    (current,) = _drive_openai_chat([_chat_turns(2)])

    assert previous[2]["content"] != _chat_turns(1)[2]["content"], "nothing was compressed"
    assert current[: len(previous)] == previous


def test_read_maturation_state_survives_a_restart(tmp_path: Path) -> None:
    """Matured Reads keep their marker: without this a restart forwards the
    verbatim Read again and re-writes the provider's cached prefix."""
    from headroom.config import ReadMaturationConfig
    from headroom.transforms.read_maturation import MaturedRead, ReadMaturationManager

    store = _two_conversations()
    manager = ReadMaturationManager(ReadMaturationConfig(enabled=True))
    manager._matured["toolu_r00"] = MaturedRead(marker="[Read of /f0.py ...]", ccr_hash="abc")
    newest = max(store._trackers.values(), key=lambda t: t._last_activity)
    newest.read_maturation_manager = manager
    path = str(tmp_path / "state.json")
    store.save_state(path)

    restored = SessionTrackerStore()
    restored.load_state(path)
    states = [t.restored_maturation_state for t in restored._trackers.values()]
    assert all(t.restored_from_disk for t in restored._trackers.values())
    (state,) = [s for s in states if s is not None]
    adopted = ReadMaturationManager(ReadMaturationConfig(enabled=True))
    adopted.restore_state(state)

    assert adopted._matured == manager._matured


def test_read_maturation_state_loads_across_the_removal_of_its_debt_keys() -> None:
    """Older processes wrote ``booked`` and ``deltas`` beside ``matured`` and
    require both to load a state file, so they are still written, empty."""
    from headroom.config import ReadMaturationConfig
    from headroom.transforms.read_maturation import ReadMaturationManager

    exported = ReadMaturationManager(ReadMaturationConfig(enabled=True)).export_state()
    assert (exported["booked"], exported["deltas"]) == ([], {})

    legacy = {"matured": {"toolu_r00": ["[marker]", "abc"]}, "booked": ["toolu_r00"], "deltas": {}}
    assert ReadMaturationManager.validate_state(legacy) == {
        "matured": {"toolu_r00": ["[marker]", "abc"]}
    }


def test_compress_sidecar_session_replays_its_prefix_after_a_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The same seed on the session-aware /v1/compress path (sidecar gateways),
    which replays with the size bound alone (no provider-confirmed floor)."""
    from tests.test_compress_session_mode import _compress, _make_client

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    monkeypatch.setenv(PREFIX_STATE_FILE_ENV, str(tmp_path / "prefix-state.json"))
    reset_compression_store()
    forwarded = []
    for history in (_chat_turns(1), _chat_turns(2)):  # one proxy each: a restart between
        with _make_client() as client:
            client.app.state.proxy._no_ccr_pipeline = lambda: SimpleNamespace(
                apply=_relevance_pipeline
            )
            forwarded.append(_compress(client, history, session_id="conv-r")["messages"])
    previous, current = forwarded

    assert previous[2]["content"] != _chat_turns(1)[2]["content"], "nothing was compressed"
    assert current[: len(previous)] == previous


@pytest.fixture
def _restore_exit_handlers():
    import signal

    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)) if s]
    saved = {s: signal.getsignal(s) for s in sigs}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


class _RecordingStore:
    def __init__(self, calls: list[Any]) -> None:
        self.calls = calls

    def save_state(self, path: str) -> int:
        self.calls.append(("save", path))
        return 1


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_an_exit_signal_saves_while_uvicorn_still_drains(tmp_path: Path) -> None:
    """uvicorn waits for in-flight requests before the lifespan shutdown save;
    the signal-time save lands first, on the loop, and uvicorn still gets the
    signal (so its shutdown is unchanged). A second signal does not save again."""
    import asyncio
    import signal

    from headroom.proxy.server import _save_prefix_state_on_exit_signal

    calls: list[Any] = []
    path = str(tmp_path / "state.json")
    signal.signal(signal.SIGTERM, lambda signum, frame: calls.append(("uvicorn", signum)))

    async def serve() -> None:
        _save_prefix_state_on_exit_signal(_RecordingStore(calls), path)
        signal.raise_signal(signal.SIGTERM)
        assert calls == [("uvicorn", signal.SIGTERM)]  # never saves inside the handler
        await asyncio.sleep(0)
        signal.raise_signal(signal.SIGTERM)
        await asyncio.sleep(0)

    asyncio.run(serve())
    assert calls == [("uvicorn", signal.SIGTERM), ("save", path), ("uvicorn", signal.SIGTERM)]


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_the_default_exit_is_left_alone(tmp_path: Path) -> None:
    import asyncio
    import signal

    from headroom.proxy.server import _save_prefix_state_on_exit_signal

    signal.signal(signal.SIGTERM, signal.SIG_DFL)

    async def serve() -> None:
        _save_prefix_state_on_exit_signal(_RecordingStore([]), str(tmp_path / "s.json"))

    asyncio.run(serve())
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_off_the_main_thread_no_handler_is_installed(tmp_path: Path) -> None:
    """TestClient runs the lifespan in a worker thread, where signal.signal raises."""
    import asyncio
    import signal
    import threading

    from headroom.proxy.server import _save_prefix_state_on_exit_signal

    before = signal.getsignal(signal.SIGTERM)
    errors: list[BaseException] = []

    def run() -> None:
        async def serve() -> None:
            _save_prefix_state_on_exit_signal(_RecordingStore([]), str(tmp_path / "s.json"))

        try:
            asyncio.run(serve())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert errors == []
    assert signal.getsignal(signal.SIGTERM) is before


def _lifespan_proxy() -> Any:
    from headroom.proxy.server import HeadroomProxy

    proxy = HeadroomProxy(
        ProxyConfig(
            optimize=False,
            cache_enabled=False,
            rate_limit_enabled=False,
            cost_tracking_enabled=False,
            code_aware_enabled=False,
        )
    )
    proxy.anthropic_pipeline.transforms = []
    proxy.openai_pipeline.transforms = []
    return proxy


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_repeated_proxy_lifespans_hand_the_signal_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A lifespan run without uvicorn (an embedding app, tests) has no
    capture_signals to restore handlers, so shutdown must: after two lifespans
    on separate loops, SIGTERM reaches the app's own handler, not a wrapper
    bound to a closed loop."""
    import asyncio
    import signal

    monkeypatch.setenv(PREFIX_STATE_FILE_ENV, str(tmp_path / "state.json"))
    calls: list[int] = []

    def app_handler(signum: int, frame: Any) -> None:
        calls.append(signum)

    signal.signal(signal.SIGTERM, app_handler)

    async def lifespan() -> None:
        proxy = _lifespan_proxy()
        await proxy.startup()
        assert signal.getsignal(signal.SIGTERM) is not app_handler
        await proxy.shutdown()

    asyncio.run(lifespan())
    asyncio.run(lifespan())
    assert signal.getsignal(signal.SIGTERM) is app_handler
    signal.raise_signal(signal.SIGTERM)
    assert calls == [signal.SIGTERM]


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_a_wrapper_left_behind_after_its_loop_closed_passes_through(tmp_path: Path) -> None:
    """Overlapping lifespans: the first one's undo cannot remove its wrapper
    while the second wraps it. Once the first is shut down and its loop closed,
    a signal still reaches the app handler and saves nothing."""
    import asyncio
    import signal

    from headroom.proxy.server import _save_prefix_state_on_exit_signal

    calls: list[Any] = []
    signal.signal(signal.SIGTERM, lambda signum, frame: calls.append(("app", signum)))
    first = asyncio.new_event_loop()
    second = asyncio.new_event_loop()

    async def install() -> Any:
        return _save_prefix_state_on_exit_signal(_RecordingStore(calls), str(tmp_path / "s.json"))

    undo_first = first.run_until_complete(install())
    undo_second = second.run_until_complete(install())
    undo_first()  # the second wrapper is current: leave it in place
    first.close()
    undo_second()  # restores the first wrapper, now inert
    second.close()

    signal.raise_signal(signal.SIGTERM)
    assert calls == [("app", signal.SIGTERM)]


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_undo_leaves_a_handler_installed_later_alone(tmp_path: Path) -> None:
    import asyncio
    import signal

    from headroom.proxy.server import _save_prefix_state_on_exit_signal

    signal.signal(signal.SIGTERM, lambda signum, frame: None)

    def later(signum: int, frame: Any) -> None:
        pass

    async def serve() -> None:
        undo = _save_prefix_state_on_exit_signal(_RecordingStore([]), str(tmp_path / "s.json"))
        signal.signal(signal.SIGTERM, later)
        undo()

    asyncio.run(serve())
    assert signal.getsignal(signal.SIGTERM) is later


@pytest.mark.usefixtures("_restore_exit_handlers")
def test_undo_off_the_main_thread_only_disarms(tmp_path: Path) -> None:
    """signal.signal raises off the main thread, so a shutdown that runs there
    leaves the wrapper in place, disarmed: a signal reaches the app, no save."""
    import asyncio
    import signal
    import threading

    from headroom.proxy.server import _save_prefix_state_on_exit_signal

    calls: list[Any] = []
    signal.signal(signal.SIGTERM, lambda signum, frame: calls.append(("app", signum)))
    loop = asyncio.new_event_loop()

    async def install() -> Any:
        return _save_prefix_state_on_exit_signal(_RecordingStore(calls), str(tmp_path / "s.json"))

    undo = loop.run_until_complete(install())
    wrapper = signal.getsignal(signal.SIGTERM)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            undo()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    assert errors == []
    assert signal.getsignal(signal.SIGTERM) is wrapper
    signal.raise_signal(signal.SIGTERM)
    loop.run_until_complete(asyncio.sleep(0))
    loop.close()
    assert calls == [("app", signal.SIGTERM)]


def test_a_locked_ccr_store_at_boot_still_restores_trackers_and_originals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: the CCR SQLite file is held BEGIN EXCLUSIVE through boot.
    The snapshot's tracker and its original still restore (the original is served
    from memory), and once the lock is released the original is written to disk."""
    import sqlite3

    from headroom.cache.backends.sqlite import SQLiteBackend

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    ccr = get_compression_store()
    rows = ccr.store(json.dumps(list(range(400))), "[0, 1]", ttl=900)
    store = SessionTrackerStore()
    text = f"[400 items compressed to 2. Retrieve more: hash={rows}]"
    contextvars.Context().run(_send, store, [{"role": "user", "content": text}])
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 1
    reset_compression_store()

    db = tmp_path / "ccr.db"
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "sqlite")
    monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", str(db))
    monkeypatch.setattr(SQLiteBackend._open, "__defaults__", (100,))  # fail the first open fast
    sqlite3.connect(db).close()
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        ccr = get_compression_store()
        assert ccr._backend._conn is None  # type: ignore[attr-defined]
        restored = SessionTrackerStore()
        assert restored.load_state(path) == 1
        assert restored.active_sessions == 1
        assert not os.path.exists(path)
        assert ccr.retrieve(rows).original_content == json.dumps(list(range(400)))  # type: ignore[union-attr]
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    ccr._backend._next_reopen_at = 0.0  # type: ignore[attr-defined]
    ccr._deferred_next_try = 0.0  # type: ignore[attr-defined]
    assert ccr.retrieve(rows).original_content == json.dumps(list(range(400)))  # type: ignore[union-attr]
    assert not ccr._deferred  # type: ignore[attr-defined]
    check = sqlite3.connect(db)
    try:
        assert (
            check.execute("SELECT count(*) FROM ccr_entries WHERE hash=?", (rows,)).fetchone()[0]
            == 1
        )
    finally:
        check.close()
    reset_compression_store()


class _FlakyMemoryBackend:
    """A local backend that refuses writes while ``down`` and counts the attempts."""

    def __init__(self) -> None:
        from headroom.cache.backends.memory import InMemoryBackend

        self._inner = InMemoryBackend()
        self.down = False
        self.set_attempts = 0
        self.on_set: Any = None

    def set(self, hash_key: str, entry: Any) -> bool:
        self.set_attempts += 1
        if self.on_set is not None:
            self.on_set()
        if self.down:
            return False
        self._inner.set(hash_key, entry)
        return True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _entries(count: int) -> list[Any]:
    from headroom.cache.compression_store import CompressionEntry, CompressionStore

    source = CompressionStore(backend=_FlakyMemoryBackend())
    hashes = [source.store(f"original {i} " * 50, "[0]", ttl=900) for i in range(count)]
    return [CompressionEntry(**e) for e in source.export_entries(hashes)]


def test_a_held_original_counts_as_live_after_the_lock_is_released(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: load a snapshot while the SQLite file is locked,
    release the lock, then ask all_live() before the deferred replay is due. The
    liveness probe reopens SQLite and finds no row, but the original is still held
    in memory and served by retrieve(), so it must not be reported missing."""
    import sqlite3

    from headroom.cache.backends.sqlite import SQLiteBackend

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    ccr = get_compression_store()
    rows = ccr.store(json.dumps(list(range(400))), "[0, 1]", ttl=900)
    store = SessionTrackerStore()
    text = f"[400 items compressed to 2. Retrieve more: hash={rows}]"
    contextvars.Context().run(_send, store, [{"role": "user", "content": text}])
    path = str(tmp_path / "state.json")
    assert store.save_state(path) == 1
    reset_compression_store()

    db = tmp_path / "ccr.db"
    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "sqlite")
    monkeypatch.setenv("HEADROOM_CCR_SQLITE_PATH", str(db))
    monkeypatch.setattr(SQLiteBackend._open, "__defaults__", (100,))  # fail the first open fast
    sqlite3.connect(db).close()
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        ccr = get_compression_store()
        assert SessionTrackerStore().load_state(path) == 1
        assert rows in ccr._deferred  # type: ignore[attr-defined]
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    # The lock is gone and the backend may reopen, but the replay is not due yet.
    ccr._backend._next_reopen_at = 0.0  # type: ignore[attr-defined]
    assert ccr._deferred_next_try > time.monotonic()  # type: ignore[attr-defined]
    assert ccr.all_live([rows]) is True
    assert rows in ccr._deferred  # type: ignore[attr-defined]
    assert ccr.retrieve(rows) is not None
    reset_compression_store()


def test_a_locked_startup_makes_one_write_attempt_per_imported_original() -> None:
    """Regression: replaying the held entries for every imported one made a
    100-original snapshot cost 5,050 writes while the store was down."""
    from headroom.cache.compression_store import CompressionStore

    backend = _FlakyMemoryBackend()
    backend.down = True
    store = CompressionStore(backend=backend)
    entries = _entries(20)

    assert store.import_entries(entries) == 0
    assert backend.set_attempts == len(entries)
    assert len(store._deferred) == len(entries)  # type: ignore[attr-defined]


def test_an_expired_held_original_is_not_live() -> None:
    from headroom.cache.compression_store import CompressionStore

    backend = _FlakyMemoryBackend()
    backend.down = True
    store = CompressionStore(backend=backend)
    (entry,) = _entries(1)
    store.import_entries([entry])
    assert store.all_live([entry.hash]) is True
    store._deferred[entry.hash].created_at -= entry.ttl + 1  # type: ignore[attr-defined]
    assert store.all_live([entry.hash]) is False


def test_replay_waits_for_its_schedule_and_stops_at_the_first_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.cache import compression_store
    from headroom.cache.compression_store import CompressionStore

    backend = _FlakyMemoryBackend()
    backend.down = True
    store = CompressionStore(backend=backend)
    entries = _entries(5)
    store.import_entries(entries)
    backend.set_attempts = 0

    store.exists(entries[0].hash)  # inside the retry interval: no write attempt
    assert backend.set_attempts == 0

    monkeypatch.setattr(compression_store, "DEFERRED_RETRY_SECONDS", 0.0)
    store._deferred_next_try = 0.0  # type: ignore[attr-defined]
    store.exists(entries[0].hash)  # the store is still down: one attempt, not five
    assert backend.set_attempts == 1
    assert len(store._deferred) == 5  # type: ignore[attr-defined]

    backend.down = False
    store.exists(entries[0].hash)
    assert not store._deferred  # type: ignore[attr-defined]
    assert all(backend.get(e.hash) is not None for e in entries)


def test_held_originals_stay_readable_while_they_are_written_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from headroom.cache import compression_store
    from headroom.cache.compression_store import CompressionStore

    monkeypatch.setattr(compression_store, "DEFERRED_RETRY_SECONDS", 0.0)
    backend = _FlakyMemoryBackend()
    backend.down = True
    store = CompressionStore(backend=backend)
    entries = _entries(3)
    store.import_entries(entries)
    backend.down = False
    seen: list[bool] = []
    backend.on_set = lambda: seen.append(
        all(store._lookup(e.hash) is not None for e in entries)  # type: ignore[attr-defined]
    )

    store.exists(entries[0].hash)

    assert seen and all(seen)
    assert not store._deferred  # type: ignore[attr-defined]


def test_held_originals_survive_two_restarts_while_the_store_stays_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: save, load into a locked store, save again, load again.
    The second snapshot must still carry the original that only memory holds."""
    from headroom.cache import compression_store
    from headroom.cache.compression_store import CompressionStore

    monkeypatch.setenv("HEADROOM_CCR_BACKEND", "memory")
    reset_compression_store()
    ccr = get_compression_store()
    rows = ccr.store(json.dumps(list(range(400))), "[0, 1]", ttl=900)
    store = SessionTrackerStore()
    text = f"[400 items compressed to 2. Retrieve more: hash={rows}]"
    contextvars.Context().run(_send, store, [{"role": "user", "content": text}])
    first = str(tmp_path / "first.json")
    second = str(tmp_path / "second.json")
    assert store.save_state(first) == 1

    backend = _FlakyMemoryBackend()
    backend.down = True
    down = CompressionStore(backend=backend)
    monkeypatch.setattr(compression_store, "_compression_store", down)
    middle = SessionTrackerStore()
    assert middle.load_state(first) == 1
    assert middle.save_state(second) == 1  # still locked: only memory holds the original

    backend = _FlakyMemoryBackend()
    fresh = CompressionStore(backend=backend)
    monkeypatch.setattr(compression_store, "_compression_store", fresh)
    last = SessionTrackerStore()
    assert last.load_state(second) == 1
    assert fresh.retrieve(rows).original_content == json.dumps(list(range(400)))  # type: ignore[union-attr]
    reset_compression_store()


def test_clear_drops_held_originals_and_nothing_is_written_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression: hold the SQLite file through startup, import one live original,
    release the lock and clear() before the replay is due. The original must be
    absent at once, and must not be written to the emptied database afterwards."""
    import sqlite3

    from headroom.cache.backends.sqlite import SQLiteBackend
    from headroom.cache.compression_store import CompressionStore

    db = tmp_path / "ccr.db"
    monkeypatch.setattr(SQLiteBackend._open, "__defaults__", (100,))  # fail the first open fast
    sqlite3.connect(db).close()
    holder = sqlite3.connect(db, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        store = CompressionStore(backend=SQLiteBackend(db))
        (entry,) = _entries(1)
        assert store.import_entries([entry]) == 0
        assert entry.hash in store._deferred  # type: ignore[attr-defined]
    finally:
        holder.execute("ROLLBACK")
        holder.close()

    store._backend._next_reopen_at = 0.0  # type: ignore[attr-defined]  # the reopen may succeed now
    store.clear()
    assert not store._deferred  # type: ignore[attr-defined]
    assert store.exists(entry.hash) is False
    assert store.export_entries([entry.hash]) == []

    store._deferred_next_try = 0.0  # type: ignore[attr-defined]  # the replay is due
    assert store.retrieve(entry.hash) is None
    store._retry_deferred()  # type: ignore[attr-defined]
    check = sqlite3.connect(db)
    try:
        assert check.execute("SELECT COUNT(*) FROM ccr_entries").fetchone() == (0,)
    finally:
        check.close()
    store.close()


def test_clear_waits_for_an_import_in_flight() -> None:
    """clear() takes the replay lock, so it cannot interleave with an import or a replay."""
    import threading

    from headroom.cache.compression_store import CompressionStore

    store = CompressionStore(backend=_FlakyMemoryBackend())
    done = threading.Event()
    with store._deferred_retry:  # type: ignore[attr-defined]
        worker = threading.Thread(target=lambda: (store.clear(), done.set()))
        worker.start()
        assert not done.wait(0.2)  # blocked behind the "import"
    worker.join(timeout=5)
    assert done.is_set()


def _held_store(count: int, *, max_entries: int = 1000) -> tuple[Any, Any, list[Any]]:
    """A store whose backend refused ``count`` imported originals: all are held."""
    from headroom.cache.compression_store import CompressionStore

    backend = _FlakyMemoryBackend()
    backend.down = True
    store = CompressionStore(backend=backend, max_entries=max_entries)
    entries = _entries(count)
    store.import_entries(entries)
    backend.down = False
    store._deferred_next_try = 0.0  # type: ignore[attr-defined]  # the replay is due
    return store, backend, entries


def test_replay_into_a_full_store_keeps_a_newer_original() -> None:
    """Regression: a new original stored before the replay is due is not evicted
    to restore older ones; the originals that do not fit stay held and readable."""
    from headroom.cache.compression_store import CompressionStore

    store, backend, entries = _held_store(3, max_entries=3)
    store._deferred_next_try = time.monotonic() + 3600  # type: ignore[attr-defined]
    fresh = store.store("newer original " * 50, "[0]", ttl=900)
    store._deferred_next_try = 0.0  # type: ignore[attr-defined]

    store._retry_deferred()  # type: ignore[attr-defined]

    assert isinstance(store, CompressionStore)
    assert backend.get(fresh) is not None
    assert store.retrieve(fresh) is not None
    assert all(store.retrieve(e.hash) is not None for e in entries)  # on disk or still held
    assert backend.count() <= 3


def test_renew_keeps_a_held_original_past_its_old_deadline() -> None:
    """Regression: renew() only read the backend, so an original held in memory
    expired mid-session even though the session renewed it."""
    store, backend, (entry,) = _held_store(1)
    store._deferred[entry.hash].created_at = time.time() - entry.ttl + 50  # type: ignore[attr-defined]

    assert store.renew([entry.hash], 600) == 1

    held = store._deferred[entry.hash]  # type: ignore[attr-defined]
    assert held.created_at + held.ttl >= time.time() + 599
    store._retry_deferred()  # type: ignore[attr-defined]
    written = backend.get(entry.hash)
    assert written is not None and written.created_at + written.ttl >= time.time() + 599


def test_replay_keeps_the_saved_expiry_under_a_session_ttl_floor() -> None:
    """Regression: a replay run inside a session's TTL floor gave the restored
    original the floor's lifetime instead of the deadline it was saved with."""
    from headroom.cache.compression_store import ccr_ttl_at_least

    store, backend, (entry,) = _held_store(1)
    store._deferred[entry.hash].created_at = time.time() - entry.ttl + 60  # type: ignore[attr-defined]
    deadline = store._deferred[entry.hash].created_at + entry.ttl  # type: ignore[attr-defined]

    with ccr_ttl_at_least(900):
        store._retry_deferred()  # type: ignore[attr-defined]

    written = backend.get(entry.hash)
    assert written is not None
    assert written.created_at + written.ttl == pytest.approx(deadline, abs=1)


def test_a_replay_inside_a_compression_pass_does_not_touch_the_pass_pins() -> None:
    """A replay runs inside whatever request found it due. The originals it
    restores are not that pass's markers: they must not be pinned by it, and
    a replay that finds no room must not mark the pass's own store as refused."""
    from headroom.cache.compression_store import (
        _request_pins,
        pin_request_entries,
        store_refused_this_pass,
    )

    store, backend, (held,) = _held_store(1, max_entries=1)
    with pin_request_entries():
        store._deferred_next_try = time.monotonic() + 3600  # type: ignore[attr-defined]
        mine = store.store("this pass " * 50, "[0]", ttl=900)
        store._deferred_next_try = 0.0  # type: ignore[attr-defined]
        store._retry_deferred()  # type: ignore[attr-defined]  # full: the pass's entry stays

        assert not store_refused_this_pass()
        assert _request_pins.get().hashes == {mine}  # type: ignore[union-attr]
        assert backend.get(mine) is not None
        assert store.retrieve(held.hash) is not None  # still held, readable

    roomy, backend, (held,) = _held_store(1, max_entries=10)
    with pin_request_entries():
        roomy._retry_deferred()  # type: ignore[attr-defined]
        assert backend.get(held.hash) is not None
        assert _request_pins.get().hashes == set()  # type: ignore[union-attr]
